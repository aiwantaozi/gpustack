import json
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from gpustack.schemas.workers import GPUDeviceStatus, MemoryInfo
from gpustack.utils.post_training import GIB
from gpustack.worker.post_training_manager import (
    PostTrainingManager,
    _checkpoint,
    _contained_path,
    _points,
    _trajectories,
    _workload_log_tail,
)


def test_metrics_ignore_partial_lines_and_other_attempts(tmp_path):
    path = tmp_path / "metrics.jsonl"
    rows = [
        dict(step=1, name="train/loss", value=0.5, attempt=1),
        dict(step=2, name="train/loss", value=0.4, attempt=2),
        dict(step=2, name="eval/loss", value=0.6, attempt=2),
    ]
    path.write_text("\n".join(map(json.dumps, rows)) + '\n{"step":')
    assert _points(path, 2) == [
        dict(seq=2, step=2, name="train/loss", value=0.4),
        dict(seq=3, step=2, name="eval/loss", value=0.6),
    ]


def test_trajectories_ignore_partial_lines_and_other_attempts(tmp_path):
    path = tmp_path / "trajectories.jsonl"
    start = dict(attempt=1, sequence=1, event="rollout_started", rollout_id="r1")
    next_attempt = start | {"attempt": 2, "rollout_id": "r2"}
    path.write_text("\n".join(map(json.dumps, (start, next_attempt))) + '\n{"attempt":')
    assert _trajectories(path, 2) == [next_attempt | {"step": None, "detail": {}}]


def test_checkpoint_visibility_requires_commit_marker(tmp_path):
    path = tmp_path / "checkpoints" / "checkpoint-2"
    path.mkdir(parents=True)
    for name in (
        "optimizer.pt",
        "scheduler.pt",
        "trainer_state.json",
        "adapter_config.json",
        "adapter_model.safetensors",
        "rng_state.pth",
    ):
        (path / name).touch()
    assert _checkpoint(tmp_path) is None
    (path / ".complete").touch()
    assert _checkpoint(tmp_path) == "checkpoints/checkpoint-2"


def test_artifact_rejects_escaped_path(tmp_path):
    with pytest.raises(ValueError):
        _contained_path(tmp_path, "../other")


def _gpu_worker():
    return SimpleNamespace(
        status=SimpleNamespace(
            gpu_devices=[
                GPUDeviceStatus(type="cuda", index=0, uuid="GPU-other"),
                GPUDeviceStatus(
                    type="cuda",
                    index=1,
                    uuid="GPU-assigned",
                    memory=MemoryInfo(total=24 * GIB),
                ),
            ]
        )
    )


def test_worker_pins_the_selected_gpu_and_requires_the_runner_contract(tmp_path):
    manager = PostTrainingManager(lambda: 4, Mock(), Mock(data_dir=str(tmp_path)))
    manager._image = "runner:gpu-pinning"
    manager._directory.mkdir()
    inputs = tmp_path / "input"
    output = tmp_path / "output"
    job = {
        "assigned_gpu": {"index": 1, "uuid": "GPU-assigned"},
        "min_gpu_memory_gib": 16,
    }
    with (
        patch(
            "gpustack.worker.post_training_manager.DockerDeployer.is_supported",
            return_value=True,
        ),
        patch(
            "gpustack.worker.post_training_manager.transform_workload_plan",
            side_effect=lambda _, plan: plan,
        ),
        patch("gpustack.worker.post_training_manager.create_workload") as create,
    ):
        manager._launch(_gpu_worker(), job, "training", inputs, output)
    container = create.call_args.args[0].containers[0]
    assert container.resources["nvidia.com/devices"] == "1"
    assert container.execution.args == [
        "--verify-gpu-assignment",
        str(inputs / "job.json"),
        str(output),
    ]
    assert json.loads((inputs / "job.json").read_text()) == job


@pytest.mark.parametrize(
    "job, message",
    [
        (
            {"assigned_gpu": {"index": 1, "uuid": "GPU-replaced"}},
            "no longer present",
        ),
        (
            {
                "assigned_gpu": {"index": 1, "uuid": "GPU-assigned"},
                "min_gpu_memory_gib": 32,
            },
            "minimum memory",
        ),
        ({"min_gpu_memory_gib": 16}, "no compatible GPU assignment"),
    ],
)
def test_worker_rejects_mismatched_device_before_launch(tmp_path, job, message):
    manager = PostTrainingManager(lambda: 4, Mock(), Mock(data_dir=str(tmp_path)))
    inputs = tmp_path / "input"
    with patch(
        "gpustack.worker.post_training_manager.DockerDeployer.is_supported",
        return_value=True,
    ):
        with pytest.raises(RuntimeError, match=message):
            manager._launch(_gpu_worker(), job, "training", inputs, tmp_path / "output")
    assert not inputs.exists()


def test_cancellation_keeps_lease_until_workload_has_exited(tmp_path):
    manager = PostTrainingManager(lambda: 4, Mock(), Mock(data_dir=str(tmp_path)))
    client = Mock()
    job = {"id": 12, "attempt": 1, "state": "cancelling"}
    with (
        patch(
            "gpustack.worker.post_training_manager.get_workload", return_value=object()
        ),
        patch("gpustack.worker.post_training_manager.delete_workload") as delete,
    ):
        manager._reconcile(client, Mock(id=4), job)
        delete.assert_called_once()
    client.post.assert_not_called()


def test_model_compatibility_error_reaches_the_job(tmp_path):
    manager = PostTrainingManager(lambda: 4, Mock(), Mock(data_dir=str(tmp_path)))
    client = Mock()
    job = {"id": 12, "attempt": 1}
    workload = SimpleNamespace(exits=[SimpleNamespace(exit_code=1)])
    error = "OPD requires identical token IDs for teacher and student."
    (tmp_path / "training-error.txt").write_text(error)
    with (
        patch.object(manager, "_report") as report,
        patch("gpustack.worker.post_training_manager.delete_workload"),
        patch(
            "gpustack.worker.post_training_manager._workload_log_tail",
            return_value=None,
        ),
    ):
        manager._finish(client, 4, job, workload, "training", tmp_path)
    report.assert_called_once_with(
        client, 4, job, "failed", tmp_path, None, error, logs=None
    )


def test_workload_log_tail_keeps_recent_output_and_closes_stream():
    import io

    stream = io.BytesIO(b"a" * 100_000 + b"\nnewest\n")
    with patch(
        "gpustack.worker.post_training_manager._read_runtime_logs",
        return_value=stream,
    ) as read:
        tail = _workload_log_tail("training")
    assert stream.closed
    assert len(tail) <= 65536 and tail.endswith("\nnewest\n")
    assert read.call_args.kwargs["follow"] is False


@pytest.mark.parametrize("precision", ["bf16", "invalid"])
def test_success_report_carries_valid_runner_measurement_context(tmp_path, precision):
    from gpustack_runtime.deployer import WorkloadStatusStateEnum

    manager = PostTrainingManager(lambda: 4, Mock(), Mock(data_dir=str(tmp_path)))
    client = Mock()
    output = tmp_path / "output"
    adapter = output / "adapter"
    adapter.mkdir(parents=True)
    (adapter / "adapter_config.json").touch()
    (adapter / "adapter_model.safetensors").touch()
    runtime = {
        "precision": precision,
        "signature": "b" * 64,
        "model_revision": "a" * 40,
        "teacher_model_revision": None,
    }
    (output / "result.json").write_text(
        json.dumps(
            {"attempt": 1, "artifact": "adapter", "calibration_runtime": runtime}
        )
    )
    workload = SimpleNamespace(state=WorkloadStatusStateEnum.INACTIVE, exits=[])
    with (
        patch.object(manager, "_upload_artifact"),
        patch("gpustack.worker.post_training_manager.delete_workload"),
        patch(
            "gpustack.worker.post_training_manager._workload_log_tail",
            return_value=None,
        ),
    ):
        manager._finish(client, 4, {"id": 5, "attempt": 1}, workload, "trainer", output)
    report = client.post.call_args.kwargs["json"]
    assert report["state"] == "succeeded"
    if precision == "bf16":
        assert report["calibration_runtime"] == runtime
    else:
        assert "calibration_runtime" not in report
