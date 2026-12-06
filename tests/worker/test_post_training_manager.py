import io
import json
import os
from types import SimpleNamespace
from unittest.mock import Mock, patch

import httpx
import pytest
from gpustack_runtime.deployer import WorkloadStatusStateEnum

from gpustack.schemas.workers import GPUDeviceStatus, MemoryInfo
from gpustack.utils.post_training import GIB
from gpustack.worker.post_training_manager import (
    METRIC_BATCH,
    REPORT_STATE_FILE,
    PostTrainingManager,
    TrainingDeviceError,
    _checkpoint,
    _contained_path,
    _metric_batch,
    _points,
    _training_error,
    _trajectories,
    _workload_log_tail,
)

MODULE = "gpustack.worker.post_training_manager"


def _manager(tmp_path, image="runner:test"):
    manager = PostTrainingManager(lambda: 4, Mock(), Mock(data_dir=str(tmp_path)))
    manager._image = image
    return manager


def _response(status=200, body=None, path="/post-training/worker/report"):
    return httpx.Response(
        status, json=body, request=httpx.Request("POST", f"http://server{path}")
    )


def _client(claims=None, report_status=200, claims_status=200, legacy=None):
    """A server double that records every request body by path."""
    client = Mock()
    client.calls = []

    def post(path, json=None, **kwargs):
        client.calls.append((path, json))
        if path == "/post-training/worker/claims":
            return _response(claims_status, {"attempts": claims or []}, path)
        if path == "/post-training/worker/claim":
            return _response(200, legacy, path)
        status = report_status(json) if callable(report_status) else report_status
        return _response(status, {}, path)

    client.post.side_effect = post
    return client


def _reports(client):
    return [body for path, body in client.calls if path.endswith("/report")]


def _gpu_worker(worker_id=4):
    return SimpleNamespace(
        id=worker_id,
        labels={"post-training": "enabled"},
        status=SimpleNamespace(
            gpu_devices=[
                GPUDeviceStatus(
                    type="cuda",
                    index=0,
                    uuid="GPU-zero",
                    memory=MemoryInfo(total=24 * GIB),
                ),
                GPUDeviceStatus(
                    type="cuda",
                    index=1,
                    uuid="GPU-assigned",
                    memory=MemoryInfo(total=24 * GIB),
                ),
                GPUDeviceStatus(
                    type="cuda", index=2, uuid="GPU-small", memory=MemoryInfo(total=GIB)
                ),
            ]
        ),
    )


def _launch(manager, job, docker=True):
    paths = manager._attempt_paths(4, job)
    with (
        patch(f"{MODULE}.DockerDeployer.is_supported", return_value=docker),
        patch(f"{MODULE}.transform_workload_plan", side_effect=lambda _, plan: plan),
        patch(f"{MODULE}.create_workload") as create,
    ):
        manager._launch(_gpu_worker(), job, paths)
    return create.call_args.args[0], paths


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


def test_metric_batch_uses_runner_seq_skips_invalid_lines_and_limits(tmp_path):
    path = tmp_path / "metrics.jsonl"
    lines = [
        json.dumps(dict(attempt=3, seq=1, step=1, name="train/loss", value=1.0)),
        "not json",
        json.dumps(dict(attempt=3, seq=2, step=1, name="bad name!", value=1.0)),
        json.dumps(dict(attempt=3, seq=3, step=2, name="train/loss", value="nan")),
        "[1, 2]",
        json.dumps(dict(attempt=3, seq=4, step=3, name="train/loss", value=0.5)),
        json.dumps(dict(attempt=3, seq=5, step=4, name="train/loss", value=0.4)),
    ]
    path.write_text("\n".join(lines) + "\n")
    assert [m["seq"] for m in _metric_batch(path, 3, 0, 10)] == [1, 4, 5]
    assert [m["seq"] for m in _metric_batch(path, 3, 1, 1)] == [4]
    assert _metric_batch(path, 3, 5, 10) == []


def test_trajectories_ignore_partial_lines_and_other_attempts(tmp_path):
    path = tmp_path / "trajectories.jsonl"
    start = dict(attempt=1, sequence=1, event="rollout_started", rollout_id="r1")
    next_attempt = start | {"attempt": 2, "rollout_id": "r2"}
    path.write_text("\n".join(map(json.dumps, (start, next_attempt))) + '\n{"attempt":')
    assert _trajectories(path, 2) == [next_attempt | {"step": None, "detail": {}}]


def test_trajectories_skip_invalid_and_oversized_lines(tmp_path):
    path = tmp_path / "trajectories.jsonl"
    event = dict(attempt=2, event="rollout", rollout_id="r")
    lines = [
        json.dumps(event | {"sequence": 1}),
        "garbage",
        "x" * 20000,
        json.dumps(event | {"sequence": 1}),
        json.dumps(event | {"sequence": 2}),
        json.dumps(event | {"sequence": 4}),
        json.dumps(event | {"sequence": 5}),
    ]
    path.write_text("\n".join(lines) + "\n")
    # Only a contiguous sequence is accepted by the server; a gap ends the list.
    assert [e["sequence"] for e in _trajectories(path, 2)] == [1, 2]


@pytest.mark.parametrize(
    "files",
    [
        # Single-process DDP.
        ("optimizer.pt", "scheduler.pt", "rng_state.pth"),
        # Two-process DDP keeps one RNG file per rank.
        ("optimizer.pt", "scheduler.pt", "rng_state_0.pth", "rng_state_1.pth"),
        # ZeRO keeps optimizer shards under global_step*.
        ("scheduler.pt", "latest", "global_step2/mp_rank_00_model_states.pt"),
    ],
)
def test_checkpoint_visibility_follows_the_runner_commit_marker(tmp_path, files):
    path = tmp_path / "checkpoints" / "checkpoint-2"
    path.mkdir(parents=True)
    for name in files + ("trainer_state.json", "adapter_model.safetensors"):
        (path / name).parent.mkdir(parents=True, exist_ok=True)
        (path / name).touch()
    assert _checkpoint(tmp_path) is None
    (path / ".complete").write_text('{"step": 2, "world_size": 1}')
    assert _checkpoint(tmp_path) == "checkpoints/checkpoint-2"


@pytest.mark.parametrize("marker", ["", "not json", '{"step": 3}', "[2]"])
def test_checkpoint_ignores_a_marker_for_another_step(tmp_path, marker):
    path = tmp_path / "checkpoints" / "checkpoint-2"
    path.mkdir(parents=True)
    (path / "trainer_state.json").touch()
    (path / ".complete").write_text(marker)
    assert _checkpoint(tmp_path) is None


def test_artifact_rejects_escaped_path(tmp_path):
    with pytest.raises(ValueError):
        _contained_path(tmp_path, "../other")


def test_legacy_single_gpu_attempt_pins_the_selected_gpu(tmp_path):
    manager = _manager(tmp_path)
    job = {
        "id": 7,
        "attempt": 1,
        "assigned_gpu": {"index": 1, "uuid": "GPU-assigned"},
        "min_gpu_memory_gib": 16,
    }
    plan, paths = _launch(manager, job)
    container = plan.containers[0]
    assert container.resources["nvidia.com/devices"] == "1"
    assert container.execution.args == [
        "--verify-gpu-assignment",
        str(paths.inputs / "job.json"),
        str(paths.output),
    ]
    envs = {env.name: env.value for env in container.envs}
    assert envs["NPROC_PER_NODE"] == "1"
    assert json.loads((paths.inputs / "job.json").read_text()) == job


def test_unassigned_legacy_attempt_uses_the_first_gpu_without_verification(
    tmp_path,
):
    plan, paths = _launch(_manager(tmp_path), {"id": 7, "attempt": 1}, docker=False)
    container = plan.containers[0]
    assert container.resources["nvidia.com/devices"] == "0"
    assert container.execution.args[0] == str(paths.inputs / "job.json")


def test_multi_gpu_attempt_maps_every_device_and_hardens_the_container(tmp_path):
    manager = _manager(tmp_path, image="runner@sha256:" + "a" * 64)
    job = {
        "id": 9,
        "attempt": 2,
        "gpu_count": 2,
        "assigned_gpus": [
            {"index": 1, "uuid": "GPU-assigned"},
            {"index": 0, "uuid": "GPU-zero"},
        ],
        "min_gpu_memory_gib": 16,
    }
    plan, paths = _launch(manager, job)
    container = plan.containers[0]
    assert plan.name == "gpustack-training-4-9-2"
    assert plan.labels == {"type": "post-training"}
    assert plan.shm_size == 16 * GIB
    envs = {env.name: env.value for env in container.envs}
    assert envs["USER"] == envs["LOGNAME"] == "gpustack-training"
    # Docker must outwait the runner's checkpoint-then-escalate shutdown.
    assert plan.termination_grace_period_seconds > int(
        envs["GPUSTACK_TRAINING_STOP_GRACE_SECONDS"]
    ) + int(envs["GPUSTACK_TRAINING_KILL_GRACE_SECONDS"])
    assert container.resources["nvidia.com/devices"] == "1,0"
    assert container.execution.args[0] == "--verify-gpu-assignment"
    execution = container.execution
    assert execution.privileged is False
    assert execution.capabilities.drop == ["ALL"]
    assert execution.capabilities.add == ["DAC_READ_SEARCH"]
    assert (execution.run_as_user, execution.run_as_group) == (
        os.getuid(),
        os.getgid(),
    )
    cache = manager._directory / "model-cache"
    envs = {env.name: env.value for env in container.envs}
    assert envs["NPROC_PER_NODE"] == "2"
    assert envs["HF_HOME"] == str(cache)
    assert envs["MODELSCOPE_CACHE"] == str(cache / "modelscope")
    assert envs["HF_HUB_DISABLE_TELEMETRY"] == "1"
    assert envs["HOME"] == envs["TMPDIR"] == str(paths.scratch)
    mounted = {mount.path for mount in container.mounts}
    assert {str(paths.inputs), str(paths.output), str(cache)} <= mounted
    assert str(paths.scratch) in mounted
    # A multi-GPU run is not a single-device calibration measurement.
    written = json.loads((paths.inputs / "job.json").read_text())
    assert "calibration_device_signature" not in written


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
        (
            {
                "assigned_gpus": [
                    {"index": 0, "uuid": "GPU-zero"},
                    {"index": 1, "uuid": "GPU-replaced"},
                ]
            },
            "GPU 1 is no longer present",
        ),
        (
            {
                "assigned_gpus": [
                    {"index": 0, "uuid": "GPU-zero"},
                    {"index": 2, "uuid": "GPU-small"},
                ],
                "min_gpu_memory_gib": 16,
            },
            "GPU 2 no longer meets the minimum memory",
        ),
        (
            {
                "assigned_gpus": [
                    {"index": 0, "uuid": "GPU-zero"},
                    {"index": 0, "uuid": "GPU-zero"},
                ]
            },
            "repeats a device",
        ),
        (
            {"gpu_count": 2, "assigned_gpus": [{"index": 0, "uuid": "GPU-zero"}]},
            "does not match its GPU count",
        ),
    ],
)
def test_worker_rejects_mismatched_devices_before_launch(tmp_path, job, message):
    manager = _manager(tmp_path)
    job = {"id": 3, "attempt": 1, **job}
    with patch(f"{MODULE}.create_workload") as create:
        with pytest.raises(TrainingDeviceError, match=message):
            _launch(manager, job)
    create.assert_not_called()
    assert not manager._attempt_paths(4, job).inputs.exists()


def test_pinned_attempt_requires_the_docker_runtime(tmp_path):
    job = {"id": 3, "attempt": 1, "assigned_gpus": [{"index": 0, "uuid": "GPU-zero"}]}
    with pytest.raises(TrainingDeviceError, match="Docker runtime"):
        _launch(_manager(tmp_path), job, docker=False)


def test_launch_device_failure_is_reported_as_device_error(tmp_path):
    manager = _manager(tmp_path)
    client = _client()
    job = {
        "id": 3,
        "attempt": 1,
        "state": "claimed",
        "assigned_gpus": [{"index": 5, "uuid": "GPU-gone"}],
    }
    with (
        patch(f"{MODULE}.get_workload", return_value=None),
        patch(f"{MODULE}.DockerDeployer.is_supported", return_value=True),
    ):
        manager._reconcile(client, _gpu_worker(), job)
    (report,) = _reports(client)
    assert report["state"] == "failed"
    assert report["error_category"] == "device"


def test_cancellation_keeps_lease_until_workload_has_exited(tmp_path):
    manager = _manager(tmp_path)
    client = Mock()
    job = {"id": 12, "attempt": 1, "state": "cancelling"}
    with (
        patch(f"{MODULE}.get_workload", return_value=object()),
        patch(f"{MODULE}.delete_workload") as delete,
        patch(f"{MODULE}._workload_log_tail", return_value=None),
    ):
        manager._reconcile(client, Mock(id=4), job)
        delete.assert_called_once()
    client.post.assert_not_called()


def test_sync_reconciles_every_attempt_independently(tmp_path):
    manager = _manager(tmp_path)
    attempts = [
        {"id": 1, "attempt": 1, "state": "running"},
        {"id": 2, "attempt": 3, "state": "running"},
        {"id": 3, "attempt": 1, "state": "claimed"},
    ]
    client = _client(claims=attempts)
    manager._clientset = lambda: Mock(
        workers=Mock(get=Mock(return_value=_gpu_worker())),
        http_client=Mock(get_httpx_client=Mock(return_value=client)),
    )
    seen = []

    def reconcile(_, worker, job):
        seen.append(job["id"])
        if job["id"] == 1:
            raise RuntimeError("one attempt failed")

    with (
        patch.object(manager, "_reconcile", side_effect=reconcile),
        patch(f"{MODULE}.list_workloads", return_value=[]),
        patch(f"{MODULE}.DockerDeployer.is_supported", return_value=True),
    ):
        manager.sync()
    assert seen == [1, 2, 3]
    path, body = client.calls[0]
    assert path == "/post-training/worker/claims"
    assert body == {
        "worker_id": 4,
        "supports_gpu_pinning": True,
        "vllm_rollout": False,
        "max_new": 1,
    }


@pytest.mark.parametrize(
    ("value", "expected"),
    [(None, False), ("", False), ("0", False), ("true", True), ("1", True)],
)
def test_claims_report_whether_the_image_ships_vllm(
    tmp_path, monkeypatch, value, expected
):
    if value is None:
        monkeypatch.delenv("GPUSTACK_POST_TRAINING_IMAGE_VLLM", raising=False)
    else:
        monkeypatch.setenv("GPUSTACK_POST_TRAINING_IMAGE_VLLM", value)
    manager = _manager(tmp_path)
    client = _client(claims=[])
    with patch(f"{MODULE}.DockerDeployer.is_supported", return_value=True):
        attempts, authoritative = manager._claim(client, _gpu_worker())
    assert attempts == [] and authoritative
    path, body = client.calls[0]
    assert path == "/post-training/worker/claims"
    assert body["vllm_rollout"] is expected


def test_sync_launches_nothing_while_a_reclaimed_attempt_cannot_be_removed(tmp_path):
    manager = _manager(tmp_path)
    client = _client(claims=[{"id": 3, "attempt": 1, "state": "claimed"}])
    manager._clientset = lambda: Mock(
        workers=Mock(get=Mock(return_value=_gpu_worker())),
        http_client=Mock(get_httpx_client=Mock(return_value=client)),
    )
    with (
        patch.object(
            manager, "_remove_inactive", side_effect=RuntimeError("docker down")
        ),
        patch.object(manager, "_reconcile") as reconcile,
        patch(f"{MODULE}.DockerDeployer.is_supported", return_value=True),
    ):
        manager.sync()
    reconcile.assert_not_called()


@pytest.mark.parametrize("status", [404, 405])
def test_sync_falls_back_to_the_single_attempt_endpoint(tmp_path, status):
    manager = _manager(tmp_path)
    job = {"id": 8, "attempt": 1, "state": "running"}
    client = _client(claims_status=status, legacy=job)
    manager._clientset = lambda: Mock(
        workers=Mock(get=Mock(return_value=_gpu_worker())),
        http_client=Mock(get_httpx_client=Mock(return_value=client)),
    )
    with (
        patch.object(manager, "_reconcile") as reconcile,
        patch(f"{MODULE}.list_workloads") as listing,
        patch(f"{MODULE}.DockerDeployer.is_supported", return_value=False),
    ):
        manager.sync()
    reconcile.assert_called_once()
    assert reconcile.call_args.args[2] == job
    assert client.calls[1] == (
        "/post-training/worker/claim",
        {"worker_id": 4, "supports_gpu_pinning": False},
    )
    # A single-attempt answer is not a complete list of the worker's attempts.
    listing.assert_not_called()


def test_inactive_cleanup_only_removes_this_workers_stale_training_attempts(
    tmp_path,
):
    manager = _manager(tmp_path)

    def workload(name, kind="post-training"):
        return SimpleNamespace(name=name, labels={"type": kind})

    workloads = [
        workload("gpustack-training-4-1-1"),  # active
        workload("gpustack-training-4-2-1"),  # reclaimed lease
        workload("gpustack-training-5-2-1"),  # another worker
        workload("gpustack-training-4-3-1", kind="benchmark"),
        workload("gpustack-training-4-x-1"),
        workload("my-model-4-2-1"),
    ]
    for job_id, attempt in ((1, 1), (2, 1), (2, 2)):
        paths = manager._paths(4, job_id, attempt)
        paths.inputs.mkdir(parents=True)
        paths.scratch.mkdir()
        paths.output.mkdir(exist_ok=True)
    (manager._directory / "model-cache").mkdir()
    with (
        patch(f"{MODULE}.list_workloads", return_value=workloads) as listing,
        patch(f"{MODULE}.get_workload", return_value=object()),
        patch(f"{MODULE}.delete_workload") as delete,
    ):
        manager._remove_inactive(4, [{"id": 1, "attempt": 1}, {"id": 2, "attempt": 2}])
    assert listing.call_args.kwargs == {"labels": {"type": "post-training"}}
    delete.assert_called_once_with("gpustack-training-4-2-1")
    assert manager._paths(4, 1, 1).inputs.is_dir()
    assert manager._paths(4, 2, 2).inputs.is_dir()
    assert not manager._paths(4, 2, 1).inputs.exists()
    assert not manager._paths(4, 2, 1).scratch.exists()
    # The output directory carries checkpoints for the next attempt.
    assert manager._paths(4, 2, 1).output.is_dir()
    assert (manager._directory / "model-cache").is_dir()


def test_conflicting_report_releases_only_that_attempt(tmp_path):
    manager = _manager(tmp_path)
    reclaimed = {"id": 1, "attempt": 1, "state": "running"}
    healthy = {"id": 2, "attempt": 1, "state": "running"}
    for job in (reclaimed, healthy):
        manager._attempt_paths(4, job).inputs.mkdir(parents=True)
    client = _client(report_status=lambda body: 409 if body["job_id"] == 1 else 200)
    running = SimpleNamespace(state=WorkloadStatusStateEnum.RUNNING)
    with (
        patch(f"{MODULE}.get_workload", return_value=running),
        patch(f"{MODULE}.delete_workload") as delete,
        patch(f"{MODULE}._workload_log_tail", return_value=None),
    ):
        for job in (reclaimed, healthy):
            manager._reconcile_attempt(client, _gpu_worker(), job)
    delete.assert_called_once_with("gpustack-training-4-1-1")
    assert not manager._attempt_paths(4, reclaimed).inputs.exists()
    assert manager._attempt_paths(4, healthy).inputs.is_dir()
    assert len(_reports(client)) == 2


def test_other_report_errors_keep_the_attempt(tmp_path):
    manager = _manager(tmp_path)
    job = {"id": 1, "attempt": 1, "state": "running"}
    manager._attempt_paths(4, job).inputs.mkdir(parents=True)
    client = _client(report_status=500)
    running = SimpleNamespace(state=WorkloadStatusStateEnum.RUNNING)
    with (
        patch(f"{MODULE}.get_workload", return_value=running),
        patch(f"{MODULE}.delete_workload") as delete,
        patch(f"{MODULE}._workload_log_tail", return_value=None),
    ):
        manager._reconcile_attempt(client, _gpu_worker(), job)
    delete.assert_not_called()
    assert manager._attempt_paths(4, job).inputs.is_dir()


@pytest.mark.parametrize(
    "body, expected",
    [
        (
            {"category": "oom", "message": " CUDA out of memory "},
            ("oom", "CUDA out of memory"),
        ),
        ({"category": "gremlins", "message": "odd"}, ("unknown", "odd")),
        ({"category": "input", "message": "x" * 900}, ("input", "x" * 500)),
        ({"category": "network"}, ("network", None)),
        (["oom"], (None, None)),
        ("not json", (None, None)),
    ],
)
def test_training_error_validates_category(tmp_path, body, expected):
    text = body if isinstance(body, str) else json.dumps(body)
    (tmp_path / "training-error.json").write_text(text)
    assert _training_error(tmp_path) == expected


def test_training_error_is_absent_without_a_file(tmp_path):
    assert _training_error(tmp_path) == (None, None)


def _finish(manager, output, workload, logs=None):
    client = _client()
    with (
        patch(f"{MODULE}.delete_workload") as delete,
        patch(f"{MODULE}._workload_log_tail", return_value=logs),
    ):
        manager._finish(client, 4, {"id": 5, "attempt": 1}, workload, "trainer", output)
    delete.assert_called_once_with("trainer")
    (report,) = _reports(client)
    return report


def test_classified_runner_error_reaches_the_job(tmp_path):
    manager = _manager(tmp_path)
    output = tmp_path / "output"
    output.mkdir()
    (output / "training-error.json").write_text(
        json.dumps({"category": "model_load", "message": "Model weights missing"})
    )
    (output / "training-error.txt").write_text("legacy message")
    workload = SimpleNamespace(
        state=WorkloadStatusStateEnum.FAILED,
        exits=[SimpleNamespace(exit_code=1, reason="Error")],
    )
    report = _finish(manager, output, workload)
    assert report["state"] == "failed"
    assert report["error"] == "Model weights missing"
    assert report["error_category"] == "model_load"


def test_legacy_text_error_reaches_the_job_as_executor_error(tmp_path):
    manager = _manager(tmp_path)
    error = "OPD requires identical token IDs for teacher and student."
    (tmp_path / "training-error.txt").write_text(error)
    workload = SimpleNamespace(
        state=WorkloadStatusStateEnum.FAILED, exits=[SimpleNamespace(exit_code=1)]
    )
    report = _finish(manager, tmp_path, workload)
    assert report["error"] == error
    assert report["error_category"] == "executor"


@pytest.mark.parametrize(
    "exit_code, reason, category",
    [
        (137, "Error", "oom"),
        (137, "OOMKilled", "oom"),
        (1, "OOMKilled", "oom"),
        (1, "Error", "executor"),
        (139, "Error", "executor"),
    ],
)
def test_unclassified_exit_infers_oom_from_the_kill(
    tmp_path, exit_code, reason, category
):
    workload = SimpleNamespace(
        state=WorkloadStatusStateEnum.FAILED,
        exits=[SimpleNamespace(exit_code=exit_code, reason=reason)],
    )
    report = _finish(_manager(tmp_path), tmp_path, workload)
    assert report["error_category"] == category
    assert f"(code {exit_code})" in report["error"]


def test_report_prefers_the_runner_log_tail_and_reports_the_image_digest(tmp_path):
    manager = _manager(tmp_path, image="runner@sha256:" + "c" * 64)
    (tmp_path / "training.log").write_bytes(b"old\n" * 30000 + b"newest\n")
    workload = SimpleNamespace(
        state=WorkloadStatusStateEnum.FAILED, exits=[SimpleNamespace(exit_code=2)]
    )
    report = _finish(manager, tmp_path, workload, logs="container log")
    assert report["logs"].endswith("newest\n")
    assert len(report["logs"]) <= 65536
    assert report["image_digest"] == "sha256:" + "c" * 64


def test_report_falls_back_to_the_container_log(tmp_path):
    workload = SimpleNamespace(
        state=WorkloadStatusStateEnum.FAILED, exits=[SimpleNamespace(exit_code=2)]
    )
    report = _finish(_manager(tmp_path), tmp_path, workload, logs="container log")
    assert report["logs"] == "container log"
    # An image without a pinned digest leaves the server's executor record alone.
    assert "image_digest" not in report


def test_workload_log_tail_keeps_recent_output_and_closes_stream():
    stream = io.BytesIO(b"a" * 100_000 + b"\nnewest\n")
    with patch(f"{MODULE}._read_runtime_logs", return_value=stream) as read:
        tail = _workload_log_tail("training")
    assert stream.closed
    assert len(tail) <= 65536 and tail.endswith("\nnewest\n")
    assert read.call_args.kwargs["follow"] is False


@pytest.mark.parametrize("precision", ["bf16", "invalid"])
def test_success_report_carries_valid_runner_measurement_context(tmp_path, precision):
    manager = _manager(tmp_path)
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
            {
                "attempt": 1,
                "artifact": "adapter",
                "calibration_runtime": runtime,
                "executor": {"name": "ms-swift", "version": "4.6.1"},
            }
        )
    )
    workload = SimpleNamespace(state=WorkloadStatusStateEnum.INACTIVE, exits=[])
    with patch.object(manager, "_upload_artifact"):
        report = _finish(manager, output, workload)
    assert report["state"] == "succeeded"
    assert "error_category" not in report
    if precision == "bf16":
        assert report["calibration_runtime"] == runtime
    else:
        assert "calibration_runtime" not in report


def _write_metrics(output, attempt, count, start=1):
    with (output / "metrics.jsonl").open("a") as stream:
        for seq in range(start, start + count):
            stream.write(
                json.dumps(
                    dict(attempt=attempt, seq=seq, step=seq, name="train/loss", value=1)
                )
                + "\n"
            )


def test_running_reports_send_only_unacknowledged_metrics_across_restarts(tmp_path):
    job = {"id": 6, "attempt": 2, "state": "running"}
    manager = _manager(tmp_path)
    paths = manager._attempt_paths(4, job)
    paths.inputs.mkdir(parents=True)
    paths.output.mkdir()
    _write_metrics(paths.output, 2, METRIC_BATCH + 10)
    client = _client()
    manager._report(client, 4, job, "running", paths.output)
    manager._report(client, 4, job, "running", paths.output)
    first, second = _reports(client)
    assert [m["seq"] for m in first["metrics"]] == list(range(1, METRIC_BATCH + 1))
    assert [m["seq"] for m in second["metrics"]] == list(
        range(METRIC_BATCH + 1, METRIC_BATCH + 11)
    )
    state = json.loads((paths.inputs / REPORT_STATE_FILE).read_text())
    assert state["metrics_seq"] == METRIC_BATCH + 10

    # A restarted worker resumes from the persisted acknowledgement.
    _write_metrics(paths.output, 2, 3, start=METRIC_BATCH + 11)
    restarted = _manager(tmp_path)
    client = _client()
    restarted._report(client, 4, job, "running", paths.output)
    (report,) = _reports(client)
    assert [m["seq"] for m in report["metrics"]] == [
        METRIC_BATCH + 11,
        METRIC_BATCH + 12,
        METRIC_BATCH + 13,
    ]


def test_failed_report_does_not_acknowledge_metrics(tmp_path):
    job = {"id": 6, "attempt": 1, "state": "running"}
    manager = _manager(tmp_path)
    paths = manager._attempt_paths(4, job)
    paths.inputs.mkdir(parents=True)
    paths.output.mkdir()
    _write_metrics(paths.output, 1, 5)
    with pytest.raises(httpx.HTTPStatusError):
        manager._report(_client(report_status=503), 4, job, "running", paths.output)
    client = _client()
    manager._report(client, 4, job, "running", paths.output)
    (report,) = _reports(client)
    assert [m["seq"] for m in report["metrics"]] == [1, 2, 3, 4, 5]


def test_progress_of_another_attempt_is_ignored(tmp_path):
    job = {"id": 6, "attempt": 3, "state": "running"}
    manager = _manager(tmp_path)
    paths = manager._attempt_paths(4, job)
    paths.inputs.mkdir(parents=True)
    paths.output.mkdir()
    (paths.inputs / REPORT_STATE_FILE).write_text(
        json.dumps({"attempt": 2, "metrics_seq": 100, "trajectories": 9})
    )
    _write_metrics(paths.output, 3, 2)
    client = _client()
    manager._report(client, 4, job, "running", paths.output)
    (report,) = _reports(client)
    assert [m["seq"] for m in report["metrics"]] == [1, 2]


def test_terminal_report_drains_the_metric_backlog_first(tmp_path):
    job = {"id": 6, "attempt": 1, "state": "running"}
    manager = _manager(tmp_path)
    paths = manager._attempt_paths(4, job)
    paths.inputs.mkdir(parents=True)
    paths.scratch.mkdir()
    paths.output.mkdir()
    _write_metrics(paths.output, 1, 2 * METRIC_BATCH + 1)
    client = _client()
    manager._report(
        client, 4, job, "failed", paths.output, error="x", error_category="oom"
    )
    reports = _reports(client)
    assert [r["state"] for r in reports] == ["running", "running", "failed"]
    assert [len(r["metrics"]) for r in reports] == [METRIC_BATCH, METRIC_BATCH, 1]
    assert reports[-1]["error_category"] == "oom"
    assert "error_category" not in reports[0]
    # The sealed attempt no longer needs its inputs; output stays for resuming.
    assert not paths.inputs.exists() and not paths.scratch.exists()
    assert paths.output.is_dir()


def test_trajectories_are_sent_only_when_new_events_exist(tmp_path):
    job = {"id": 6, "attempt": 1, "state": "running"}
    manager = _manager(tmp_path)
    paths = manager._attempt_paths(4, job)
    paths.inputs.mkdir(parents=True)
    paths.output.mkdir()
    event = dict(attempt=1, event="rollout", rollout_id="r")
    trace = paths.output / "trajectories.jsonl"
    trace.write_text(json.dumps(event | {"sequence": 1}) + "\n")
    client = _client()
    manager._report(client, 4, job, "running", paths.output)
    manager._report(client, 4, job, "running", paths.output)
    with trace.open("a") as stream:
        stream.write("garbage\n" + json.dumps(event | {"sequence": 2}) + "\n")
    manager._report(client, 4, job, "running", paths.output)
    sent = [[e["sequence"] for e in r["trajectories"]] for r in _reports(client)]
    assert sent == [[1], [], [1, 2]]
