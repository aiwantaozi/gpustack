"""Runner entry point: device checks, executor launch, outputs and stop."""

import json
import signal
import sys
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

import train
from checkpoints import commit_checkpoint
from errors import DeviceError, RunnerError, TrainingInputError

UUID = "a1b2c3d4-1234-5678-9abc-aabbccddeeff"
OTHER_UUID = "ffffffff-1234-5678-9abc-aabbccddeeff"
REVISION = "b" * 40


def device(uuid=UUID, memory_gib=24, capability=(8, 0)):
    return SimpleNamespace(
        uuid=uuid,
        total_memory=memory_gib * 1024**3,
        major=capability[0],
        minor=capability[1],
    )


def fake_cuda(devices, available=True):
    return SimpleNamespace(
        is_available=lambda: available,
        device_count=lambda: len(devices),
        get_device_properties=lambda index: devices[index],
    )


def assignment(uuid=UUID, index=0):
    return {"index": index, "uuid": uuid}


def sft_job(**overrides):
    job = {
        "id": 7,
        "recipe": "sft-lora",
        "attempt": 1,
        "model_id": "Qwen/Qwen2.5-0.5B-Instruct",
        "model_source": "huggingface",
        "max_steps": 5,
        "assigned_gpus": [assignment(f"GPU-{UUID.upper()}")],
        "gpu_count": 1,
        "calibration_device_signature": "sig-1",
        "dataset": {
            "rows": [
                {
                    "messages": [
                        {"role": "user", "content": "Hi"},
                        {"role": "assistant", "content": "Hello"},
                    ]
                }
            ]
        },
    }
    job.update(overrides)
    return job


# Device validation


@pytest.mark.parametrize(
    "job, devices, world_size",
    [
        # Pinned devices must all be visible, no more and no fewer.
        ({"assigned_gpus": [assignment()]}, [device(), device(OTHER_UUID)], 1),
        ({"assigned_gpus": [assignment()]}, [], 1),
        # An unpinned multi-GPU job must see exactly gpu_count devices.
        ({"assigned_gpus": [], "gpu_count": 2}, [device()], 2),
        ({"assigned_gpus": [], "gpu_count": 2}, [device()] * 3, 2),
    ],
)
def test_device_count_must_match_assignment(job, devices, world_size):
    with pytest.raises(DeviceError, match="CUDA device"):
        train.validate_devices(job, world_size, fake_cuda(devices))


def test_unpinned_single_gpu_job_runs_on_any_visible_device():
    job = {"assigned_gpus": [], "gpu_count": 1}
    devices = [device(), device(OTHER_UUID)]
    assert train.validate_devices(job, 1, fake_cuda(devices)) is True


def test_unpinned_multi_gpu_job_accepts_exact_count():
    job = {"assigned_gpus": [], "gpu_count": 2}
    devices = [device(), device(OTHER_UUID)]
    assert train.validate_devices(job, 2, fake_cuda(devices)) is True


def test_unavailable_cuda_is_a_device_error():
    with pytest.raises(DeviceError, match="unavailable"):
        train.validate_devices({}, 1, fake_cuda([device()], available=False))


@pytest.mark.parametrize(
    "assigned, visible",
    [
        (f"GPU-{UUID.upper()}", UUID),
        (UUID, f"GPU-{UUID}"),
        (f"  gpu-{UUID}  ", UUID.upper()),
    ],
)
def test_uuid_comparison_ignores_prefix_and_case(assigned, visible):
    job = {"assigned_gpus": [assignment(assigned)]}
    assert train.validate_devices(job, 1, fake_cuda([device(visible)])) is True


def test_uuid_mismatch_is_a_device_error():
    job = {"assigned_gpus": [assignment(), assignment(OTHER_UUID, 1)], "gpu_count": 2}
    devices = [device(), device("00000000-0000-0000-0000-000000000000")]
    with pytest.raises(DeviceError, match="do not match"):
        train.validate_devices(job, 2, fake_cuda(devices))


def test_minimum_memory_applies_to_every_used_device():
    job = {
        "assigned_gpus": [assignment(), assignment(OTHER_UUID, 1)],
        "gpu_count": 2,
        "min_gpu_memory_gib": 20,
    }
    devices = [device(memory_gib=24), device(OTHER_UUID, memory_gib=16)]
    with pytest.raises(DeviceError, match="20 GiB"):
        train.validate_devices(job, 2, fake_cuda(devices))


@pytest.mark.parametrize(
    "capabilities, bf16",
    [([(8, 0), (9, 0)], True), ([(8, 6), (7, 5)], False), ([(12, 0)], True)],
)
def test_bf16_requires_ampere_or_newer_on_every_device(capabilities, bf16):
    devices = [
        device(f"{index:08d}-0000-0000-0000-000000000000", capability=capability)
        for index, capability in enumerate(capabilities)
    ]
    job = {
        "assigned_gpus": [assignment(item.uuid, i) for i, item in enumerate(devices)],
        "gpu_count": len(devices),
    }
    assert train.validate_devices(job, len(devices), fake_cuda(devices)) is bf16


@pytest.mark.parametrize("version", [None, "4.6.0", "4.7.0"])
def test_executor_version_must_match(version):
    with patch.object(train, "installed_swift_version", return_value=version):
        with pytest.raises(RunnerError, match="ms-swift 4.6.1") as caught:
            train.check_executor()
    assert caught.value.category == "executor"


@pytest.mark.parametrize("installed, fails", [(None, True), (object(), False)])
def test_use_vllm_requires_vllm_in_the_image(installed, fails):
    with (
        patch.object(train, "installed_swift_version", return_value="4.6.1"),
        patch.object(train, "find_spec", return_value=installed),
    ):
        if fails:
            with pytest.raises(TrainingInputError, match="vLLM"):
                train.check_executor({"use_vllm": True})
        else:
            train.check_executor({"use_vllm": True})
        train.check_executor({"use_vllm": False})


# Full runner flow


class Harness:
    """Run ``train.main`` with fake CUDA, model download and executor."""

    def __init__(self, root: Path, monkeypatch, cuda_devices=None):
        self.root = root
        self.output = root / "output"
        self.job_path = root / "job.json"
        self.calls = []
        self.exit_code = 0
        self.log_lines = []
        self.on_run = None
        scratch = root / "scratch"
        scratch.mkdir()
        model = root / "model"
        model.mkdir()
        monkeypatch.setenv("TMPDIR", str(scratch))
        monkeypatch.delenv("NPROC_PER_NODE", raising=False)
        monkeypatch.delenv("GPUSTACK_TRAINING_PROBE_TIMING", raising=False)
        monkeypatch.setitem(
            sys.modules,
            "torch",
            SimpleNamespace(cuda=fake_cuda(cuda_devices or [device()])),
        )
        monkeypatch.setattr(train, "installed_swift_version", lambda: "4.6.1")
        monkeypatch.setattr(
            train, "resolve_model", lambda job, output, role, rev: (model, REVISION)
        )
        monkeypatch.setattr(train.signal, "signal", lambda *args: None)
        harness = self

        def run(executor, command, env, cwd, log):
            return harness._run(executor, command, env, cwd, log)

        monkeypatch.setattr(train.Executor, "run", run)

    def _run(self, executor, command, env, cwd, log):
        self.calls.append(SimpleNamespace(command=command, env=env, cwd=cwd))
        for line in self.log_lines:
            log.write(line)
        if self.on_run is not None:
            self.on_run(executor)
        if self.exit_code == 0:
            self.save_checkpoint(5)
        return self.exit_code

    def save_checkpoint(self, step, world_size=1):
        path = self.output / "checkpoints" / f"checkpoint-{step}"
        path.mkdir(parents=True)
        (path / "adapter_model.safetensors").write_bytes(b"weights")
        (path / "adapter_config.json").write_text(
            json.dumps({"base_model_name_or_path": "/local/snapshot", "r": 8})
        )
        (path / "trainer_state.json").write_text(json.dumps({"global_step": step}))
        for name in ("scheduler.pt", "optimizer.pt", "rng_state.pth"):
            (path / name).write_bytes(b"")
        commit_checkpoint(path, step, world_size, "ddp")

    def main(self, job, *flags):
        self.job_path.write_text(json.dumps(job), encoding="utf-8")
        return train.main([*flags, str(self.job_path), str(self.output)])

    def read(self, name):
        return json.loads((self.output / name).read_text(encoding="utf-8"))


@pytest.fixture
def harness(tmp_path, monkeypatch):
    return Harness(tmp_path, monkeypatch)


def test_successful_attempt_writes_result_and_exports_adapter(harness):
    assert harness.main(sft_job(), "--verify-gpu-assignment") == 0

    result = harness.read("result.json")
    assert result["attempt"] == 1
    assert result["checkpoint"] == "checkpoints/checkpoint-5"
    assert result["executor"] == {"name": "ms-swift", "version": "4.6.1"}
    assert result["model_id"] == "Qwen/Qwen2.5-0.5B-Instruct"
    assert result["model_revision"] == REVISION
    assert result["step"] == 5
    assert result["calibration_runtime"] == {
        "precision": "bf16",
        "signature": "sig-1",
        "model_revision": REVISION,
        "teacher_model_revision": None,
    }
    artifact = harness.output / result["artifact"]
    assert artifact.parent == harness.output
    assert artifact.name.startswith("adapter-1-")
    config = json.loads((artifact / "adapter_config.json").read_text())
    assert config == {
        "base_model_name_or_path": "Qwen/Qwen2.5-0.5B-Instruct",
        "r": 8,
        "revision": REVISION,
    }
    assert (artifact / "adapter_model.safetensors").read_bytes() == b"weights"
    assert not (harness.output / "training-error.json").exists()

    (call,) = harness.calls
    assert call.command[3:5] == ["swift.cli.main", "sft"]
    assert call.env["NPROC_PER_NODE"] == "1"
    assert call.cwd.parent == harness.root / "scratch"
    manifest = harness.read("input-manifest.json")
    assert manifest["model_revision"] == REVISION


def test_unpinned_attempt_omits_calibration_runtime(harness):
    job = sft_job(assigned_gpus=[])
    assert harness.main(job) == 0
    assert "calibration_runtime" not in harness.read("result.json")


def test_retry_resumes_last_complete_checkpoint(harness):
    assert harness.main(sft_job()) == 0
    harness.calls.clear()
    harness.exit_code = 1
    harness.log_lines = ["RuntimeError: boom"]
    assert harness.main(sft_job(attempt=2, checkpoint="checkpoints/checkpoint-5")) == 1
    command = harness.calls[0].command
    resume = command[command.index("--resume_from_checkpoint") + 1]
    assert resume == str(harness.output / "checkpoints" / "checkpoint-5")


@pytest.mark.parametrize(
    "line, category",
    [
        ("torch.OutOfMemoryError: CUDA out of memory. Tried to allocate", "oom"),
        ("torch.distributed.DistBackendError: NCCL error in: ...", "device"),
        ("ValueError: something unexpected", "executor"),
    ],
)
def test_failed_executor_is_classified_from_its_output(harness, line, category):
    harness.exit_code = 1
    harness.log_lines = ["[rank0] step 1", line]
    assert harness.main(sft_job()) == 1
    error = harness.read("training-error.json")
    assert error["category"] == category
    # The message is a fixed sentence; the raw executor line stays in the log.
    assert line not in error["message"]
    text = (harness.output / "training-error.txt").read_text(encoding="utf-8")
    assert text == error["message"]
    assert line in (harness.output / "training.log").read_text()
    assert not (harness.output / "result.json").exists()


def test_input_error_does_not_echo_private_rows(harness):
    secret = "SECRET-ROW-CONTENT-42"
    job = sft_job(
        dataset={"rows": [{"messages": [{"role": "user", "content": secret}]}]}
    )
    assert harness.main(job) == 1
    error = harness.read("training-error.json")
    assert error["category"] == "input"
    assert error["message"] == (
        "Dataset train row 1: SFT requires a user prompt and a final assistant reply."
    )
    for name in ("training-error.json", "training-error.txt", "training.log"):
        assert secret not in (harness.output / name).read_text(encoding="utf-8")
    assert harness.calls == []


def grpo_job(**options):
    return sft_job(
        recipe="grpo",
        training_options=options,
        dataset={
            "rows": [
                {"messages": [{"role": "user", "content": "1 + 1?"}], "answer": "2"}
            ]
        },
    )


def test_vllm_rollout_is_rejected_before_launch_without_vllm(harness, monkeypatch):
    monkeypatch.setattr(train, "find_spec", lambda name: None)
    assert harness.main(grpo_job(use_vllm=True)) == 1
    error = harness.read("training-error.json")
    assert error["category"] == "input"
    assert "vLLM variant" in error["message"]
    assert harness.calls == []


@pytest.mark.parametrize("vllm_installed", [True, False])
def test_grpo_launch_with_and_without_vllm_image(harness, monkeypatch, vllm_installed):
    spec = object() if vllm_installed else None
    monkeypatch.setattr(train, "find_spec", lambda name: spec)
    assert harness.main(grpo_job(use_vllm=vllm_installed)) == 0
    (call,) = harness.calls
    command = call.command
    use_vllm = command[command.index("--use_vllm") + 1]
    assert use_vllm == ("true" if vllm_installed else "false")
    assert ("--vllm_mode" in command) is vllm_installed
    if vllm_installed:
        assert command[command.index("--vllm_mode") + 1] == "colocate"


def test_verify_gpu_assignment_requires_an_assignment(harness):
    assert harness.main(sft_job(assigned_gpus=[]), "--verify-gpu-assignment") == 1
    error = harness.read("training-error.json")
    assert error == {
        "category": "input",
        "message": "This training attempt requires a GPU assignment.",
    }


def test_injected_process_count_must_match_job(harness, monkeypatch):
    monkeypatch.setenv("NPROC_PER_NODE", "2")
    assert harness.main(sft_job()) == 1
    error = harness.read("training-error.json")
    assert error["category"] == "device"
    assert "2 training process" in error["message"]


def test_device_mismatch_is_reported_before_launch(tmp_path, monkeypatch):
    harness = Harness(tmp_path, monkeypatch, [device(OTHER_UUID)])
    assert harness.main(sft_job()) == 1
    assert harness.read("training-error.json")["category"] == "device"
    assert harness.calls == []


def test_each_attempt_starts_a_fresh_log_and_clears_old_errors(harness):
    harness.output.mkdir()
    (harness.output / "training.log").write_text("previous attempt\n")
    (harness.output / "training-error.json").write_text("{}")
    (harness.output / "training-error.txt").write_text("old")
    assert harness.main(sft_job()) == 0
    log = (harness.output / "training.log").read_text()
    assert "previous attempt" not in log
    assert "Starting ms-swift: swift.cli.main sft" in log
    assert not (harness.output / "training-error.json").exists()
    assert not (harness.output / "training-error.txt").exists()


def test_stop_during_training_exits_143_without_result(harness):
    harness.on_run = lambda executor: setattr(executor, "requested", True)
    assert harness.main(sft_job()) == train.STOPPED_EXIT_CODE
    assert not (harness.output / "result.json").exists()
    assert not (harness.output / "training-error.json").exists()


def test_stop_before_launch_exits_143(harness, monkeypatch):
    def stop(path):
        raise train.StopRequested()

    monkeypatch.setattr(train, "load_job", stop)
    assert harness.main(sft_job()) == train.STOPPED_EXIT_CODE
    assert harness.calls == []
    assert not (harness.output / "training-error.json").exists()


def test_signal_before_launch_creates_stop_file_and_raises(tmp_path):
    executor = train.Executor(tmp_path / "stop" / "requested")
    with pytest.raises(train.StopRequested):
        executor.handle(signal.SIGTERM, None)
    assert executor.requested
    assert (tmp_path / "stop" / "requested").exists()


# Signal forwarding with a real child process

_TRAPS_SIGTERM = """
import signal, time
def on_term(*args):
    print("child received SIGTERM", flush=True)
signal.signal(signal.SIGTERM, on_term)
print("ready", flush=True)
while True:
    time.sleep(0.05)
"""
_STOPS_ON_FILE = """
import os, sys, time
print("ready", flush=True)
while not os.path.exists(sys.argv[1]):
    time.sleep(0.02)
print("saved and stopped", flush=True)
"""


class ListLog:
    def __init__(self):
        self.lines = []

    def write(self, text):
        self.lines.append(text)

    @property
    def text(self):
        return "".join(self.lines)


def _run_child(tmp_path, script, monkeypatch):
    monkeypatch.setenv("GPUSTACK_TRAINING_STOP_GRACE_SECONDS", "1")
    monkeypatch.setenv("GPUSTACK_TRAINING_KILL_GRACE_SECONDS", "1")
    stop_file = tmp_path / "stop-requested"
    executor = train.Executor(stop_file)
    log = ListLog()
    timer = threading.Timer(0.3, executor.handle, args=(signal.SIGTERM, None))
    timer.start()
    try:
        command = [sys.executable, "-c", script, str(stop_file)]
        returncode = executor.run(command, {}, tmp_path, log)
    finally:
        timer.cancel()
    return executor, stop_file, log, returncode


def test_sigterm_escalates_to_process_group_then_sigkill(tmp_path, monkeypatch):
    executor, stop_file, log, returncode = _run_child(
        tmp_path, _TRAPS_SIGTERM, monkeypatch
    )
    assert executor.requested
    assert stop_file.exists()
    assert "child received SIGTERM" in log.text
    assert returncode == -signal.SIGKILL


def test_executor_that_honors_stop_file_is_not_signalled(tmp_path, monkeypatch):
    executor, stop_file, log, returncode = _run_child(
        tmp_path, _STOPS_ON_FILE, monkeypatch
    )
    assert returncode == 0
    assert "saved and stopped" in log.text
    # The pending escalation is cancelled once the executor exits.
    assert all(timer.finished.is_set() for timer in executor._timers)


def test_runner_errors_keep_their_category():
    error = TrainingInputError("bad option")
    assert error.category == "input"
    assert RunnerError("x", "network").category == "network"


def test_split_file_job_streams_records_to_the_executor(harness):
    import hashlib

    row = sft_job()["dataset"]["rows"][0]
    data = (json.dumps(row) + "\n").encode() * 3
    (harness.root / "dataset-train.jsonl").write_bytes(data)
    split = {
        "path": "dataset-train.jsonl",
        "sha256": hashlib.sha256(data).hexdigest(),
        "size_bytes": len(data),
        "row_count": 3,
    }
    seen = {}

    def capture(executor):
        command = harness.calls[0].command
        dataset = Path(command[command.index("--dataset") + 1])
        seen["train"] = dataset.read_text(encoding="utf-8").splitlines()
        seen["validation"] = (dataset.parent / "validation.jsonl").exists()

    harness.on_run = capture
    job = sft_job(dataset={"storage": "s3", "splits": {"train": split}})
    assert harness.main(job) == 0
    assert [json.loads(line) for line in seen["train"]] == [row] * 3
    assert seen["validation"] is False
