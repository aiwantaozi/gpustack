"""Entry point for one post-training attempt, executed by ms-swift 4.6.1.

Usage: ``train.py [--verify-gpu-assignment | --tokenizer-preview] job.json output``

The runner validates the job and the container's GPUs, downloads models to
pinned local directories, writes ms-swift JSONL datasets, launches
``swift sft|rlhf`` on ``NPROC_PER_NODE`` processes, and turns the outcome into
the Worker contract: ``metrics.jsonl``, ``checkpoints/checkpoint-N/.complete``,
``result.json``, ``training-error.json``/``.txt`` and ``training.log``.
"""

import argparse
import collections
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from importlib import metadata
from importlib.util import find_spec
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from checkpoints import atomic_json, last_checkpoint, resume_checkpoint
from errors import (
    DeviceError,
    RunnerError,
    TrainingInputError,
    category_message,
    classify_exception,
    classify_text,
    clear_errors,
    write_error,
)
from model_sources import check_opd_tokenizers, resolve_model
from swift_command import (
    SWIFT_VERSION,
    LaunchPaths,
    swift_command,
    swift_environment,
)
from training_job import (
    assigned_gpus,
    input_key,
    iter_dataset_records,
    job_gpu_count,
    load_job,
    normalized_uuid,
    write_jsonl,
)

EXECUTOR = {"name": "ms-swift", "version": SWIFT_VERSION}
STOPPED_EXIT_CODE = 143
LOG_TAIL_LINES = 400
ADAPTER_FILES = ("adapter_model.safetensors", "adapter_config.json")


class StopRequested(BaseException):
    """SIGTERM arrived before the executor was running.

    A BaseException, so that ``except Exception`` blocks around downloads and
    validation do not turn the stop into a classified failure.
    """


def _grace_seconds(name: str, default: float) -> float:
    try:
        return max(1.0, float(os.getenv(name, default)))
    except ValueError:
        return default


class TrainingLog:
    """Tee runner and executor output to ``training.log`` and stdout."""

    def __init__(self, path: Path):
        # The Worker removes the previous attempt's log; start a fresh file.
        self._stream = path.open("w", encoding="utf-8", errors="replace")
        self.tail = collections.deque(maxlen=LOG_TAIL_LINES)

    def write(self, text: str) -> None:
        if not text.endswith("\n"):
            text += "\n"
        self._stream.write(text)
        self._stream.flush()
        sys.stdout.write(text)
        sys.stdout.flush()
        self.tail.append(text)

    def close(self) -> None:
        self._stream.close()


class Executor:
    """Run the executor process group and stop it gracefully on SIGTERM.

    SIGTERM first creates the stop file. The plugin callback sees it at the next
    optimizer step on every rank, saves a checkpoint and ends training, and
    ms-swift exits normally. If the executor is still running after
    ``GPUSTACK_TRAINING_STOP_GRACE_SECONDS`` the runner forwards SIGTERM to the
    whole process group (torchrun relays it to the ranks), then SIGKILL after
    ``GPUSTACK_TRAINING_KILL_GRACE_SECONDS``. The runner always exits by
    itself, so the container is never killed by the runtime.
    """

    def __init__(self, stop_file: Path):
        self.stop_file = stop_file
        self.requested = False
        self.process: Optional[subprocess.Popen] = None
        self._timers: List[threading.Timer] = []

    def install(self) -> None:
        signal.signal(signal.SIGTERM, self.handle)
        signal.signal(signal.SIGINT, self.handle)

    def handle(self, signum, frame) -> None:
        first = not self.requested
        self.requested = True
        if first:
            try:
                self.stop_file.parent.mkdir(parents=True, exist_ok=True)
                self.stop_file.touch()
            except OSError:
                pass
        if self.process is None:
            raise StopRequested()
        if first:
            self._schedule(
                _grace_seconds("GPUSTACK_TRAINING_STOP_GRACE_SECONDS", 120),
                self._terminate,
            )

    def _schedule(self, delay: float, action) -> None:
        timer = threading.Timer(delay, action)
        timer.daemon = True
        timer.start()
        self._timers.append(timer)

    def _signal_group(self, signum) -> None:
        process = self.process
        if process is None or process.poll() is not None:
            return
        try:
            os.killpg(process.pid, signum)
        except (ProcessLookupError, PermissionError):
            pass

    def _terminate(self) -> None:
        self._signal_group(signal.SIGTERM)
        self._schedule(
            _grace_seconds("GPUSTACK_TRAINING_KILL_GRACE_SECONDS", 20),
            lambda: self._signal_group(signal.SIGKILL),
        )

    def run(self, command: List[str], env: Dict[str, str], cwd: Path, log) -> int:
        self.process = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            cwd=str(cwd),
            env=env,
            start_new_session=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        if self.requested:
            # A stop that raced the launch still reaches the plugin via the file.
            self._schedule(
                _grace_seconds("GPUSTACK_TRAINING_STOP_GRACE_SECONDS", 120),
                self._terminate,
            )
        for line in self.process.stdout:
            log.write(line)
        returncode = self.process.wait()
        for timer in self._timers:
            timer.cancel()
        return returncode


def installed_swift_version() -> Optional[str]:
    try:
        return metadata.version("ms-swift")
    except metadata.PackageNotFoundError:
        return None


def check_executor(options: Optional[Dict[str, Any]] = None) -> None:
    version = installed_swift_version()
    if version != SWIFT_VERSION:
        raise RunnerError(
            f"The training image must contain ms-swift {SWIFT_VERSION}, "
            f"found {version or 'none'}.",
            "executor",
        )
    # Only the vLLM image (Dockerfile.vllm) can generate with vLLM; the default
    # image generates with Transformers. The installed package is checked
    # rather than an image label so the two can never disagree; find_spec does
    # not import vLLM.
    if (options or {}).get("use_vllm") and find_spec("vllm") is None:
        raise TrainingInputError(
            "use_vllm requires the vLLM variant of the training image."
        )


def _device_uuid(properties) -> str:
    return normalized_uuid(str(getattr(properties, "uuid", "") or ""))


def validate_devices(job: Dict[str, Any], world_size: int, cuda) -> bool:
    """Check the visible CUDA devices against the assignment.

    Args:
        job: The validated job.
        world_size: The number of ranks to launch.
        cuda: ``torch.cuda``, injected for tests.

    Returns:
        Whether every device supports bfloat16 (compute capability 8.0+).
    """
    devices = assigned_gpus(job)
    minimum = job.get("min_gpu_memory_gib")
    if not cuda.is_available():
        raise DeviceError(
            "CUDA is unavailable in the training container. Check the Worker's "
            "GPU runtime."
        )
    count = cuda.device_count()
    # Pinned devices must all be visible. A Worker that cannot pin devices
    # gives the job the whole node: a multi-GPU job must then see exactly
    # gpu_count devices, and a single-GPU job runs on the first visible one.
    exact = bool(devices) or world_size > 1
    if count != world_size if exact else count < 1:
        raise DeviceError(
            f"The training container needs {world_size} CUDA device(s), but sees "
            f"{count}. Check the Worker's GPU device mapping."
        )
    try:
        properties = [cuda.get_device_properties(index) for index in range(world_size)]
    except RuntimeError as error:
        raise DeviceError(
            "Could not inspect the assigned CUDA devices. Check the Worker's GPU "
            "runtime."
        ) from error
    if devices and {normalized_uuid(device["uuid"]) for device in devices} != {
        _device_uuid(item) for item in properties
    }:
        raise DeviceError(
            "The container's CUDA devices do not match the assigned GPUs. Check "
            "the Worker's GPU device mapping."
        )
    if minimum is not None and any(
        item.total_memory < minimum * 1024**3 for item in properties
    ):
        raise DeviceError(
            f"Training requires at least {minimum} GiB of total memory on each GPU. "
            "An assigned device's CUDA capacity falls below this requirement."
        )
    return all((item.major, item.minor) >= (8, 0) for item in properties)


def load_manifest(output: Path, job, options) -> Dict[str, Any]:
    """Revisions resolved by the first attempt, reused by every retry."""
    identity = input_key(job, options)
    path = output / "input-manifest.json"
    refs = {
        "identity": identity,
        "model_revision": job.get("model_revision"),
        "teacher_model_revision": job.get("teacher_model_revision"),
    }
    if path.exists():
        try:
            existing = json.loads(path.read_text(encoding="utf-8"))
        except ValueError:
            existing = {}
        if existing.get("identity") != identity:
            raise TrainingInputError(
                "The job no longer matches the checkpoints in its output directory."
            )
        refs.update(existing)
    return refs


def write_datasets(job, options, directory: Path) -> Tuple[Path, Optional[Path]]:
    directory.mkdir(parents=True, exist_ok=True)
    train = directory / "train.jsonl"
    # Records stream from the split file or rows straight to disk, so a large
    # dataset never sits in memory whole.
    write_jsonl(train, iter_dataset_records(job, options, "train"))
    validation = directory / "validation.jsonl"
    if not write_jsonl(validation, iter_dataset_records(job, options, "validation")):
        validation.unlink()
        return train, None
    return train, validation


def export_adapter(checkpoint: Path, output: Path, job, refs) -> Path:
    """Copy the final adapter into a new job-relative directory.

    Checkpoints are rotated by later saves; the artifact must not be. The
    adapter records the selected model ID and revision rather than the local
    snapshot path used for loading.
    """
    if not all((checkpoint / name).is_file() for name in ADAPTER_FILES):
        raise RunnerError("The executor did not create a deployable adapter.")
    artifact = Path(tempfile.mkdtemp(prefix=f"adapter-{job['attempt']}-", dir=output))
    shutil.copyfile(
        checkpoint / "adapter_model.safetensors",
        artifact / "adapter_model.safetensors",
    )
    config = json.loads((checkpoint / "adapter_config.json").read_text("utf-8"))
    config["base_model_name_or_path"] = job["model_id"]
    config["revision"] = refs["model_revision"]
    atomic_json(artifact / "adapter_config.json", config)
    return artifact


def _checkpoint_step(checkpoint: Path) -> int:
    try:
        state = json.loads((checkpoint / "trainer_state.json").read_text("utf-8"))
        return int(state["global_step"])
    except (OSError, ValueError, KeyError, TypeError):
        return int(checkpoint.name.split("-")[1])


def write_result(output: Path, job, refs, bf16: bool) -> None:
    checkpoint = last_checkpoint(output / "checkpoints")
    if checkpoint is None:
        raise RunnerError("The executor finished without a complete checkpoint.")
    artifact = export_adapter(checkpoint, output, job, refs)
    root = output.resolve()
    result = {
        "attempt": job["attempt"],
        "artifact": artifact.resolve().relative_to(root).as_posix(),
        "checkpoint": checkpoint.resolve().relative_to(root).as_posix(),
        "executor": dict(EXECUTOR),
        "model_id": job["model_id"],
        "model_revision": refs["model_revision"],
        "step": _checkpoint_step(checkpoint),
    }
    if assigned_gpus(job):
        # The revisions actually loaded and the precision selected on the
        # verified devices for this successful attempt.
        result["calibration_runtime"] = {
            "precision": "bf16" if bf16 else "fp32",
            "signature": job.get("calibration_device_signature"),
            "model_revision": refs["model_revision"],
            "teacher_model_revision": refs["teacher_model_revision"],
        }
    atomic_json(output / "result.json", result)


def _scratch(attempt: int) -> Path:
    base = Path(os.getenv("TMPDIR") or tempfile.gettempdir())
    return Path(tempfile.mkdtemp(prefix=f"gpustack-swift-{attempt}-", dir=base))


def prepare(job, options, output: Path, log):
    """Validate devices, choose the resume point and resolve models.

    Returns:
        ``(refs, bf16, model_dir, teacher_dir, resume)``.
    """
    import torch

    check_executor(options)
    world_size = job_gpu_count(job)
    injected = os.getenv("NPROC_PER_NODE")
    if injected and injected != str(world_size):
        raise DeviceError(
            f"The Worker started {injected} training process(es) for a "
            f"{world_size}-GPU job."
        )
    bf16 = validate_devices(job, world_size, torch.cuda)
    resume = resume_checkpoint(
        output / "checkpoints",
        job["attempt"],
        world_size,
        options["distributed"],
        job.get("checkpoint"),
    )
    refs = load_manifest(output, job, options)
    log.write(f"Resolving models for {job['recipe']} on {world_size} GPU(s).")
    model, refs["model_revision"] = resolve_model(
        job, output, "model", refs["model_revision"]
    )
    teacher = None
    if job["recipe"] == "opd":
        teacher, refs["teacher_model_revision"] = resolve_model(
            job, output, "teacher_model", refs["teacher_model_revision"]
        )
        log.write("Checking OPD student and teacher tokenizers.")
        check_opd_tokenizers(model, teacher)
    atomic_json(output / "input-manifest.json", refs)
    return refs, bf16, model, teacher, resume


def run_training(job, options, output: Path, log, executor: Executor) -> int:
    started = os.getenv("GPUSTACK_TRAINING_PROBE_TIMING") == "1"
    probe_started_at = time.monotonic() if started else None
    refs, bf16, model, teacher, resume = prepare(job, options, output, log)
    scratch = _scratch(job["attempt"])
    executor.stop_file = scratch / "stop-requested"
    if executor.requested:
        return STOPPED_EXIT_CODE
    train, validation = write_datasets(job, options, scratch / "data")
    paths = LaunchPaths(output, train, validation, model, teacher, resume)
    command = swift_command(job, options, paths, bf16)
    env = swift_environment(
        job, options, output, scratch, executor.stop_file, probe_started_at
    )
    if resume is not None:
        log.write(f"Resuming from {resume.name}.")
    log.write("Starting ms-swift: " + " ".join(command[3:5]))
    returncode = executor.run(command, env, scratch, log)
    if executor.requested:
        log.write("Training stopped on request.")
        return STOPPED_EXIT_CODE
    if returncode != 0:
        category = classify_text(log.tail)
        raise RunnerError(category_message(category), category)
    write_result(output, job, refs, bf16)
    log.write("Training finished.")
    return 0


def _fail(output: Path, log: Optional[TrainingLog], error: BaseException) -> int:
    category = classify_exception(error)
    message = str(error) if isinstance(error, RunnerError) else None
    message = message or category_message(category)
    if log is not None:
        log.write("".join(traceback.format_exception(error)))
    write_error(output, category, message)
    print(f"Training failed: {message}", file=sys.stderr)
    return 1


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--tokenizer-preview", action="store_true")
    mode.add_argument("--verify-gpu-assignment", action="store_true")
    parser.add_argument("job", type=Path)
    parser.add_argument("output", type=Path)
    cli = parser.parse_args(argv)
    output = cli.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if cli.tokenizer_preview:
        from tokenizer_preview import run_tokenizer_preview

        return run_tokenizer_preview(cli.job, output)
    clear_errors(output)
    log = TrainingLog(output / "training.log")
    executor = Executor(output / ".stop-requested")
    executor.install()
    try:
        job, options = load_job(cli.job)
        if cli.verify_gpu_assignment and not assigned_gpus(job):
            raise TrainingInputError("This training attempt requires a GPU assignment.")
        return run_training(job, options, output, log, executor)
    except StopRequested:
        log.write("Training stopped on request before the executor started.")
        return STOPPED_EXIT_CODE
    except Exception as error:
        return _fail(output, log, error)
    finally:
        log.close()


if __name__ == "__main__":
    sys.exit(main())
