"""Run a training attempt as a short-lived workload on an opted-in worker."""

import json
import logging
import math
import os
import tempfile
from zipfile import ZIP_STORED, ZipFile
from pathlib import Path

from gpustack_runtime.deployer import (
    Container,
    ContainerEnv,
    ContainerExecution,
    ContainerMount,
    ContainerMountModeEnum,
    ContainerResources,
    ContainerRestartPolicyEnum,
    DockerDeployer,
    WorkloadPlan,
    WorkloadStatusStateEnum,
    create_workload,
    delete_workload,
    get_workload,
)

from gpustack.schemas.post_training import (
    MAX_TRAJECTORY_EVENTS,
    MAX_TRAJECTORY_LINE_BYTES,
    TRAINING_LOG_LIMIT,
    TrainingTrajectoryEvent,
)
from gpustack.utils.post_training import (
    GIB,
    is_tokenizer_preview_worker,
    is_training_worker,
    training_cuda_devices,
    training_gpu_memory_bytes,
)
from gpustack.utils.runtime import transform_workload_plan
from gpustack.worker.container_logs import _read_runtime_logs
from gpustack.worker.post_training_tokenizer_preview import TrainingTokenizerPreview
from gpustack.schemas.post_training_calibration import TrainingCalibrationRuntime
from gpustack.utils.post_training_calibration import (
    calibration_device_signature,
    training_image_digest,
)

logger = logging.getLogger(__name__)

TERMINAL_WORKLOAD_STATES = {
    WorkloadStatusStateEnum.INACTIVE,
    WorkloadStatusStateEnum.FAILED,
}


def _workload_log_tail(name: str) -> str | None:
    try:
        stream = _read_runtime_logs(name=name, tail=250, timestamps=True, follow=False)
        try:
            chunks = (stream,) if isinstance(stream, (str, bytes)) else stream
            tail = ""
            for chunk in chunks:
                if isinstance(chunk, bytes):
                    chunk = chunk.decode("utf-8", errors="replace")
                tail = (tail + chunk[-TRAINING_LOG_LIMIT:])[-TRAINING_LOG_LIMIT:]
            return tail or None
        finally:
            close = getattr(stream, "close", None)
            if close is not None:
                close()
    except Exception:
        logger.debug(
            "Could not read the training workload log for %s", name, exc_info=True
        )
        return None


def _points(path: Path, attempt: int) -> list[dict]:
    if not path.is_file():
        return []
    observations = []
    with path.open(encoding="utf-8") as stream:
        for seq, line in enumerate(stream, 1):
            # Leave the writer's final partial line for the next poll.
            if not line.endswith("\n"):
                break
            try:
                point = json.loads(line)
                if point.get("attempt", attempt) == attempt and math.isfinite(
                    point["value"]
                ):
                    observations.append(
                        {
                            "seq": seq,
                            "step": point["step"],
                            "name": point["name"],
                            "value": point["value"],
                        }
                    )
            except (ValueError, TypeError, KeyError):
                logger.warning("Ignoring an invalid training metric")
    return observations


def _trajectories(path: Path, attempt: int) -> list[dict]:
    if not path.is_file():
        return []
    events = []
    with path.open("rb") as stream:
        while len(events) < MAX_TRAJECTORY_EVENTS:
            line = stream.readline(MAX_TRAJECTORY_LINE_BYTES)
            # Keep an incomplete final line for the next poll.
            if not line.endswith(b"\n"):
                break
            try:
                event = TrainingTrajectoryEvent.model_validate_json(line)
            except ValueError:
                logger.warning("Ignoring an invalid training trajectory event")
                break
            if event.attempt == attempt:
                events.append(event.model_dump())
    return events


def _contained_path(root: Path, value: str) -> Path:
    path = (root / value).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError("Training artifact escaped the output directory")
    return path


def _checkpoint(output: Path) -> str | None:
    checkpoints = output / "checkpoints"
    if not checkpoints.is_dir():
        return None
    candidates = {}
    for path in checkpoints.glob("checkpoint-*"):
        number = path.name.removeprefix("checkpoint-")
        complete = all(
            (path / name).is_file()
            for name in (
                ".complete",
                "optimizer.pt",
                "scheduler.pt",
                "trainer_state.json",
                "adapter_config.json",
                "adapter_model.safetensors",
                "rng_state.pth",
            )
        )
        if (
            number.isdigit()
            and complete
            and path.resolve().is_relative_to(output.resolve())
        ):
            candidates[int(number)] = path
    if candidates:
        return str(candidates[max(candidates)].relative_to(output))
    return None


class PostTrainingManager:
    def __init__(self, worker_id_getter, clientset_getter, config):
        self._worker_id = worker_id_getter
        self._clientset = clientset_getter
        self._config = config
        self._image = os.getenv("GPUSTACK_POST_TRAINING_IMAGE")
        self._directory = Path(config.data_dir) / "post-training"
        self._tokenizer_preview = (
            TrainingTokenizerPreview(config, self._image, self._directory)
            if self._image
            and os.getenv("GPUSTACK_POST_TRAINING_TOKENIZER_PREVIEW", "").lower()
            in ("1", "true", "yes")
            else None
        )

    def sync(self):
        if not self._image or not self._worker_id():
            return
        try:
            clientset = self._clientset()
            worker = clientset.workers.get(self._worker_id(), use_cache=False)
            client = clientset.http_client.get_httpx_client()
            if self._tokenizer_preview and is_tokenizer_preview_worker(worker):
                try:
                    self._tokenizer_preview.sync(client, worker)
                except Exception:
                    logger.exception("Could not reconcile the tokenizer preview")
            # The server independently checks the worker's identity and pool.
            if not is_training_worker(worker):
                return
            response = client.post(
                "/post-training/worker/claim",
                json={
                    "worker_id": worker.id,
                    "supports_gpu_pinning": DockerDeployer.is_supported(),
                },
            )
            response.raise_for_status()
            job = response.json()
            if job is not None:
                self._reconcile(client, worker, job)
        except Exception:
            logger.exception("Could not reconcile the training attempt")

    def _reconcile(self, client, worker, job):
        job_id, attempt = int(job["id"]), int(job["attempt"])
        name = f"gpustack-training-{worker.id}-{job_id}-{attempt}"
        root = self._directory / str(job_id)
        inputs = root / f"attempt-{attempt}"
        output = root / "output"
        workload = get_workload(name)
        if job["state"] in {"cancelling", "cancel_requested"}:
            logs = None
            if workload is not None:
                logs = _workload_log_tail(name)
                delete_workload(name)
                if get_workload(name) is not None:
                    return
            self._report(client, worker.id, job, "cancelled", output, logs=logs)
            return
        if workload is None:
            if inputs.exists():
                self._report(
                    client,
                    worker.id,
                    job,
                    "failed",
                    output,
                    error="Training workload disappeared. Resume from a checkpoint.",
                )
                return
            try:
                self._launch(worker, job, name, inputs, output)
            except Exception as exc:
                logger.exception("Training workload launch failed")
                # A timed-out creation request might still have started a container.
                if get_workload(name) is None:
                    self._report(
                        client, worker.id, job, "failed", output, error=str(exc)[:500]
                    )
            return
        if workload.state not in TERMINAL_WORKLOAD_STATES:
            self._report(
                client, worker.id, job, "running", output, logs=_workload_log_tail(name)
            )
            return
        self._finish(client, worker.id, job, workload, name, output)

    def _launch(self, worker, job, name, inputs, output):
        device_index = _training_gpu_index(worker, job)
        image_digest = training_image_digest(self._image)
        if job.get("assigned_gpu") and image_digest:
            device = next(
                device
                for device in training_cuda_devices(worker)
                if device.index == device_index
            )
            signature = calibration_device_signature(device, image_digest)
            if signature:
                job = {**job, "calibration_device_signature": signature}
        inputs.mkdir(parents=True, mode=0o700)
        output.mkdir(parents=True, exist_ok=True, mode=0o700)
        (output / "result.json").unlink(missing_ok=True)
        (output / "training-error.txt").unlink(missing_ok=True)
        config = inputs / "job.json"
        config.write_text(json.dumps(job), encoding="utf-8")
        config.chmod(0o600)
        cache = self._directory / "model-cache"
        cache.mkdir(exist_ok=True, mode=0o700)
        local_models = os.getenv("GPUSTACK_POST_TRAINING_MODEL_DIR")
        mounts = [
            ContainerMount(path=str(inputs), mode=ContainerMountModeEnum.ROX),
            ContainerMount(path=str(output)),
            ContainerMount(path=str(cache)),
        ]
        envs = [ContainerEnv(name="HF_HOME", value=str(cache))]
        if local_models:
            envs.append(
                ContainerEnv(name="GPUSTACK_TRAINING_MODEL_ROOT", value=local_models)
            )
            mounts.append(
                ContainerMount(path=local_models, mode=ContainerMountModeEnum.ROX)
            )
        args = [str(config), str(output)]
        if job.get("assigned_gpu") is not None:
            # A runner without the assignment contract must fail at argument parsing.
            args.insert(0, "--verify-gpu-assignment")
        container = Container(
            name="trainer",
            image=self._image,
            execution=ContainerExecution(args=args, privileged=False),
            restart_policy=ContainerRestartPolicyEnum.NEVER,
            resources=ContainerResources(**{"nvidia.com/devices": str(device_index)}),
            mounts=mounts,
            envs=envs,
        )
        plan = WorkloadPlan(
            name=name,
            containers=[container],
            labels={"type": "post-training"},
        )
        create_workload(transform_workload_plan(self._config, plan))

    def _finish(self, client, worker_id, job, workload, name, output):
        runtime = None
        state, artifact, error = "failed", None, "Training workload exited"
        exits = workload.exits or []
        failed_exit = next(
            (item for item in exits if item.exit_code not in (None, 0)), None
        )
        if failed_exit:
            error += f" (code {failed_exit.exit_code})"
            error_file = output / "training-error.txt"
            if error_file.is_file() and not error_file.is_symlink():
                try:
                    with error_file.open(encoding="utf-8") as stream:
                        error = stream.read(500).strip() or error
                except (OSError, UnicodeError):
                    logger.warning(
                        "Could not read training input error for job %s", job["id"]
                    )
        elif workload.state == WorkloadStatusStateEnum.INACTIVE:
            try:
                result = json.loads(
                    (output / "result.json").read_text(encoding="utf-8")
                )
                if result.get("attempt") != job["attempt"]:
                    raise ValueError("Training result belongs to another attempt")
                directory = _contained_path(output, result["artifact"])
                # PEFT metadata alone is insufficient to recover weights.
                if (
                    not (directory / "adapter_config.json").is_file()
                    or not (directory / "adapter_model.safetensors").is_file()
                ):
                    raise ValueError("The PEFT adapter is incomplete")
                self._upload_artifact(client, worker_id, job, directory)
                artifact, state, error = result["artifact"], "succeeded", None
                if result.get("calibration_runtime"):
                    try:
                        runtime = TrainingCalibrationRuntime.model_validate(
                            result["calibration_runtime"]
                        )
                    except ValueError:
                        logger.warning(
                            "Ignoring invalid training calibration metadata for job %s",
                            job["id"],
                        )
            except (OSError, ValueError, KeyError, TypeError) as exc:
                error = f"Training artifact could not be verified: {exc}"
        # Upload/read the terminal state before removing diagnostic data.
        self._report(
            client,
            worker_id,
            job,
            state,
            output,
            artifact,
            error,
            logs=_workload_log_tail(name),
            **({"calibration_runtime": runtime.model_dump()} if runtime else {}),
        )
        delete_workload(name)

    @staticmethod
    def _upload_artifact(client, worker_id, job, directory):
        names = ("adapter_model.safetensors", "adapter_config.json")
        with tempfile.TemporaryFile() as stream:
            with ZipFile(stream, "w", compression=ZIP_STORED) as bundle:
                for name in names:
                    item = directory / name
                    if item.is_symlink():
                        raise ValueError(
                            "Training artifact files must be regular files"
                        )
                    bundle.write(item, arcname=name)
            size = stream.tell()
            stream.seek(0)
            response = client.post(
                "/post-training/worker/artifact",
                params={
                    "worker_id": worker_id,
                    "job_id": job["id"],
                    "attempt": job["attempt"],
                },
                headers={
                    "Content-Type": "application/zip",
                    "Content-Length": str(size),
                },
                content=iter(lambda: stream.read(64 * 1024), b""),
            )
            response.raise_for_status()

    @staticmethod
    def _report(
        client,
        worker_id,
        job,
        state,
        output,
        artifact=None,
        error=None,
        logs=None,
        calibration_runtime=None,
    ):
        response = client.post(
            "/post-training/worker/report",
            json={
                "worker_id": worker_id,
                "job_id": job["id"],
                "attempt": job["attempt"],
                "state": state,
                "metrics": _points(output / "metrics.jsonl", job["attempt"]),
                "trajectories": _trajectories(
                    output / "trajectories.jsonl", job["attempt"]
                ),
                "checkpoint": _checkpoint(output),
                "artifact": artifact,
                "error": error,
                "logs": logs,
                **(
                    {"calibration_runtime": calibration_runtime}
                    if calibration_runtime
                    else {}
                ),
            },
        )
        response.raise_for_status()


def _training_gpu_index(worker, job) -> int:
    devices = training_cuda_devices(worker)
    if not devices:
        raise RuntimeError("The training worker requires an NVIDIA CUDA GPU")
    assignment = job.get("assigned_gpu")
    minimum = job.get("min_gpu_memory_gib")
    if assignment is None:
        if minimum is not None:
            raise RuntimeError("The training attempt has no compatible GPU assignment")
        return devices[0].index
    if not DockerDeployer.is_supported():
        raise RuntimeError("A GPU-pinned training attempt requires the Docker runtime")
    matching = [
        device
        for device in devices
        if device.index == assignment["index"] and device.uuid == assignment["uuid"]
    ]
    if len(matching) != 1:
        raise RuntimeError(
            "The assigned GPU is no longer present on the training worker"
        )
    if minimum is not None and (
        (training_gpu_memory_bytes(matching[0]) or 0) < minimum * GIB
    ):
        raise RuntimeError(
            "The assigned GPU no longer meets the minimum memory requirement"
        )
    return matching[0].index
