"""Run training attempts as short-lived workloads on an opted-in worker."""

import hashlib
import json
import logging
import os
import re
import shutil
import tempfile
import threading
import time
from dataclasses import dataclass, field
from zipfile import ZIP_STORED, ZipFile
from pathlib import Path

import httpx
from gpustack_runtime.deployer import (
    Container,
    ContainerCapabilities,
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
    list_workloads,
)

from gpustack.schemas.post_training import (
    MAX_TRAJECTORY_EVENTS,
    MAX_TRAJECTORY_LINE_BYTES,
    TRAINING_LOG_LIMIT,
    TrainingMetricInput,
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
TERMINAL_REPORT_STATES = {"succeeded", "failed", "cancelled"}
CANCEL_STATES = {"cancelling", "cancel_requested"}
ERROR_CATEGORIES = frozenset(
    {
        "oom",
        "device",
        "model_load",
        "input",
        "network",
        "executor",
        "worker_lost",
        "timeout",
        "unknown",
    }
)
# A container killed by SIGKILL exits with 128 + 9. Nothing on the worker sends
# SIGKILL to a running trainer outside cancellation, which takes another path,
# so this exit is the kernel OOM killer (host RAM or the cgroup limit).
SIGKILL_EXIT_CODE = 137
METRIC_BATCH = 2000
# Bounds the metric backlog drained before a terminal report (100k points).
MAX_TERMINAL_METRIC_BATCHES = 50
TRAINING_SHM_BYTES = 16 * GIB
# On SIGTERM the runner asks every rank to save a checkpoint before exiting,
# escalating to the process group after the stop grace and killing it after
# the kill grace. The container grace covers both so Docker never kills the
# trainer while a checkpoint is being written.
TRAINING_STOP_GRACE_SECONDS = 60
TRAINING_KILL_GRACE_SECONDS = 15
TRAINING_TERMINATION_GRACE_SECONDS = (
    TRAINING_STOP_GRACE_SECONDS + TRAINING_KILL_GRACE_SECONDS + 15
)
REPORT_STATE_FILE = "report-state.json"
ERROR_FILE_LIMIT = 4096
WORKLOAD_NAME = re.compile(r"^gpustack-training-(\d+)-(\d+)-(\d+)$")
ATTEMPT_DIRECTORY = re.compile(r"^(?:attempt|scratch)-(\d+)$")
JOB_FILE = "job.json"
# Only these splits reach the trainer; the held-out evaluation split never does.
DATASET_SPLITS = ("train", "validation")
DATASET_SPLIT_FIELDS = ("sha256", "size_bytes", "row_count")
DATASET_SHA256 = re.compile(r"^[a-f0-9]{64}$")
DATASET_CHUNK_BYTES = 1024 * 1024
DATASET_DOWNLOAD_TRIES = 3
DATASET_RETRY_DELAY_SECONDS = 10
DATASET_TIMEOUT_SECONDS = 60.0


class DatasetInputError(ValueError):
    """The dataset in the claim, or a downloaded split, is not usable."""


class _DownloadCancelled(Exception):
    """The attempt ended while its dataset was downloading."""


@dataclass
class _DatasetDownload:
    """Download progress of one attempt's dataset splits.

    Kept in memory: a Worker restart forgets the failure count, so an attempt
    gets at most three more tries per restart, and files already verified on
    disk are reused rather than downloaded again.
    """

    cancel: threading.Event = field(default_factory=threading.Event)
    thread: threading.Thread | None = None
    failures: int = 0
    retry_at: float = 0.0
    ready: bool = False
    # (error_category, message) once the attempt must fail.
    error: tuple[str, str] | None = None


def _dataset_file(split: str) -> str:
    return f"dataset-{split}.jsonl"


def _dataset_timeout() -> float:
    value = os.getenv("GPUSTACK_POST_TRAINING_DATASET_TIMEOUT_SECONDS")
    try:
        return max(1.0, float(value)) if value else DATASET_TIMEOUT_SECONDS
    except ValueError:
        return DATASET_TIMEOUT_SECONDS


def _valid_split(meta) -> bool:
    if not isinstance(meta, dict):
        return False
    url, digest, size = meta.get("url"), meta.get("sha256"), meta.get("size_bytes")
    return (
        isinstance(url, str)
        and url.startswith(("https://", "http://"))
        and isinstance(digest, str)
        and DATASET_SHA256.match(digest) is not None
        and type(size) is int
        and size >= 0
    )


def _dataset_splits(job, warn: bool = False) -> dict | None:
    """Return the training splits to download, or None for inline rows."""
    dataset = job.get("dataset")
    splits = dataset.get("splits") if isinstance(dataset, dict) else None
    if splits is None:
        return None
    if not isinstance(splits, dict) or "train" not in splits:
        raise DatasetInputError("The dataset version has no train split.")
    selected = {}
    for name, meta in splits.items():
        if name not in DATASET_SPLITS:
            if warn:
                logger.warning(
                    "Ignoring the %s dataset split of training job %s; only "
                    "training splits are downloaded",
                    name,
                    job.get("id"),
                )
            continue
        if not _valid_split(meta):
            raise DatasetInputError(f"The dataset {name} split is malformed.")
        selected[name] = meta
    return selected


def _job_document(job, splits: dict | None) -> dict:
    """The job as the trainer reads it: split files by path, never by URL.

    The presigned URL is a credential and changes with every claim, so it is
    neither written to disk nor part of the runner's input identity.
    """
    if splits is None:
        return job
    return {
        **job,
        "dataset": {
            **job["dataset"],
            "splits": {
                name: {
                    **{key: meta[key] for key in DATASET_SPLIT_FIELDS if key in meta},
                    "path": _dataset_file(name),
                }
                for name, meta in splits.items()
            },
        },
    }


def _file_matches(path: Path, size: int, digest: str) -> bool:
    if path.is_symlink() or not path.is_file() or path.stat().st_size != size:
        return False
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(DATASET_CHUNK_BYTES), b""):
            hasher.update(chunk)
    return hasher.hexdigest() == digest


def _download_split(http, name: str, meta: dict, inputs: Path, cancel) -> None:
    """Stream one split to ``inputs``, bounded by and verified against ``meta``.

    Raises:
        DatasetInputError: The content exceeds or does not match the metadata.
        _DownloadCancelled: The attempt ended meanwhile.
    """
    target = inputs / _dataset_file(name)
    size, digest = meta["size_bytes"], meta["sha256"]
    if _file_matches(target, size, digest):
        logger.info("Reusing the verified %s dataset split (%d bytes)", name, size)
        return
    started = time.monotonic()
    partial = inputs / f".{target.name}.part"
    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_NOFOLLOW", 0)
    hasher, received = hashlib.sha256(), 0
    try:
        with (
            os.fdopen(os.open(partial, flags, 0o600), "wb") as stream,
            http.stream("GET", meta["url"]) as response,
        ):
            response.raise_for_status()
            for chunk in response.iter_bytes(DATASET_CHUNK_BYTES):
                if cancel.is_set():
                    raise _DownloadCancelled()
                received += len(chunk)
                if received > size:
                    raise DatasetInputError(
                        f"The dataset {name} split is larger than its recorded size."
                    )
                hasher.update(chunk)
                stream.write(chunk)
        if received != size or hasher.hexdigest() != digest:
            raise DatasetInputError(
                f"The dataset {name} split does not match its checksum."
            )
        os.replace(partial, target)
    finally:
        partial.unlink(missing_ok=True)
    logger.info(
        "Downloaded the %s dataset split (%d bytes) in %.1fs",
        name,
        size,
        time.monotonic() - started,
    )


def _download_reason(exc: Exception) -> str:
    """Describe a download failure without the URL that httpx messages carry."""
    response = getattr(exc, "response", None)
    if isinstance(exc, httpx.HTTPStatusError) and response is not None:
        return f"HTTP {response.status_code}"
    if isinstance(exc, OSError) and exc.strerror:
        return exc.strerror
    return type(exc).__name__


class TrainingDeviceError(RuntimeError):
    """The attempt's GPU assignment cannot be honored on this worker."""


@dataclass(frozen=True)
class _AttemptPaths:
    name: str
    inputs: Path
    scratch: Path
    output: Path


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


def _file_tail(path: Path, limit: int) -> str | None:
    if path.is_symlink() or not path.is_file():
        return None
    try:
        with path.open("rb") as stream:
            stream.seek(0, os.SEEK_END)
            stream.seek(max(0, stream.tell() - limit))
            data = stream.read(limit)
    except OSError:
        logger.debug("Could not read %s", path, exc_info=True)
        return None
    return data.decode("utf-8", errors="replace")[-limit:] or None


def _training_logs(output: Path, name: str) -> str | None:
    """The runner's own log is complete; the container log is the fallback."""
    return _file_tail(output / "training.log", TRAINING_LOG_LIMIT) or (
        _workload_log_tail(name)
    )


def _training_error(output: Path) -> tuple[str | None, str | None]:
    """Read the runner's classified failure as (category, message)."""
    text = _file_tail(output / "training-error.json", ERROR_FILE_LIMIT + 1)
    if text is None or len(text) > ERROR_FILE_LIMIT:
        return None, None
    try:
        body = json.loads(text)
    except ValueError:
        return None, None
    if not isinstance(body, dict):
        return None, None
    category = body.get("category")
    message = body.get("message")
    if category not in ERROR_CATEGORIES:
        category = "unknown"
    if not isinstance(message, str) or not message.strip():
        message = None
    return category, message[:500].strip() if message else None


def _legacy_training_error(output: Path) -> str | None:
    error_file = output / "training-error.txt"
    if error_file.is_symlink() or not error_file.is_file():
        return None
    try:
        with error_file.open(encoding="utf-8") as stream:
            return stream.read(500).strip() or None
    except (OSError, UnicodeError):
        return None


def _killed_by_oom(exit_info) -> bool:
    return (
        getattr(exit_info, "reason", None) == "OOMKilled"
        or exit_info.exit_code == SIGKILL_EXIT_CODE
    )


def _metric_batch(path: Path, attempt: int, after: int, limit: int) -> list[dict]:
    """Return up to ``limit`` valid metrics of ``attempt`` with seq above ``after``.

    A point without an explicit ``seq`` uses its line number, which stays
    stable because the runner only appends.
    """
    if path.is_symlink() or not path.is_file():
        return []
    observations = []
    with path.open("rb") as stream:
        for line_number, line in enumerate(stream, 1):
            # Leave the writer's final partial line for the next poll.
            if not line.endswith(b"\n"):
                break
            try:
                point = json.loads(line)
                if point.get("attempt", attempt) != attempt:
                    continue
                metric = TrainingMetricInput.model_validate(
                    {
                        "seq": point.get("seq", line_number),
                        "step": point["step"],
                        "name": point["name"],
                        "value": point["value"],
                    }
                )
            except (ValueError, TypeError, KeyError, AttributeError):
                logger.warning("Ignoring an invalid training metric")
                continue
            if metric.seq <= after:
                continue
            observations.append(metric.model_dump())
            if len(observations) >= limit:
                break
    return observations


def _points(path: Path, attempt: int) -> list[dict]:
    return _metric_batch(path, attempt, 0, 10000)


def _bounded_lines(stream, limit: int):
    """Yield complete lines up to ``limit`` bytes, and None for longer ones.

    Stops at a final line that the writer has not finished yet.
    """
    while True:
        line = stream.readline(limit)
        if line.endswith(b"\n"):
            yield line
            continue
        if len(line) < limit:
            return
        while True:
            rest = stream.readline(limit)
            if rest.endswith(b"\n"):
                break
            if len(rest) < limit:
                return
        yield None


def _trajectories(path: Path, attempt: int) -> list[dict]:
    """Return the attempt's events as the contiguous sequence the server accepts."""
    if path.is_symlink() or not path.is_file():
        return []
    events = []
    with path.open("rb") as stream:
        for line in _bounded_lines(stream, MAX_TRAJECTORY_LINE_BYTES):
            if len(events) >= MAX_TRAJECTORY_EVENTS:
                break
            try:
                if line is None:
                    raise ValueError("Trajectory event exceeds the line limit")
                event = TrainingTrajectoryEvent.model_validate_json(line)
            except ValueError:
                logger.warning("Ignoring an invalid training trajectory event")
                continue
            if event.attempt != attempt or event.sequence <= len(events):
                continue
            if event.sequence != len(events) + 1:
                logger.warning("Training trajectory events skip a sequence number")
                break
            events.append(event.model_dump())
    return events


def _contained_path(root: Path, value: str) -> Path:
    path = (root / value).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError("Training artifact escaped the output directory")
    return path


def _checkpoint_committed(path: Path, step: int) -> bool:
    """Whether the runner committed this checkpoint after every rank saved it.

    The runner writes ``.complete`` only after verifying the files that the
    attempt's backend needs (per-rank RNG state for DDP, ``global_step*``
    shards for ZeRO), so the marker, not a fixed file list, decides.
    """
    marker = path / ".complete"
    if marker.is_symlink() or not marker.is_file():
        return False
    try:
        committed = json.loads(marker.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return (
        isinstance(committed, dict)
        and committed.get("step") == step
        and (path / "trainer_state.json").is_file()
    )


def _checkpoint(output: Path) -> str | None:
    checkpoints = output / "checkpoints"
    if not checkpoints.is_dir():
        return None
    candidates = {}
    for path in checkpoints.glob("checkpoint-*"):
        number = path.name.removeprefix("checkpoint-")
        if (
            number.isdigit()
            and _checkpoint_committed(path, int(number))
            and path.resolve().is_relative_to(output.resolve())
        ):
            candidates[int(number)] = path
    if candidates:
        return str(candidates[max(candidates)].relative_to(output))
    return None


def _load_progress(path: Path, attempt: int) -> dict:
    """Read what the server has acknowledged for this attempt."""
    progress = {"attempt": attempt, "metrics_seq": 0, "trajectories": 0}
    if path.is_symlink() or not path.is_file():
        return progress
    try:
        stored = json.loads(path.read_text(encoding="utf-8"))
        if stored.get("attempt") == attempt:
            for key in ("metrics_seq", "trajectories"):
                value = stored.get(key)
                if isinstance(value, int) and value >= 0:
                    progress[key] = value
    except (OSError, ValueError, AttributeError):
        logger.warning("Ignoring unreadable training report progress at %s", path)
    return progress


def _save_progress(path: Path, progress: dict) -> None:
    if not path.parent.is_dir():
        return
    try:
        with tempfile.NamedTemporaryFile(
            "w", dir=path.parent, delete=False, encoding="utf-8"
        ) as stream:
            json.dump(progress, stream)
        os.replace(stream.name, path)
    except OSError:
        logger.warning("Could not persist training report progress at %s", path)


def _is_conflict(exc: Exception) -> bool:
    return isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code == 409


class PostTrainingManager:
    def __init__(self, worker_id_getter, clientset_getter, config):
        self._worker_id = worker_id_getter
        self._clientset = clientset_getter
        self._config = config
        self._image = os.getenv("GPUSTACK_POST_TRAINING_IMAGE")
        # Set when the configured training image is the vLLM variant, so the
        # server may hand this Worker GRPO jobs with vLLM rollout.
        self._vllm_rollout = os.getenv(
            "GPUSTACK_POST_TRAINING_IMAGE_VLLM", ""
        ).lower() in ("1", "true", "yes")
        self._directory = Path(config.data_dir) / "post-training"
        # Dataset downloads by workload name; only the sync thread mutates it.
        self._downloads: dict[str, _DatasetDownload] = {}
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
            attempts, authoritative = self._claim(client, worker)
        except Exception:
            logger.exception("Could not claim training attempts")
            return
        if authoritative:
            try:
                self._remove_inactive(worker.id, attempts)
            except Exception:
                # A reclaimed attempt may still hold GPUs the server has already
                # handed to a new attempt, so nothing launches until it is gone.
                # Claims keep renewing the active leases in the meantime.
                logger.exception("Could not remove inactive training attempts")
                return
        for job in attempts:
            self._reconcile_attempt(client, worker, job)

    def _claim(self, client, worker) -> tuple[list[dict], bool]:
        """Return the worker's active attempts and whether the list is complete."""
        supports_pinning = DockerDeployer.is_supported()
        response = client.post(
            "/post-training/worker/claims",
            json={
                "worker_id": worker.id,
                "supports_gpu_pinning": supports_pinning,
                "vllm_rollout": self._vllm_rollout,
                "max_new": 1,
            },
        )
        if response.status_code not in (404, 405):
            response.raise_for_status()
            return list(response.json().get("attempts") or []), True
        # A server without the multi-attempt API leases one attempt per worker.
        response = client.post(
            "/post-training/worker/claim",
            json={"worker_id": worker.id, "supports_gpu_pinning": supports_pinning},
        )
        response.raise_for_status()
        job = response.json()
        return ([job] if job is not None else []), False

    def _paths(self, worker_id: int, job_id: int, attempt: int) -> _AttemptPaths:
        root = self._directory / str(job_id)
        return _AttemptPaths(
            name=f"gpustack-training-{worker_id}-{job_id}-{attempt}",
            inputs=root / f"attempt-{attempt}",
            scratch=root / f"scratch-{attempt}",
            output=root / "output",
        )

    def _attempt_paths(self, worker_id: int, job) -> _AttemptPaths:
        return self._paths(worker_id, int(job["id"]), int(job["attempt"]))

    def _reconcile_attempt(self, client, worker, job):
        try:
            self._reconcile(client, worker, job)
        except Exception as exc:
            if _is_conflict(exc):
                logger.info(
                    "Training attempt %s of job %s is no longer active",
                    job.get("attempt"),
                    job.get("id"),
                )
                self._release(self._attempt_paths(worker.id, job))
                return
            logger.exception(
                "Could not reconcile attempt %s of training job %s",
                job.get("attempt"),
                job.get("id"),
            )

    def _release(self, paths: _AttemptPaths) -> None:
        """Remove an attempt's container and inputs; output stays for resuming."""
        try:
            if get_workload(paths.name) is not None:
                delete_workload(paths.name)
        except Exception:
            logger.exception("Could not delete training workload %s", paths.name)
        self._remove_attempt_files(paths)

    def _remove_attempt_files(self, paths: _AttemptPaths) -> None:
        self._forget_download(paths.name)
        for directory in (paths.inputs, paths.scratch):
            if directory.is_dir() and not directory.is_symlink():
                shutil.rmtree(directory, ignore_errors=True)

    def _forget_download(self, name: str) -> None:
        download = self._downloads.pop(name, None)
        if download is not None:
            download.cancel.set()

    def _remove_inactive(self, worker_id: int, attempts: list[dict]) -> None:
        active = {(int(job["id"]), int(job["attempt"])) for job in attempts}
        for name in list(self._downloads):
            match = WORKLOAD_NAME.match(name)
            if match and (int(match.group(2)), int(match.group(3))) not in active:
                self._forget_download(name)
        for workload in list_workloads(labels={"type": "post-training"}) or []:
            if (workload.labels or {}).get("type") != "post-training":
                continue
            match = WORKLOAD_NAME.match(workload.name or "")
            if match is None or int(match.group(1)) != worker_id:
                continue
            job_id, attempt = int(match.group(2)), int(match.group(3))
            if (job_id, attempt) in active:
                continue
            logger.info("Removing inactive training workload %s", workload.name)
            self._release(self._paths(worker_id, job_id, attempt))
        if not self._directory.is_dir():
            return
        for root in self._directory.iterdir():
            if not root.name.isdigit() or root.is_symlink() or not root.is_dir():
                continue
            for directory in root.iterdir():
                match = ATTEMPT_DIRECTORY.match(directory.name)
                if match is None or directory.is_symlink():
                    continue
                key = (int(root.name), int(match.group(1)))
                if key not in active and directory.is_dir():
                    shutil.rmtree(directory, ignore_errors=True)

    def _reconcile(self, client, worker, job):
        paths = self._attempt_paths(worker.id, job)
        workload = get_workload(paths.name)
        if job["state"] in CANCEL_STATES:
            logs = None
            if workload is not None:
                logs = _training_logs(paths.output, paths.name)
                delete_workload(paths.name)
                if get_workload(paths.name) is not None:
                    return
            self._report(client, worker.id, job, "cancelled", paths.output, logs=logs)
            return
        if workload is None:
            # Inputs may hold dataset downloads; job.json marks a launch.
            if (paths.inputs / JOB_FILE).exists():
                self._report(
                    client,
                    worker.id,
                    job,
                    "failed",
                    paths.output,
                    error="Training workload disappeared. Resume from a checkpoint.",
                    error_category="unknown",
                )
                return
            splits = self._prepared_datasets(client, worker, job, paths)
            if splits is False:
                return
            try:
                self._launch(worker, job, paths, splits)
            except Exception as exc:
                logger.exception("Training workload launch failed")
                # A timed-out creation request might still have started a container.
                if get_workload(paths.name) is None:
                    self._report(
                        client,
                        worker.id,
                        job,
                        "failed",
                        paths.output,
                        error=str(exc)[:500],
                        error_category=(
                            "device"
                            if isinstance(exc, TrainingDeviceError)
                            else "executor"
                        ),
                    )
            finally:
                self._downloads.pop(paths.name, None)
            return
        if workload.state not in TERMINAL_WORKLOAD_STATES:
            self._report(
                client,
                worker.id,
                job,
                "running",
                paths.output,
                logs=_training_logs(paths.output, paths.name),
            )
            return
        self._finish(client, worker.id, job, workload, paths.name, paths.output)

    def _prepared_datasets(self, client, worker, job, paths: _AttemptPaths):
        """Download the attempt's split files without blocking the sync loop.

        Returns:
            The verified splits, None for an inline dataset, or False while the
            download is pending, will be retried, or has failed the attempt.
        """
        try:
            splits = _dataset_splits(job, warn=paths.name not in self._downloads)
        except DatasetInputError as exc:
            self._report(
                client,
                worker.id,
                job,
                "failed",
                paths.output,
                error=str(exc),
                error_category="input",
            )
            return False
        if splits is None:
            return None
        download = self._downloads.setdefault(paths.name, _DatasetDownload())
        if download.thread is not None and download.thread.is_alive():
            return False
        if download.ready:
            return splits
        if download.error is not None:
            category, message = download.error
            self._report(
                client,
                worker.id,
                job,
                "failed",
                paths.output,
                error=message,
                error_category=category,
            )
            return False
        if time.monotonic() < download.retry_at:
            return False
        paths.inputs.mkdir(parents=True, exist_ok=True, mode=0o700)
        # Each try uses this claim's URLs; a later claim renews expired ones.
        download.thread = threading.Thread(
            target=self._download_datasets,
            args=(download, job, splits, paths.inputs),
            name=f"{paths.name}-dataset",
            daemon=True,
        )
        download.thread.start()
        return False

    @staticmethod
    def _download_datasets(download: _DatasetDownload, job, splits, inputs) -> None:
        attempt = f"attempt {job.get('attempt')} of training job {job.get('id')}"
        try:
            with httpx.Client(timeout=_dataset_timeout()) as http:
                for name, meta in splits.items():
                    if download.cancel.is_set():
                        return
                    _download_split(http, name, meta, inputs, download.cancel)
            download.ready = not download.cancel.is_set()
        except _DownloadCancelled:
            return
        except DatasetInputError as exc:
            logger.warning("The dataset of %s is invalid: %s", attempt, exc)
            download.error = ("input", str(exc))
        except Exception as exc:
            # Never log the exception itself: httpx messages include the URL.
            download.failures += 1
            reason = _download_reason(exc)
            logger.warning(
                "Could not download the dataset of %s (%s), try %d of %d",
                attempt,
                reason,
                download.failures,
                DATASET_DOWNLOAD_TRIES,
            )
            if download.failures >= DATASET_DOWNLOAD_TRIES:
                category = "executor" if isinstance(exc, OSError) else "network"
                download.error = (
                    category,
                    f"The training dataset could not be downloaded after "
                    f"{download.failures} tries ({reason}).",
                )
            else:
                download.retry_at = time.monotonic() + DATASET_RETRY_DELAY_SECONDS

    def _launch(self, worker, job, paths: _AttemptPaths, splits=None):
        inputs, scratch, output = paths.inputs, paths.scratch, paths.output
        devices = _training_gpus(worker, job)
        pinned = bool(_gpu_assignments(job))
        image_digest = training_image_digest(self._image)
        # Calibration describes one physical GPU; a multi-GPU run measures a
        # different (distributed) workload, so it carries no device signature.
        if pinned and len(devices) == 1 and image_digest:
            signature = calibration_device_signature(devices[0], image_digest)
            if signature:
                job = {**job, "calibration_device_signature": signature}
        inputs.mkdir(parents=True, exist_ok=True, mode=0o700)
        scratch.mkdir(exist_ok=True, mode=0o700)
        output.mkdir(parents=True, exist_ok=True, mode=0o700)
        for stale in (
            "result.json",
            "training-error.txt",
            "training-error.json",
            "training.log",
        ):
            (output / stale).unlink(missing_ok=True)
        config = inputs / JOB_FILE
        config.write_text(json.dumps(_job_document(job, splits)), encoding="utf-8")
        config.chmod(0o600)
        cache = self._directory / "model-cache"
        cache.mkdir(exist_ok=True, mode=0o700)
        (cache / "modelscope").mkdir(exist_ok=True, mode=0o700)
        local_models = os.getenv("GPUSTACK_POST_TRAINING_MODEL_DIR")
        mounts = [
            ContainerMount(path=str(inputs), mode=ContainerMountModeEnum.ROX),
            ContainerMount(path=str(output)),
            ContainerMount(path=str(cache)),
            ContainerMount(path=str(scratch)),
        ]
        envs = [
            ContainerEnv(name="HF_HOME", value=str(cache)),
            ContainerEnv(name="MODELSCOPE_CACHE", value=str(cache / "modelscope")),
            ContainerEnv(name="HF_HUB_DISABLE_TELEMETRY", value="1"),
            ContainerEnv(name="NPROC_PER_NODE", value=str(len(devices))),
            # The trainer runs as the worker's user, which may have no home in
            # the image; per-attempt scratch takes compiler and temp caches.
            ContainerEnv(name="HOME", value=str(scratch)),
            ContainerEnv(name="TMPDIR", value=str(scratch)),
            # The uid has no passwd entry in the image; getpass.getuser(), used
            # by torch's compiler caches, reads these before the passwd file.
            ContainerEnv(name="USER", value="gpustack-training"),
            ContainerEnv(name="LOGNAME", value="gpustack-training"),
            ContainerEnv(
                name="GPUSTACK_TRAINING_STOP_GRACE_SECONDS",
                value=str(TRAINING_STOP_GRACE_SECONDS),
            ),
            ContainerEnv(
                name="GPUSTACK_TRAINING_KILL_GRACE_SECONDS",
                value=str(TRAINING_KILL_GRACE_SECONDS),
            ),
        ]
        if local_models:
            envs.append(
                ContainerEnv(name="GPUSTACK_TRAINING_MODEL_ROOT", value=local_models)
            )
            mounts.append(
                ContainerMount(path=local_models, mode=ContainerMountModeEnum.ROX)
            )
        args = [str(config), str(output)]
        if pinned:
            # A runner without the assignment contract must fail at argument parsing.
            args.insert(0, "--verify-gpu-assignment")
        container = Container(
            name="trainer",
            image=self._image,
            execution=ContainerExecution(
                args=args,
                privileged=False,
                run_as_user=os.getuid(),
                run_as_group=os.getgid(),
                # Read-only DAC bypass lets the trainer read model directories
                # provisioned for another user; every writable mount is the
                # attempt's own, and no write or ownership override is kept.
                capabilities=ContainerCapabilities(
                    drop=["ALL"], add=["DAC_READ_SEARCH"]
                ),
            ),
            restart_policy=ContainerRestartPolicyEnum.NEVER,
            resources=ContainerResources(
                **{
                    "nvidia.com/devices": ",".join(
                        str(device.index) for device in devices
                    )
                }
            ),
            mounts=mounts,
            envs=envs,
        )
        plan = WorkloadPlan(
            name=paths.name,
            containers=[container],
            labels={"type": "post-training"},
            # NCCL exchanges tensors between local ranks through /dev/shm.
            shm_size=TRAINING_SHM_BYTES,
            termination_grace_period_seconds=TRAINING_TERMINATION_GRACE_SECONDS,
        )
        create_workload(transform_workload_plan(self._config, plan))

    def _finish(self, client, worker_id, job, workload, name, output):
        runtime = None
        state, artifact, error = "failed", None, "Training workload exited"
        category, message = _training_error(output)
        exits = workload.exits or []
        failed_exit = next(
            (item for item in exits if item.exit_code not in (None, 0)), None
        )
        if failed_exit:
            error += f" (code {failed_exit.exit_code})"
            error = message or _legacy_training_error(output) or error
            if category is None:
                category = "oom" if _killed_by_oom(failed_exit) else "executor"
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
                category = None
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
                error = message or f"Training artifact could not be verified: {exc}"
                category = category or "executor"
        else:
            error = message or error
            category = category or "executor"
        # Upload/read the terminal state before removing diagnostic data.
        self._report(
            client,
            worker_id,
            job,
            state,
            output,
            artifact,
            error,
            logs=_training_logs(output, name),
            error_category=category,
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

    def _report(
        self,
        client,
        worker_id,
        job,
        state,
        output,
        artifact=None,
        error=None,
        logs=None,
        calibration_runtime=None,
        error_category=None,
    ):
        """Report the attempt, sending only metrics the server has not stored.

        A terminal report first drains the metric backlog in ``running``
        reports, because the server ignores the metrics of a sealed attempt.
        """
        attempt = int(job["attempt"])
        paths = self._attempt_paths(worker_id, job)
        state_file = paths.inputs / REPORT_STATE_FILE
        progress = _load_progress(state_file, attempt)
        terminal = state in TERMINAL_REPORT_STATES
        base = {"worker_id": worker_id, "job_id": job["id"], "attempt": attempt}
        for batch in range(MAX_TERMINAL_METRIC_BATCHES + 1):
            metrics = _metric_batch(
                output / "metrics.jsonl", attempt, progress["metrics_seq"], METRIC_BATCH
            )
            if (
                terminal
                and len(metrics) == METRIC_BATCH
                and batch < MAX_TERMINAL_METRIC_BATCHES
            ):
                self._post_report(client, {**base, "state": "running"}, metrics)
                progress["metrics_seq"] = max(m["seq"] for m in metrics)
                _save_progress(state_file, progress)
                continue
            break
        trajectories = _trajectories(output / "trajectories.jsonl", attempt)
        image_digest = training_image_digest(self._image)
        payload = {
            **base,
            "state": state,
            # The server keeps a prefix of trajectory events, so an unchanged
            # list is omitted rather than resent.
            "trajectories": (
                trajectories if len(trajectories) > progress["trajectories"] else []
            ),
            "checkpoint": _checkpoint(output),
            "artifact": artifact,
            "error": error,
            "logs": logs,
            **({"error_category": error_category} if error_category else {}),
            **({"image_digest": image_digest} if image_digest else {}),
            **(
                {"calibration_runtime": calibration_runtime}
                if calibration_runtime
                else {}
            ),
        }
        self._post_report(client, payload, metrics)
        if metrics:
            progress["metrics_seq"] = max(m["seq"] for m in metrics)
        progress["trajectories"] = max(progress["trajectories"], len(trajectories))
        if terminal:
            # The server has sealed the attempt; its inputs are no longer needed.
            self._remove_attempt_files(paths)
        else:
            _save_progress(state_file, progress)

    @staticmethod
    def _post_report(client, payload, metrics):
        response = client.post(
            "/post-training/worker/report", json={**payload, "metrics": metrics}
        )
        response.raise_for_status()


def _gpu_assignments(job) -> list[dict]:
    assignments = job.get("assigned_gpus")
    if assignments:
        return list(assignments)
    return [job["assigned_gpu"]] if job.get("assigned_gpu") else []


def _training_gpus(worker, job) -> list:
    """Resolve the attempt's GPUs and verify they still match the assignment."""
    devices = training_cuda_devices(worker)
    if not devices:
        raise TrainingDeviceError("The training worker requires an NVIDIA CUDA GPU")
    assignments = _gpu_assignments(job)
    minimum = job.get("min_gpu_memory_gib")
    if not assignments:
        if minimum is not None:
            raise TrainingDeviceError(
                "The training attempt has no compatible GPU assignment"
            )
        return [devices[0]]
    if not DockerDeployer.is_supported():
        raise TrainingDeviceError(
            "A GPU-pinned training attempt requires the Docker runtime"
        )
    expected = job.get("gpu_count")
    if expected is not None and expected != len(assignments):
        raise TrainingDeviceError(
            "The training attempt's GPU assignment does not match its GPU count"
        )
    if len({item["index"] for item in assignments}) != len(assignments) or len(
        {item["uuid"] for item in assignments}
    ) != len(assignments):
        raise TrainingDeviceError("The GPU assignment repeats a device")
    selected = []
    for assignment in assignments:
        matching = [
            device
            for device in devices
            if device.index == assignment["index"] and device.uuid == assignment["uuid"]
        ]
        if len(matching) != 1:
            raise TrainingDeviceError(
                f"The assigned GPU {assignment['index']} is no longer present "
                "on the training worker"
            )
        if minimum is not None and (
            (training_gpu_memory_bytes(matching[0]) or 0) < minimum * GIB
        ):
            raise TrainingDeviceError(
                f"The assigned GPU {assignment['index']} no longer meets the "
                "minimum memory requirement"
            )
        selected.append(matching[0])
    return selected
