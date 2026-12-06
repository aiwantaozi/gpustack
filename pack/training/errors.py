"""Classify training failures into the categories the Worker reports.

Messages written here reach the job record, so they are fixed, actionable
sentences. Raw executor output can quote dataset rows; it stays in
``training.log`` and only selects the category.
"""

import json
import os
import re
import tempfile
from pathlib import Path
from typing import Iterable, Optional

CATEGORIES = (
    "oom",
    "device",
    "model_load",
    "input",
    "network",
    "executor",
    "worker_lost",
    "timeout",
    "unknown",
)
MESSAGE_LIMIT = 500


class RunnerError(Exception):
    """A failure whose message is safe to show on the training job."""

    category = "executor"

    def __init__(self, message: str, category: Optional[str] = None):
        # Both arguments go to ``args`` so copies and pickles keep the category.
        super().__init__(message, category)
        if category is not None:
            self.category = category

    def __str__(self) -> str:
        return str(self.args[0])


class TrainingInputError(RunnerError, ValueError):
    """The job, its data or its options cannot be trained as submitted."""

    category = "input"


class DeviceError(RunnerError):
    """The container's GPUs do not match the assignment or are unusable."""

    category = "device"


class ModelLoadError(RunnerError):
    """A model or tokenizer could not be loaded from safetensors."""

    category = "model_load"


class NetworkError(RunnerError):
    """A model download failed for connectivity reasons."""

    category = "network"


# Ordered: the first matching category wins. OOM is checked first because an
# out-of-memory failure on one rank surfaces as NCCL errors on the others.
_PATTERNS = (
    (
        "oom",
        re.compile(
            r"CUDA out of memory|torch\.OutOfMemoryError|OutOfMemoryError|"
            r"CUBLAS_STATUS_ALLOC_FAILED|cudaErrorMemoryAllocation|"
            r"out of memory",
            re.IGNORECASE,
        ),
    ),
    (
        "device",
        re.compile(
            r"NCCL error|ncclSystemError|ncclUnhandledCudaError|ncclInternalError|"
            r"ncclRemoteError|NCCL communicator|"
            r"ProcessGroupNCCL.*(?:[Ee]rror|timed out|Watchdog caught)|"
            r"CUDA error: (?!out of memory)|cudaErrorDevicesUnavailable|"
            r"uncorrectable ECC|Xid|CUDA driver|no CUDA-capable device|"
            r"CUDA initialization|DistNetworkError|RendezvousError"
        ),
    ),
    (
        "network",
        re.compile(
            r"Max retries exceeded|Temporary failure in name resolution|"
            r"Name or service not known|Connection (refused|reset|aborted)|"
            r"ConnectionError|ReadTimeout|ConnectTimeout|"
            r"LocalEntryNotFoundError|HTTPSConnectionPool"
        ),
    ),
    (
        "model_load",
        re.compile(
            r"Error\(s\) in loading state_dict|SafetensorError|"
            r"does not appear to have a file named|Unrecognized model|"
            r"model_type .* is not supported|Remote model code is disabled|"
            r"requires you to execute the configuration file|"
            r"contains custom code which must be executed|"
            r"Can't load tokenizer|Can't load the configuration"
        ),
    ),
)
_MESSAGES = {
    "oom": (
        "Training ran out of GPU memory. Reduce the batch size, max_length or "
        "completion length, keep gradient checkpointing on, or use ZeRO-3 with "
        "more GPUs."
    ),
    "device": (
        "A GPU or NCCL communication error stopped training. Check the Worker's "
        "GPUs, driver and interconnect, then retry from the last checkpoint."
    ),
    "network": (
        "A download failed because the model hub could not be reached. Check "
        "Worker connectivity and retry."
    ),
    "model_load": (
        "The executor could not load the model. Use a supported Transformers "
        "causal model with safetensors weights and no custom code."
    ),
    "executor": ("The ms-swift executor failed. See the training log for details."),
}


# Warnings from torch, NCCL and Python name devices and memory without any
# failure, e.g. "[rank0]:[W1206 ...] ProcessGroupNCCL.cpp ... Guessing device ID".
_WARNING_LINE = re.compile(
    r"^\s*(?:\[rank\d+\]:)?\[W\d{4}|\bWARNING\b|\[WARNING\]|\w+Warning:"
)


def classify_text(lines: Iterable[str]) -> str:
    """Pick a category from executor output, defaulting to ``executor``."""
    text = "\n".join(line for line in lines if not _WARNING_LINE.search(line))
    for category, pattern in _PATTERNS:
        if pattern.search(text):
            return category
    return "executor"


def classify_exception(error: BaseException) -> str:
    """Pick a category for an exception raised inside the runner itself."""
    if isinstance(error, RunnerError):
        return error.category
    names = {cls.__name__ for cls in type(error).__mro__}
    if "OutOfMemoryError" in names:
        return "oom"
    return classify_text([f"{type(error).__name__}: {error}"])


def category_message(category: str) -> str:
    return _MESSAGES.get(category, _MESSAGES["executor"])


def safe_message(message: str) -> str:
    return " ".join(str(message).split())[:MESSAGE_LIMIT] or category_message(
        "executor"
    )


def _atomic_write(path: Path, text: str) -> None:
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, delete=False
    ) as stream:
        temporary = Path(stream.name)
        stream.write(text)
        stream.flush()
        os.fsync(stream.fileno())
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def write_error(output: Path, category: str, message: str) -> None:
    """Write ``training-error.json`` and the legacy ``training-error.txt``."""
    if category not in CATEGORIES:
        category = "unknown"
    message = safe_message(message)
    _atomic_write(
        output / "training-error.json",
        json.dumps({"category": category, "message": message}, ensure_ascii=False)
        + "\n",
    )
    _atomic_write(output / "training-error.txt", message)


def clear_errors(output: Path) -> None:
    for name in ("training-error.json", "training-error.txt"):
        (output / name).unlink(missing_ok=True)
