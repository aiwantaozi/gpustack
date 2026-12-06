"""Failure categories and the error files the Worker reports."""

import json

import pytest

from errors import (
    MESSAGE_LIMIT,
    DeviceError,
    ModelLoadError,
    NetworkError,
    RunnerError,
    TrainingInputError,
    category_message,
    classify_exception,
    classify_text,
    clear_errors,
    safe_message,
    write_error,
)


@pytest.mark.parametrize(
    "lines, category",
    [
        (["torch.OutOfMemoryError: CUDA out of memory. Tried to allocate"], "oom"),
        (["RuntimeError: CUBLAS_STATUS_ALLOC_FAILED when calling"], "oom"),
        # OOM on one rank surfaces as NCCL errors on the others; OOM wins.
        (["NCCL error in: ProcessGroupNCCL.cpp", "CUDA out of memory"], "oom"),
        (["torch.distributed.DistBackendError: NCCL error in: ..."], "device"),
        (["RuntimeError: CUDA error: an illegal memory access"], "device"),
        (
            ["RuntimeError: No CUDA GPUs are available", "no CUDA-capable device"],
            "device",
        ),
        (["torch.distributed.elastic.rendezvous.api.RendezvousError"], "device"),
        (
            ["HTTPSConnectionPool(host='huggingface.co'): Max retries exceeded"],
            "network",
        ),
        (["OSError: Temporary failure in name resolution"], "network"),
        (["safetensors_rust.SafetensorError: invalid header"], "model_load"),
        (
            ["ValueError: Remote model code is disabled in GPUStack training."],
            "model_load",
        ),
        (["ValueError: Unrecognized model in /models/x"], "model_load"),
        (["KeyError: 'messages'", "Traceback (most recent call last):"], "executor"),
        # Every distributed run logs NCCL device-guessing warnings; a missing
        # module after them is an image problem, not a GPU problem.
        (
            [
                "[rank0]:[W1206 00:23:13.140591400 ProcessGroupNCCL.cpp:5188] "
                "Guessing device ID based on global rank.",
                "[rank0]: ModuleNotFoundError: No module named 'msgspec'",
            ],
            "executor",
        ),
        (
            [
                "UserWarning: CUDA initialization: The NVIDIA driver is too old",
                "ValueError: bad option",
            ],
            "executor",
        ),
        (
            [
                "[rank1]:[E1206 01:00:00] ProcessGroupNCCL.cpp:616 Watchdog caught "
                "collective operation timeout"
            ],
            "device",
        ),
        ([], "executor"),
    ],
)
def test_classify_text(lines, category):
    assert classify_text(lines) == category


class OutOfMemoryError(RuntimeError):
    """Stands in for torch.OutOfMemoryError, matched by class name."""


class CudaOOM(OutOfMemoryError):
    pass


@pytest.mark.parametrize(
    "error, category",
    [
        (TrainingInputError("bad"), "input"),
        (DeviceError("gone"), "device"),
        (ModelLoadError("weights"), "model_load"),
        (NetworkError("offline"), "network"),
        (RunnerError("failed"), "executor"),
        (RunnerError("failed", "oom"), "oom"),
        (CudaOOM("allocation"), "oom"),
        (ConnectionError("Max retries exceeded with url"), "network"),
        (ValueError("plain bug"), "executor"),
    ],
)
def test_classify_exception(error, category):
    assert classify_exception(error) == category


def test_input_error_is_also_a_value_error():
    assert isinstance(TrainingInputError("x"), ValueError)


def test_safe_message_collapses_whitespace_and_truncates():
    assert safe_message("a\n  b\tc") == "a b c"
    assert len(safe_message("x" * 2000)) == MESSAGE_LIMIT
    assert safe_message("   ") == category_message("executor")


def test_unknown_category_message_falls_back_to_executor():
    assert category_message("worker_lost") == category_message("executor")


def test_write_error_writes_json_and_legacy_text(tmp_path):
    write_error(tmp_path, "oom", "Out of memory.\nReduce batch size.")
    data = json.loads((tmp_path / "training-error.json").read_text())
    assert data == {"category": "oom", "message": "Out of memory. Reduce batch size."}
    assert (tmp_path / "training-error.txt").read_text() == data["message"]
    # Atomic writes leave no temporary files behind.
    assert sorted(path.name for path in tmp_path.iterdir()) == [
        "training-error.json",
        "training-error.txt",
    ]


def test_write_error_maps_unknown_categories(tmp_path):
    write_error(tmp_path, "not-a-category", "boom")
    data = json.loads((tmp_path / "training-error.json").read_text())
    assert data["category"] == "unknown"


def test_clear_errors_removes_both_files(tmp_path):
    write_error(tmp_path, "input", "bad")
    clear_errors(tmp_path)
    clear_errors(tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_runner_error_keeps_message_and_category_when_copied():
    import pickle

    error = pickle.loads(pickle.dumps(RunnerError("Out of memory.", "oom")))
    assert (str(error), error.category) == ("Out of memory.", "oom")
