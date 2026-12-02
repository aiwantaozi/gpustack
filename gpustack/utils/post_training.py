from collections import Counter

from gpustack.schemas.workers import GPUDeviceStatus, Worker

GIB = 1024**3


def training_cuda_devices(worker: Worker) -> list[GPUDeviceStatus]:
    return [
        device
        for device in (getattr(worker.status, "gpu_devices", None) or [])
        if device.type == "cuda" and device.index is not None and device.index >= 0
    ]


def training_gpu_memory_bytes(device: GPUDeviceStatus) -> int | None:
    total = device.memory.total if device.memory else None
    return total if total and total > 0 else None


def pinnable_training_devices(worker: Worker) -> list[GPUDeviceStatus]:
    if not getattr(worker.status, "supports_training_gpu_pinning", False):
        return []
    devices = training_cuda_devices(worker)
    indexes = Counter(device.index for device in devices)
    uuids = Counter(device.uuid for device in devices)
    return [
        device
        for device in devices
        if device.uuid
        and not device.uuid.lower().startswith("mig-")
        and uuids[device.uuid] == 1
        and indexes[device.index] == 1
    ]


def is_training_worker(worker) -> bool:
    return (getattr(worker, "labels", None) or {}).get("post-training") == "enabled"


def is_tokenizer_preview_worker(worker) -> bool:
    labels = getattr(worker, "labels", None) or {}
    return is_training_worker(worker) or (
        labels.get("post-training-tokenizer-preview") == "enabled"
    )


def is_training_workload(workload) -> bool:
    return (workload.labels or {}).get("type") == "post-training"
