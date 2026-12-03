"""Collect authorized Worker inventory or delegate a public Hub read to the estimator."""

import asyncio

import aiohttp

from gpustack.client.worker_filesystem_client import WorkerFilesystemClient
from gpustack.schemas.post_training_weight_metadata import TrainingWeightMetadata
from gpustack.schemas.workers import Worker, WorkerStateEnum
from gpustack.utils.post_training import is_training_worker


async def _local_weights(model_id, workers):
    async def read(client, worker):
        try:
            result = await client.read_training_weight_metadata(worker, model_id)
            if (
                result
                and result.source == "local_safetensors"
                and result.revision is None
            ):
                return result
        except (aiohttp.ClientError, OSError, ValueError, RecursionError):
            pass
        return None

    ready = [
        worker
        for worker in workers
        if worker.state == WorkerStateEnum.READY
        and not worker.unreachable
        and is_training_worker(worker)
    ]
    if not ready:
        return None
    async with WorkerFilesystemClient() as client:
        samples = await asyncio.gather(*(read(client, worker) for worker in ready[:4]))
    found = [sample for sample in samples if sample is not None]
    return found[0] if found and all(sample == found[0] for sample in found) else None


async def load_training_weight_metadata(
    model_id: str, model_source: str | None, workers: list[Worker]
) -> TrainingWeightMetadata | None:
    if model_source == "local_path" or (
        model_source is None and model_id.startswith("/")
    ):
        return await _local_weights(model_id, workers)
    try:
        from gpustack_training_estimator.hub import load_hub_weights
    except ImportError:
        return None
    data = await load_hub_weights(model_id, model_source or "huggingface")
    return TrainingWeightMetadata.model_validate(data) if data else None
