"""Read training architecture metadata without loading weights or repository code."""

import asyncio

import aiohttp

from gpustack.client.worker_filesystem_client import WorkerFilesystemClient
from gpustack.schemas.workers import Worker, WorkerStateEnum
from gpustack.utils.post_training import is_training_worker


async def _worker_config(
    client: WorkerFilesystemClient, worker: Worker, model_id: str
) -> dict | None:
    try:
        return await client.read_training_model_config(worker, model_id)
    except (aiohttp.ClientError, OSError, ValueError, RecursionError):
        return None


async def _local_config(model_id: str, workers: list[Worker]) -> dict | None:
    ready = [
        worker
        for worker in workers
        if worker.state == WorkerStateEnum.READY
        and not worker.unreachable
        and is_training_worker(worker)
    ]
    if not ready:
        return None
    # Samples bound request fan-out even in a large cluster. A disagreement
    # means this local path does not identify a single architecture.
    async with WorkerFilesystemClient() as client:
        samples = await asyncio.gather(
            *(_worker_config(client, worker, model_id) for worker in ready[:4])
        )
    configs = [sample for sample in samples if sample]
    if configs:
        try:
            if all(sample == configs[0] for sample in configs[1:]):
                return configs[0]
        except RecursionError:
            return None
    return None


async def load_training_model_config(
    model_id: str,
    model_source: str | None,
    workers: list[Worker],
    *,
    revision: str | None = None,
) -> dict | None:
    """Look up a public Hub config or sample local configs on authorized Workers."""
    if model_source == "local_path" or (
        model_source is None and model_id.startswith("/")
    ):
        return await _local_config(model_id, workers) if revision is None else None
    try:
        from gpustack_training_estimator.hub import load_hub_config
    except ImportError:
        return None
    return await load_hub_config(
        model_id, model_source or "huggingface", revision=revision
    )
