"""Read training architecture metadata without loading weights or repository code."""

import asyncio
import json

import aiohttp
import httpx

from gpustack.api.exceptions import HTTPException
from gpustack.client.worker_filesystem_client import WorkerFilesystemClient
from gpustack.schemas.filesystem import MAX_TRAINING_CONFIG_BYTES
from gpustack.schemas.workers import Worker, WorkerStateEnum
from gpustack.server.post_training_dataset_sources import (
    _get,
    _HUGGINGFACE,
    _HUGGINGFACE_DOWNLOAD_HOSTS,
    _MODELSCOPE,
    _MODELSCOPE_DOWNLOAD_HOSTS,
    _valid_repository,
)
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
    model_id: str, model_source: str | None, workers: list[Worker]
) -> dict | None:
    """Look up a public Hub config or sample local configs on authorized Workers."""
    if model_source == "local_path" or (
        model_source is None and model_id.startswith("/")
    ):
        return await _local_config(model_id, workers)
    if not _valid_repository(model_id):
        return None
    if model_source in (None, "huggingface"):
        url = f"{_HUGGINGFACE}/{model_id}/resolve/main/config.json"
        hosts = _HUGGINGFACE_DOWNLOAD_HOSTS
        params = None
    elif model_source == "modelscope":
        url = f"{_MODELSCOPE}/api/v1/models/{model_id}/repo"
        hosts = _MODELSCOPE_DOWNLOAD_HOSTS
        params = {"Revision": "master", "FilePath": "config.json"}
    else:
        return None
    try:
        async with (
            asyncio.timeout(4),
            httpx.AsyncClient(follow_redirects=False, trust_env=False) as client,
        ):
            body = await _get(
                client, url, hosts, params=params, limit=MAX_TRAINING_CONFIG_BYTES
            )
        config = json.loads(body)
    except (HTTPException, TimeoutError, ValueError, RecursionError):
        return None
    return config if isinstance(config, dict) else None
