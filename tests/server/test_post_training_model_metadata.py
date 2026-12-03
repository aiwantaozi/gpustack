from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from gpustack.schemas.workers import WorkerStateEnum
from gpustack.server import post_training_model_metadata as metadata


def _worker(worker_id, dedicated=True, online=True):
    return SimpleNamespace(
        id=worker_id,
        state=WorkerStateEnum.READY,
        unreachable=not online,
        labels={"post-training": "enabled"} if dedicated else {},
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("conflict", [True, False])
async def test_training_mount_uses_only_reachable_training_workers(
    monkeypatch, conflict
):
    found = []

    async def fetch(client, worker, path):
        assert path == "/worker-only/model"
        found.append(worker.id)
        if worker.id == 1:
            raise TimeoutError
        return {"hidden_size": 1024 if worker.id == 2 or not conflict else 2048}

    monkeypatch.setattr(
        metadata.WorkerFilesystemClient, "read_training_model_config", fetch
    )
    workers = [
        _worker(1),
        _worker(2),
        _worker(3),
        _worker(4, dedicated=False),
        _worker(5, online=False),
    ]
    result = await metadata.load_training_model_config(
        "/worker-only/model", None, workers
    )
    assert sorted(found) == [1, 2, 3]
    assert result == (None if conflict else {"hidden_size": 1024})


@pytest.mark.asyncio
async def test_public_training_config_delegates_to_estimator(monkeypatch):
    hub = pytest.importorskip("gpustack_training_estimator.hub")
    read = AsyncMock(return_value={"model_type": "llama"})
    monkeypatch.setattr(hub, "load_hub_config", read)
    revision = "a" * 40
    assert await metadata.load_training_model_config(
        "owner/model", None, [], revision=revision
    ) == {"model_type": "llama"}
    read.assert_awaited_once_with("owner/model", "huggingface", revision=revision)
