from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from gpustack.schemas.workers import WorkerStateEnum
from gpustack.server import post_training_model_metadata as metadata


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "source, host, path",
    [
        (None, "huggingface.co", "/owner/model/resolve/main/config.json"),
        ("huggingface", "huggingface.co", "/owner/model/resolve/main/config.json"),
        ("modelscope", "modelscope.cn", "/api/v1/models/owner/model/repo"),
    ],
)
async def test_fetches_only_architecture_from_hubs(monkeypatch, source, host, path):
    fetch = AsyncMock(return_value=b'{"model_type":"llama"}')
    monkeypatch.setattr(metadata, "_get", fetch)
    config = await metadata.load_training_model_config("owner/model", source, [])
    assert config == {"model_type": "llama"}
    _, url, allowed_hosts = fetch.await_args.args
    assert url == "https://" + host + path
    assert host in allowed_hosts and fetch.await_args.kwargs["limit"] == 128 * 1024
    if source == "modelscope":
        assert fetch.await_args.kwargs["params"] == {
            "FilePath": "config.json",
            "Revision": "master",
        }


@pytest.mark.asyncio
async def test_unknown_input_cannot_choose_a_url(monkeypatch):
    fetch = AsyncMock()
    monkeypatch.setattr(metadata, "_get", fetch)
    for value in ("../model", "https://somewhere", "owner/a?x=1", "/model"):
        assert (
            await metadata.load_training_model_config(value, "huggingface", []) is None
        )
    fetch.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("response", [b"{}", b"[]", b"bad", TimeoutError()])
async def test_hub_lookup_is_optional(monkeypatch, response):
    fetch = AsyncMock()
    if isinstance(response, Exception):
        fetch.side_effect = response
    else:
        fetch.return_value = response
    monkeypatch.setattr(metadata, "_get", fetch)
    result = await metadata.load_training_model_config("owner/model", None, [])
    assert result == ({} if response == b"{}" else None)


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
