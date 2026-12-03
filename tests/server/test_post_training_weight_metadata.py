from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from gpustack.schemas.post_training_weight_metadata import TrainingWeightMetadata
from gpustack.schemas.workers import WorkerStateEnum
from gpustack.server import post_training_weight_metadata as metadata


@pytest.mark.asyncio
async def test_weight_lookup_uses_only_matching_ready_training_workers(monkeypatch):
    def worker(i, enabled=True):
        return SimpleNamespace(
            id=i,
            state=WorkerStateEnum.READY,
            unreachable=False,
            labels={"post-training": "enabled"} if enabled else {},
        )

    def weight(count):
        return TrainingWeightMetadata(
            source="local_safetensors",
            stored_elements=count,
            stored_bytes=2 * count,
            dtype_elements={"BF16": count},
            tensor_count=2,
        )

    read = AsyncMock(side_effect=[weight(12), weight(13)])
    monkeypatch.setattr(
        metadata.WorkerFilesystemClient, "read_training_weight_metadata", read
    )
    result = await metadata.load_training_weight_metadata(
        "/mnt/model", None, [worker(1), worker(2), worker(3, False)]
    )
    assert result is None and read.await_count == 2
