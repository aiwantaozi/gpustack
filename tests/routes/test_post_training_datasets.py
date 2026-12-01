from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from sqlalchemy.ext.asyncio import create_async_engine
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.api.exceptions import InvalidException, NotFoundException
from gpustack.routes import post_training
from gpustack.schemas.post_training import (
    DatasetFileRequest,
    DatasetSourceSearch,
    PostTrainingDataset,
    PostTrainingDatasetCreate,
)

_SOURCE = {
    "provider": "huggingface",
    "repository": "owner/sample",
    "revision": "a" * 40,
    "path": "validation.jsonl",
    "sha256": "b" * 64,
}


def _prompt(text):
    return {"messages": [{"role": "user", "content": text}]}


def _context(owner):
    return SimpleNamespace(
        user=None, is_platform_admin=False, current_principal_id=owner
    )


@pytest.mark.asyncio
async def test_preview_pages_one_split_and_only_exposes_owned_datasets():
    engine = create_async_engine("sqlite+aiosqlite://")
    try:
        async with engine.begin() as connection:
            await connection.run_sync(PostTrainingDataset.__table__.create)
        async with AsyncSession(engine) as session:
            payload = PostTrainingDatasetCreate(
                name="Fixture",
                rows=[_prompt("Train")],
                validation_rows=[_prompt("Validation 1"), _prompt("Validation 2")],
                evaluation_rows=[_prompt("Held-out") | {"answer": "Reference"}],
                sources={"validation_rows": _SOURCE},
            )
            saved = await post_training.create_training_dataset(
                payload, session, _context(1)
            )
            assert saved.sources["validation_rows"] == _SOURCE
            report = await post_training.preview_training_dataset(
                saved.id,
                session,
                _context(1),
                split="validation_rows",
                offset=1,
                limit=1,
            )
            assert report.total == 2
            assert report.rows[0].messages[0].content == "Validation 2"
            assert report.source.model_dump() == _SOURCE
            page = await post_training.preview_training_dataset(
                saved.id, session, _context(1), split="evaluation_rows"
            )
            assert page.rows[0].answer == "Reference"
            assert page.source is None
            with pytest.raises(NotFoundException):
                await post_training.preview_training_dataset(
                    saved.id, session, _context(2), split="validation_rows"
                )
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_source_cannot_be_attached_to_empty_split():
    payload = PostTrainingDatasetCreate(
        name="Fixture",
        rows=[_prompt("Train")],
        sources={"validation_rows": _SOURCE},
    )
    with pytest.raises(InvalidException) as error:
        await post_training.create_training_dataset(payload, None, _context(1))
    assert "non-empty split" in error.value.message


@pytest.mark.asyncio
async def test_hub_endpoints_pass_only_explicit_source_arguments(monkeypatch):
    read = AsyncMock(
        return_value={"revision": "a" * 40, "content": "[]", "sha256": "b" * 64}
    )
    search = AsyncMock(return_value=["owner/sample"])
    monkeypatch.setattr(post_training, "read_dataset_source_file", read)
    monkeypatch.setattr(post_training, "search_dataset_sources", search)
    await post_training.read_training_dataset_file(
        DatasetFileRequest.model_validate(_SOURCE)
    )
    read.assert_awaited_once_with(
        "huggingface", "owner/sample", "a" * 40, "validation.jsonl"
    )
    result = await post_training.find_training_dataset_repositories(
        DatasetSourceSearch(provider="modelscope", query="sample")
    )
    search.assert_awaited_once_with("modelscope", "sample")
    assert result == ["owner/sample"]
