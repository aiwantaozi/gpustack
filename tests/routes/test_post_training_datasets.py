from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from pydantic import ValidationError
from sqlalchemy.ext.asyncio import create_async_engine
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.api.exceptions import InvalidException, NotFoundException
from gpustack.routes import post_training
from gpustack.schemas.post_training import (
    DatasetFileRequest,
    DatasetRepositoryRequest,
    DatasetSource,
    DatasetSourceBrowse,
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


@pytest.mark.asyncio
async def test_hub_browse_accepts_an_empty_query(monkeypatch):
    response = [{"repository": "owner/sample", "likes": 4}]
    browse = AsyncMock(return_value=response)
    monkeypatch.setattr(post_training, "browse_dataset_sources", browse)
    assert (
        await post_training.browse_training_dataset_repositories(
            DatasetSourceBrowse(provider="huggingface")
        )
        == response
    )
    browse.assert_awaited_once_with("huggingface", None, "trending")


@pytest.mark.asyncio
async def test_hub_catalog_uses_requested_revision(monkeypatch):
    response = {
        "revision": "a" * 40,
        "files": ["train-1.jsonl", "train-2.jsonl"],
        "configs": [
            {
                "name": "default",
                "splits": [
                    {
                        "name": "train",
                        "files": ["train-1.jsonl", "train-2.jsonl"],
                        "unavailable": False,
                    }
                ],
            }
        ],
    }
    inspect = AsyncMock(return_value=response)
    monkeypatch.setattr(post_training, "inspect_dataset_source", inspect)
    assert (
        await post_training.inspect_training_dataset_repository(
            DatasetRepositoryRequest(
                provider="huggingface", repository="owner/sample", revision="v2"
            )
        )
        == response
    )
    inspect.assert_awaited_once_with("huggingface", "owner/sample", "v2")


def test_source_manifest_keeps_the_single_file_contract():
    source = DatasetSource.model_validate(_SOURCE)
    assert source.model_dump() == _SOURCE
    assert [item.model_dump() for item in source.source_parts()] == [
        {"path": _SOURCE["path"], "sha256": _SOURCE["sha256"]}
    ]
    with pytest.raises(ValidationError, match="first dataset file"):
        DatasetSource.model_validate(
            _SOURCE | {"files": [{"path": "unrelated.jsonl", "sha256": "c" * 64}]}
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("same_snapshot", [True, False])
async def test_cannot_reuse_grouped_source_part_in_a_second_role(same_snapshot):
    second_part = {"path": "validation-002.jsonl", "sha256": "c" * 64}
    grouped = _SOURCE | {
        "config": "default",
        "split": "train",
        "files": [
            {"path": _SOURCE["path"], "sha256": _SOURCE["sha256"]},
            second_part,
        ],
    }
    other = _SOURCE | second_part
    if same_snapshot:
        other["sha256"] = "d" * 64
    else:
        other["repository"] = "owner/different"
        other["path"] = "holdout.jsonl"

    dataset = PostTrainingDatasetCreate(
        name="Overlap",
        rows=[_prompt("Train")],
        evaluation_rows=[_prompt("Holdout")],
        sources={"rows": grouped, "evaluation_rows": other},
    )
    with pytest.raises(InvalidException) as error:
        await post_training.create_training_dataset(dataset, None, _context(1))
    assert "share the source file" in error.value.message


@pytest.mark.asyncio
async def test_grouped_source_round_trips_in_saved_dataset(monkeypatch):
    async def save(session, dataset):
        return dataset

    monkeypatch.setattr(post_training, "_saved", save)
    grouped = _SOURCE | {
        "config": "default",
        "split": "validation",
        "files": [
            {"path": _SOURCE["path"], "sha256": _SOURCE["sha256"]},
            {"path": "validation-002.jsonl", "sha256": "c" * 64},
        ],
    }
    dataset = PostTrainingDatasetCreate(
        name="Grouped",
        rows=[_prompt("Train")],
        validation_rows=[_prompt("Validation")],
        sources={"validation_rows": grouped},
    )
    saved = await post_training.create_training_dataset(dataset, None, _context(1))
    assert saved.sources["validation_rows"] == grouped
