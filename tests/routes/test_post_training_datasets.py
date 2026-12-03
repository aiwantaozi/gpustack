import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import pytest_asyncio
from pydantic import ValidationError
from sqlalchemy.ext.asyncio import create_async_engine
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.api.exceptions import (
    ConflictException,
    InvalidException,
    NotFoundException,
)
from gpustack.routes import post_training
from gpustack.schemas.post_training import (
    DatasetFileRequest,
    DatasetRepositoryRequest,
    DatasetSource,
    DatasetSourceBrowse,
    DatasetSourceSearch,
    PostTrainingDataset,
    PostTrainingDatasetCreate,
    PostTrainingJob,
    PostTrainingJobCreate,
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


@pytest_asyncio.fixture
async def dataset_session():
    engine = create_async_engine("sqlite+aiosqlite://")
    try:
        async with engine.begin() as connection:
            await connection.run_sync(PostTrainingDataset.__table__.create)
        async with AsyncSession(engine) as session:
            yield session
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_dataset_archive_restore_and_rename_keep_the_saved_input(
    dataset_session, monkeypatch
):
    session = dataset_session
    owner = _context(1)

    def sft_row(prompt):
        return {
            "messages": _prompt(prompt)["messages"]
            + [{"role": "assistant", "content": "Response"}]
        }

    saved = await post_training.create_training_dataset(
        PostTrainingDatasetCreate(
            name="Fixture",
            rows=[sft_row("Train")],
            validation_rows=[sft_row("検証")],
            evaluation_rows=[_prompt("Held-out") | {"answer": "Reference"}],
            sources={"validation_rows": _SOURCE},
        ),
        session,
        owner,
    )
    identifier, original_rows = saved.id, saved.rows
    patch = post_training.PostTrainingDatasetUpdate
    with pytest.raises(NotFoundException):
        await post_training.update_training_dataset(
            identifier, patch(archived=True), session, _context(2)
        )
    archived = await post_training.update_training_dataset(
        identifier, patch(name=" Renamed ", archived=True), session, owner
    )
    assert archived.id == identifier
    assert archived.name == "Renamed"
    assert archived.archived_at is not None
    assert archived.rows == original_rows
    assert archived.sources == {"validation_rows": _SOURCE}
    timestamp = archived.archived_at
    archived = await post_training.update_training_dataset(
        identifier, patch(archived=True), session, owner
    )
    assert archived.archived_at == timestamp
    assert await post_training.list_training_datasets(session, owner) == []
    for status in ("archived", "all"):
        results = await post_training.list_training_datasets(
            session, owner, status=status
        )
        assert [dataset.id for dataset in results] == [identifier]
        assert (
            await post_training.list_training_datasets(
                session, _context(2), status=status
            )
            == []
        )

    preview = await post_training.preview_training_dataset(
        identifier, session, owner, split="validation_rows"
    )
    assert preview.total == 1
    assert preview.source.model_dump() == _SOURCE

    existing_job = PostTrainingJob(
        id=8,
        name="Existing run",
        dataset_id=identifier,
        recipe="sft-lora",
        model_id="owner/model",
        max_steps=1,
        attempt=2,
        state="claimed",
        created_at=saved.created_at,
        updated_at=saved.updated_at,
    )
    claim = await post_training._claim_payload(session, existing_job)
    assert claim["dataset"].id == identifier
    assert claim["dataset"].rows[0].messages[0].content == "Train"
    monkeypatch.setattr(
        post_training, "_visible_job", AsyncMock(return_value=existing_job)
    )
    detail = await post_training.get_training_job(8, session, owner)
    assert detail.evaluation_row_count == 1

    job = PostTrainingJobCreate(name="Job", dataset_id=identifier, recipe="sft-lora")
    monkeypatch.setenv("GPUSTACK_POST_TRAINING_RECIPES", "sft-lora")
    monkeypatch.setattr(
        post_training,
        "_job_resource_estimate",
        AsyncMock(return_value={"method": "unavailable"}),
    )
    cluster = AsyncMock(return_value=SimpleNamespace(id=3))
    monkeypatch.setattr(post_training, "_target_cluster", cluster)
    with pytest.raises(ConflictException) as error:
        await post_training.create_training_job(job, session, owner)
    assert "archived" in error.value.message
    cluster.assert_not_awaited()
    with pytest.raises(NotFoundException):
        await post_training.create_training_job(job, session, _context(2))

    restored = await post_training.update_training_dataset(
        identifier, patch(archived=False), session, owner
    )
    assert restored.archived_at is None
    assert [
        dataset.id
        for dataset in await post_training.list_training_datasets(session, owner)
    ] == [identifier]
    monkeypatch.setattr(
        post_training, "_saved", AsyncMock(side_effect=lambda _, obj: obj)
    )
    created = await post_training.create_training_job(job, session, owner)
    assert created.dataset_id == identifier


@pytest.mark.asyncio
async def test_dataset_download_exports_the_entire_saved_split_for_its_owner(
    dataset_session,
):
    session = dataset_session
    owner = _context(1)
    saved = await post_training.create_training_dataset(
        PostTrainingDatasetCreate(
            name="任意の名前",
            rows=[_prompt("Train")],
            evaluation_rows=[
                _prompt("First\nline") | {"answer": "検証", "critical": True},
                _prompt("Second") | {"answer": "Reference", "facts": {"key": "val"}},
            ],
        ),
        session,
        owner,
    )
    identifier = saved.id
    await post_training.update_training_dataset(
        identifier,
        post_training.PostTrainingDatasetUpdate(archived=True),
        session,
        owner,
    )
    response = await post_training.download_training_dataset(
        identifier, session, owner, split="evaluation_rows"
    )
    assert response.media_type == "application/x-ndjson"
    assert response.headers["content-disposition"] == (
        f'attachment; filename="dataset-{identifier}-evaluation.jsonl"'
    )
    assert response.headers["cache-control"] == "private, no-store"
    text = response.body.decode("utf-8")
    assert "検証" in text
    assert text.endswith("\n")
    assert [json.loads(line) for line in text.splitlines()] == [
        {key: value for key, value in row.items() if value is not None}
        for row in saved.evaluation_rows
    ]
    with pytest.raises(NotFoundException):
        await post_training.download_training_dataset(
            identifier, session, _context(2), split="evaluation_rows"
        )
    with pytest.raises(NotFoundException):
        await post_training.download_training_dataset(
            identifier, session, owner, split="validation_rows"
        )


@pytest.mark.parametrize(
    "changes", [{}, {"name": " "}, {"rows": []}, {"archived": None}]
)
def test_dataset_patch_requires_a_supported_change(changes):
    with pytest.raises(ValidationError):
        post_training.PostTrainingDatasetUpdate(**changes)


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
