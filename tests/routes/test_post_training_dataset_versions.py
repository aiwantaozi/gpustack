import hashlib
import json
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import pytest_asyncio
from sqlalchemy.ext.asyncio import create_async_engine
from sqlmodel import SQLModel
from sqlmodel.ext.asyncio.session import AsyncSession
from starlette.requests import Request

from gpustack.api.exceptions import (
    ConflictException,
    HTTPException,
    InvalidException,
    NotFoundException,
)
from gpustack.config.config import get_global_config
from gpustack.routes import post_training
from gpustack.routes import post_training_datasets as versions_api
from gpustack.routes import post_training_tokenizer_preview as tokenizer_preview
from gpustack.schemas.post_training import (
    PostTrainingDataset,
    PostTrainingDatasetCreate,
    PostTrainingDatasetVersion,
    PostTrainingJob,
    PostTrainingJobCreate,
    PostTrainingOutput,
)
from gpustack.schemas.post_training_eval_tasks import (
    EvaluationTaskCreate,
    PostTrainingEvaluationTask,
)
from gpustack.server import post_training_dataset_store as store_module
from gpustack.server.object_store import InMemoryObjectStore, set_object_store
from gpustack.server.post_training_dataset_store import (
    held_out_cases_for,
    resolve_job_version,
    resolve_version,
    sizing_rows,
)
from gpustack.server.post_training_eval_tasks import custom_cases

_BOUNDARY = "dataset-boundary"
_TABLES = [
    PostTrainingDataset.__table__,
    PostTrainingDatasetVersion.__table__,
    PostTrainingJob.__table__,
    PostTrainingOutput.__table__,
    PostTrainingEvaluationTask.__table__,
]


@contextmanager
def _raises(kind, text):
    with pytest.raises(kind) as raised:
        yield
    assert text in raised.value.message


def _context(owner=1):
    return SimpleNamespace(
        user=None,
        is_platform_admin=False,
        current_principal_id=owner,
    )


def _sft(prompt, answer="Response"):
    return {
        "messages": [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": answer},
        ]
    }


def _prompt(prompt, answer="Reference"):
    return {"messages": [{"role": "user", "content": prompt}], "answer": answer}


def _jsonl(rows) -> bytes:
    return "".join(json.dumps(row) + "\n" for row in rows).encode()


def _form(files: dict, fields: dict | None = None) -> bytes:
    parts = []
    for name, value in (fields or {}).items():
        parts.append(
            f'--{_BOUNDARY}\r\nContent-Disposition: form-data; name="{name}"'
            f"\r\n\r\n{value}\r\n".encode()
        )
    for name, data in files.items():
        parts.append(
            f'--{_BOUNDARY}\r\nContent-Disposition: form-data; name="{name}"; '
            f'filename="{name}.jsonl"\r\nContent-Type: application/x-ndjson'
            "\r\n\r\n".encode() + data + b"\r\n"
        )
    return b"".join(parts) + f"--{_BOUNDARY}--\r\n".encode()


def _request(body: bytes) -> Request:
    chunks = [body[index : index + 37] for index in range(0, len(body), 37)]

    async def receive():
        if chunks:
            chunk = chunks.pop(0)
            return {"type": "http.request", "body": chunk, "more_body": bool(chunks)}
        return {"type": "http.request", "body": b"", "more_body": False}

    return Request(
        {
            "type": "http",
            "method": "POST",
            "path": "/",
            "query_string": b"",
            "headers": [
                (
                    b"content-type",
                    f"multipart/form-data; boundary={_BOUNDARY}".encode(),
                ),
                (b"content-length", str(len(body)).encode()),
            ],
        },
        receive,
    )


class CountingStore(InMemoryObjectStore):
    def __init__(self):
        super().__init__()
        self.signed = 0

    def presign_get(self, key, expires_seconds):
        self.signed += 1
        return f"{super().presign_get(key, expires_seconds)}&n={self.signed}"


@pytest.fixture
def object_store():
    store = CountingStore()
    set_object_store(store)
    store_module._object_cache.clear()
    yield store
    set_object_store(None)
    store_module._object_cache.clear()


@pytest_asyncio.fixture
async def session():
    engine = create_async_engine("sqlite+aiosqlite://")
    try:
        async with engine.begin() as connection:
            await connection.run_sync(
                lambda sync: SQLModel.metadata.create_all(sync, tables=_TABLES)
            )
        async with AsyncSession(engine, expire_on_commit=False) as value:
            yield value
    finally:
        await engine.dispose()


def _upload_dirs() -> list[Path]:
    root = Path(get_global_config().data_dir) / "post-training-uploads"
    return list(root.iterdir()) if root.exists() else []


async def _upload(session, files, *, name="Uploaded", sources=None, owner=1):
    fields = {"name": name}
    if sources is not None:
        fields["sources"] = json.dumps(sources)
    return await versions_api.upload_training_dataset(
        _request(_form(files, fields)), session, _context(owner)
    )


_TRAIN = [_sft(f"Train {index}") for index in range(3)]
_VALIDATION = [_sft("Validate")]
_EVALUATION = [_prompt("Held-out question")]
_SOURCE = {
    "provider": "huggingface",
    "repository": "owner/sample",
    "revision": "a" * 40,
    "path": "train.jsonl",
    "sha256": "b" * 64,
}


@pytest.mark.asyncio
async def test_upload_creates_v1_with_content_addressed_objects(session, object_store):
    public = await _upload(
        session,
        {
            "train": _jsonl(_TRAIN),
            "validation": _jsonl(_VALIDATION),
            "evaluation": _jsonl(_EVALUATION),
        },
        sources={"train": _SOURCE},
    )
    assert (public.storage, public.latest_version, public.row_count) == ("s3", 1, 3)
    assert public.latest_version_id is not None
    assert public.sources["rows"].model_dump() == _SOURCE
    version = await session.get(PostTrainingDatasetVersion, public.latest_version_id)
    assert set(version.splits) == {"train", "validation", "evaluation"}
    for split, item in version.splits.items():
        data = object_store.objects[item["key"]][0]
        # The recorded digest and size describe exactly the stored bytes.
        assert item["sha256"] == hashlib.sha256(data).hexdigest()
        assert item["size_bytes"] == len(data) == public.splits[split].size_bytes
        assert item["key"] == (
            f"gpustack/post-training/datasets/{public.id}/{item['sha256']}.jsonl"
        )
    assert version.facts["recipes"]["sft-lora"] == {"ok": True}
    assert version.facts["recipes"]["grpo"]["ok"] is False
    assert "must end with a user message" in version.facts["recipes"]["grpo"]["error"]
    assert version.facts["max_chars"] == len("Validate")
    assert _upload_dirs() == []


@pytest.mark.asyncio
async def test_upload_needs_object_storage(session):
    set_object_store(None)
    with pytest.raises(ConflictException):
        await _upload(session, {"train": _jsonl(_TRAIN)})


@pytest.mark.asyncio
async def test_upload_over_the_limit_is_413_and_leaves_no_files(
    session, object_store, monkeypatch
):
    monkeypatch.setattr(get_global_config(), "post_training_dataset_max_bytes", 64)
    with pytest.raises(HTTPException) as raised:
        await _upload(session, {"train": _jsonl(_TRAIN * 10)})
    assert raised.value.status_code == 413
    assert object_store.objects == {}
    assert _upload_dirs() == []


@pytest.mark.asyncio
async def test_invalid_rows_report_line_numbers_without_content(session, object_store):
    secret = "PRIVATE-TRAINING-TEXT"
    lines = [
        json.dumps(_sft("Fine")),
        "",
        "{not json",
        json.dumps({"messages": [{"role": "user", "content": secret}], "answer": 5}),
        json.dumps({"messages": [{"role": "robot", "content": secret}]}),
    ]
    lines += [json.dumps({"messages": []})] * 30
    response = await _upload(session, {"train": ("\n".join(lines) + "\n").encode()})
    assert response.status_code == 422
    body = json.loads(response.body)
    errors = body["errors"]
    assert len(errors) == 20
    assert [error["line"] for error in errors[:3]] == [3, 4, 5]
    assert {error["split"] for error in errors} == {"train"}
    assert "JSON" in errors[0]["message"]
    assert "answer" in errors[1]["message"]
    assert secret not in response.body.decode()
    assert object_store.objects == {}
    assert _upload_dirs() == []


@pytest.mark.asyncio
async def test_new_version_reuses_identical_objects(session, object_store):
    public = await _upload(session, {"train": _jsonl(_TRAIN)})
    puts = object_store.puts
    version = await versions_api.upload_training_dataset_version(
        public.id,
        _request(_form({"train": _jsonl(_TRAIN), "validation": _jsonl(_VALIDATION)})),
        session,
        _context(),
    )
    assert version.version == 2 and version.latest
    # Only the new validation split is uploaded; train is content addressed.
    assert object_store.puts == puts + 1
    dataset = await session.get(PostTrainingDataset, public.id)
    assert dataset.latest_version_id == version.id
    assert dataset.validation_row_count == 1
    with pytest.raises(NotFoundException):
        await versions_api.upload_training_dataset_version(
            public.id,
            _request(_form({"train": _jsonl(_TRAIN)})),
            session,
            _context(owner=2),
        )


@pytest.mark.asyncio
async def test_json_rows_create_v1_in_object_storage(session, object_store):
    public = await post_training.create_training_dataset(
        PostTrainingDatasetCreate(
            name="Hub import",
            rows=_TRAIN,
            evaluation_rows=_EVALUATION,
            sources={"rows": _SOURCE},
        ),
        session,
        _context(),
    )
    assert (public.storage, public.latest_version, public.row_count) == ("s3", 1, 3)
    dataset = await session.get(PostTrainingDataset, public.id)
    assert dataset.rows == [] and dataset.evaluation_row_count == 1
    assert len(object_store.objects) == 2
    listed = await post_training.list_training_datasets(session, _context())
    assert [(item.storage, item.splits["train"].row_count) for item in listed] == [
        ("s3", 3)
    ]


async def _inline_dataset(session, owner=1, rows=None, evaluation=None):
    set_object_store(None)
    return await post_training.create_training_dataset(
        PostTrainingDatasetCreate(
            name="Inline", rows=rows or _TRAIN, evaluation_rows=evaluation or []
        ),
        session,
        _context(owner),
    )


@pytest.mark.asyncio
async def test_inline_dataset_reads_as_virtual_v1_and_gets_versions(
    session, object_store
):
    dataset = await _inline_dataset(session)
    set_object_store(object_store)
    listed = await versions_api.list_training_dataset_versions(
        dataset.id, session, _context()
    )
    assert [(item.id, item.version, item.storage) for item in listed] == [
        (None, 1, "inline")
    ]
    legacy_job = PostTrainingJob(
        name="Legacy", dataset_id=dataset.id, recipe="sft-lora", model_id="m/m"
    )
    session.add(legacy_job)
    await session.commit()
    version = await versions_api.upload_training_dataset_version(
        dataset.id,
        _request(_form({"train": _jsonl([_sft("New")])})),
        session,
        _context(),
    )
    assert version.version == 2
    listed = await versions_api.list_training_dataset_versions(
        dataset.id, session, _context()
    )
    assert [(item.version, item.storage) for item in listed] == [
        (2, "s3"),
        (1, "inline"),
    ]
    # Jobs created before versioning count against the inline v1.
    assert (listed[1].job_count, listed[1].active_job_count) == (1, 1)
    assert listed[1].splits["train"].row_count == 3
    await session.refresh(legacy_job)
    view = await resolve_job_version(session, legacy_job)
    assert view.storage == "inline" and len(view.inline["train"]) == 3
    claim = await post_training._claim_payload(session, legacy_job)
    assert claim["dataset"].rows[0].messages[0].content == "Train 0"
    assert not hasattr(claim["dataset"], "splits")
    assert claim["dataset_version"] == 1


@pytest.mark.asyncio
async def test_preview_and_download_stream_object_rows(session, object_store):
    rows = [_sft(f"Row {index}") for index in range(150)]
    public = await _upload(session, {"train": _jsonl(rows)})
    preview = await versions_api.preview_training_dataset_version(
        public.id, 1, session, _context(), split="train", offset=120, limit=100
    )
    assert preview.total == 150
    assert [row.messages[0].content for row in preview.rows][:2] == [
        "Row 120",
        "Row 121",
    ]
    assert len(preview.rows) == 30
    response = await versions_api.download_training_dataset_version(
        public.id, 1, session, _context(), split="train"
    )
    body = b"".join([chunk async for chunk in response.body_iterator])
    version = await session.get(PostTrainingDatasetVersion, public.latest_version_id)
    assert body == object_store.objects[version.splits["train"]["key"]][0]
    assert "v1-train.jsonl" in response.headers["content-disposition"]
    legacy_preview = await post_training.preview_training_dataset(
        public.id, session, _context(), split="rows", offset=149, limit=5
    )
    assert legacy_preview.total == 150
    assert legacy_preview.rows[0].messages[0].content == "Row 149"
    legacy_download = await post_training.download_training_dataset(
        public.id, session, _context(), split="rows"
    )
    assert b"".join([chunk async for chunk in legacy_download.body_iterator]) == body
    with pytest.raises(NotFoundException):
        await versions_api.download_training_dataset_version(
            public.id, 1, session, _context(), split="evaluation"
        )
    with pytest.raises(NotFoundException):
        await versions_api.preview_training_dataset_version(
            public.id, 1, session, _context(owner=2)
        )


def _job_payload(dataset_id, recipe="sft-lora", version_id=None):
    return PostTrainingJobCreate(
        name="Run",
        dataset_id=dataset_id,
        dataset_version_id=version_id,
        recipe=recipe,
        min_gpu_memory_gib=8,
    )


@pytest.fixture
def job_routes(monkeypatch):
    monkeypatch.setattr(
        post_training, "_resolve_training_model", lambda *args: "owner/model"
    )
    monkeypatch.setattr(
        post_training, "_target_cluster", AsyncMock(return_value=SimpleNamespace(id=1))
    )
    monkeypatch.setattr(
        post_training, "_queue_reason", AsyncMock(return_value="training_busy")
    )


@pytest.mark.asyncio
async def test_jobs_pin_the_latest_or_requested_version(
    session, object_store, job_routes
):
    public = await _upload(
        session,
        {
            "train": _jsonl(_TRAIN),
            "validation": _jsonl(_VALIDATION),
            "evaluation": _jsonl(_EVALUATION),
        },
    )
    first = public.latest_version_id
    second = await versions_api.upload_training_dataset_version(
        public.id,
        _request(_form({"train": _jsonl([_sft("Second")])})),
        session,
        _context(),
    )
    job = await post_training.create_training_job(
        _job_payload(public.id), session, _context()
    )
    assert job.dataset_version_id == second.id
    pinned = await post_training.create_training_job(
        _job_payload(public.id, version_id=first), session, _context()
    )
    assert pinned.dataset_version_id == first
    with _raises(InvalidException, "must end with a user message"):
        await post_training.create_training_job(
            _job_payload(public.id, recipe="grpo"), session, _context()
        )
    other = await _upload(session, {"train": _jsonl(_TRAIN)}, name="Other")
    with pytest.raises(NotFoundException):
        await post_training.create_training_job(
            _job_payload(public.id, version_id=other.latest_version_id),
            session,
            _context(),
        )

    claim = await post_training._claim_payload(session, pinned)
    dataset = claim["dataset"].model_dump()
    assert (dataset["storage"], dataset["version"], claim["dataset_version"]) == (
        "s3",
        1,
        1,
    )
    # The held-out split never reaches a training Worker.
    assert set(dataset["splits"]) == {"train", "validation"}
    version = await session.get(PostTrainingDatasetVersion, first)
    for split, item in dataset["splits"].items():
        stored = version.splits[split]
        assert item["sha256"] == stored["sha256"]
        assert item["size_bytes"] == stored["size_bytes"]
        assert item["row_count"] == stored["row_count"]
        assert item["url"].startswith("https://objects.invalid/")
        assert "X-Amz-Expires=3600" in item["url"]
    again = await post_training._claim_payload(session, pinned)
    # Every claim response signs fresh URLs.
    assert again["dataset"].splits["train"].url != dataset["splits"]["train"]["url"]
    detail = await post_training.get_training_job(pinned.id, session, _context())
    assert (detail.dataset_version_id, detail.dataset_version) == (first, 1)
    assert detail.evaluation_row_count == 1
    listed = await post_training.list_training_jobs(session, _context())
    assert {(item.id, item.dataset_version) for item in listed} == {
        (job.id, 2),
        (pinned.id, 1),
    }


@pytest.mark.asyncio
async def test_delete_respects_references_and_removes_unused_objects(
    session, object_store, job_routes
):
    public = await _upload(session, {"train": _jsonl(_TRAIN)})
    first = public.latest_version_id
    await versions_api.upload_training_dataset_version(
        public.id,
        _request(_form({"train": _jsonl(_TRAIN), "evaluation": _jsonl(_EVALUATION)})),
        session,
        _context(),
    )
    job = await post_training.create_training_job(
        _job_payload(public.id, version_id=first), session, _context()
    )
    with _raises(ConflictException, "still uses"):
        await versions_api.delete_training_dataset_version(
            public.id, 1, session, _context()
        )
    job.state = "succeeded"
    session.add(job)
    await session.commit()
    deleted = await versions_api.delete_training_dataset_version(
        public.id, 1, session, _context()
    )
    assert deleted.state == "deleted"
    # The shared train object still belongs to version 2.
    assert len(object_store.objects) == 2
    again = await versions_api.delete_training_dataset_version(
        public.id, 1, session, _context()
    )
    assert again.state == "deleted"
    with pytest.raises(ConflictException):
        await post_training.create_training_job(
            _job_payload(public.id, version_id=first), session, _context()
        )
    job.state, job.checkpoint, job.worker_id = "failed", "checkpoint-1", 3
    session.add(job)
    await session.commit()
    with _raises(ConflictException, "cannot resume"):
        await post_training.resume_training_job(job.id, session, _context())
    with _raises(ConflictException, "at least one version"):
        await versions_api.delete_training_dataset_version(
            public.id, 2, session, _context()
        )

    task = PostTrainingEvaluationTask(
        name="Eval",
        mode="custom",
        state="running",
        config={"dataset_id": public.id, "dataset_version_id": public.id + 1},
        targets=[],
    )
    session.add(task)
    await session.commit()
    with _raises(ConflictException, "evaluation"):
        await versions_api.delete_training_dataset(public.id, session, _context())
    task.state = "succeeded"
    session.add(task)
    await session.commit()
    await versions_api.delete_training_dataset(public.id, session, _context())
    assert object_store.objects == {}
    assert await post_training.list_training_datasets(session, _context()) == []
    with pytest.raises(NotFoundException):
        await versions_api.list_training_dataset_versions(
            public.id, session, _context()
        )


@pytest.mark.asyncio
async def test_consumers_read_object_versions_through_the_helper(
    session, object_store, monkeypatch
):
    evaluation = [_prompt(f"Question {index}", str(index)) for index in range(25)]
    train = [_prompt(f"Train {index}") for index in range(5)]
    train.append(_prompt("x" * 500))
    public = await _upload(
        session, {"train": _jsonl(train), "evaluation": _jsonl(evaluation)}
    )
    view = await resolve_version(session, public.id, None)
    cases = await held_out_cases_for(view, recipe="grpo")
    assert [case.expected for case in cases][:2] == ["0", "1"]

    sampled = await custom_cases(
        view,
        EvaluationTaskCreate(name="E", mode="custom", model_id=1, dataset_id=public.id),
    )
    assert len(sampled) == 25
    assert sampled[0]["id"] == f"dataset-{public.id}:1"

    monkeypatch.setattr(store_module, "SIZING_SAMPLE_ROWS", 2)
    rows, validation_rows, total = await sizing_rows(view)
    # The longest prompt recorded at upload joins the leading sample.
    assert [row["messages"][0]["content"][:5] for row in rows] == [
        "Train",
        "Train",
        "xxxxx",
    ]
    assert (validation_rows, total) == ([], 6)

    sample = await tokenizer_preview._sample_dataset(session, public.id)
    assert len(sample.rows) == 6

    repeated = await _upload(
        session,
        {
            "train": _jsonl([_prompt("Question 3")] + train),
            "evaluation": _jsonl(evaluation),
        },
        name="Overlap",
    )
    view = await resolve_version(session, repeated.id, None)
    assert view.facts["evaluation_overlap_row"] == 4
    with _raises(InvalidException, "Evaluation row 4 repeats"):
        await held_out_cases_for(view, recipe="grpo")
