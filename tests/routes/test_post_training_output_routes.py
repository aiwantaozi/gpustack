"""Checkpoints and artifacts stored in S3-compatible storage by training Workers."""

import hashlib
import io
import logging
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock
from urllib.parse import parse_qs, urlparse
from zipfile import ZipFile

import pytest
import pytest_asyncio
from fastapi.responses import FileResponse, RedirectResponse
from pydantic import ValidationError
from sqlalchemy.ext.asyncio import create_async_engine
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.api.exceptions import (
    ConflictException,
    InvalidException,
    NotFoundException,
    PayloadTooLargeException,
)
from gpustack.routes import post_training
from gpustack.schemas.post_training import (
    PostTrainingClaim,
    PostTrainingClaimsRequest,
    PostTrainingDataset,
    PostTrainingDatasetVersion,
    PostTrainingJob,
    PostTrainingMetric,
    PostTrainingOutput,
    PostTrainingOutputComplete,
    PostTrainingOutputRegister,
    PostTrainingWorkerReport,
)
from gpustack.schemas.workers import (
    GPUDeviceStatus,
    MemoryInfo,
    Worker,
    WorkerStateEnum,
    WorkerStatus,
)
from gpustack.server import post_training_outputs as outputs
from gpustack.server.object_store import InMemoryObjectStore, set_object_store
from gpustack.utils.post_training import GIB

_ROWS = [{"messages": [{"role": "user", "content": "1 + 1?"}], "answer": "2"}]
_FAKE_HOST = "objects.invalid"


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _gpu(index, gib):
    return GPUDeviceStatus(
        type="cuda",
        index=index,
        uuid=f"GPU-{index:04}",
        name=f"GPU {index}",
        memory=MemoryInfo(total=int(gib * GIB)),
        compute_capability="8.0",
    )


def _worker(*devices, worker_id=9):
    return Worker(
        id=worker_id,
        name=f"trainer-{worker_id}",
        labels={"post-training": "enabled"},
        cluster_id=2,
        hostname="node",
        ip=f"10.0.0.{worker_id}",
        ifname="eth0",
        port=10150,
        worker_uuid=f"w{worker_id}",
        state=WorkerStateEnum.READY,
        unreachable=False,
        status=WorkerStatus(
            gpu_devices=list(devices), supports_training_gpu_pinning=True
        ),
    )


def _job(**updates):
    fields = dict(
        id=1,
        cluster_id=2,
        dataset_id=3,
        owner_principal_id=1,
        name="Job 1",
        recipe="sft-lora",
        model_id="owner/model",
        max_steps=8,
        state="queued",
        attempt=0,
        worker_id=None,
        min_gpu_memory_gib=20,
    )
    return PostTrainingJob(**(fields | updates))


def _context():
    return SimpleNamespace(user=None, is_platform_admin=False, current_principal_id=1)


def _report(**fields):
    return PostTrainingWorkerReport.model_validate(
        {"worker_id": 9, "job_id": 1, "attempt": 1, "state": "running"} | fields
    )


class TrackingStore(InMemoryObjectStore):
    """Count reads and signatures so tests can tell cache hits from downloads."""

    def __init__(self):
        super().__init__()
        self.reads = 0
        self.signed = 0

    async def open_stream(self, key):
        self.reads += 1
        async for chunk in super().open_stream(key):
            yield chunk

    def presign_get(self, key, expires_seconds, filename=None):
        self.signed += 1
        url = super().presign_get(key, expires_seconds, filename)
        return f"{url}&n={self.signed}"


@pytest.fixture
def store():
    value = TrackingStore()
    set_object_store(value)
    yield value
    set_object_store(None)


@pytest.fixture
def data_dir(config, tmp_path, monkeypatch):
    monkeypatch.setattr(config, "data_dir", str(tmp_path))
    return tmp_path


@pytest_asyncio.fixture
async def session(data_dir, monkeypatch):
    engine = create_async_engine("sqlite+aiosqlite://")
    async with engine.begin() as connection:
        for table in (
            Worker,
            PostTrainingDataset,
            PostTrainingDatasetVersion,
            PostTrainingJob,
            PostTrainingMetric,
            PostTrainingOutput,
        ):
            await connection.run_sync(table.__table__.create)
    workers = {
        9: _worker(_gpu(0, 24), _gpu(1, 80)),
        10: _worker(_gpu(0, 80), worker_id=10),
    }
    async with AsyncSession(engine, expire_on_commit=False) as value:
        value.add(
            PostTrainingDataset(
                id=3,
                name="Rows",
                rows=_ROWS,
                validation_rows=[],
                evaluation_rows=[],
                row_count=1,
                validation_row_count=0,
                evaluation_row_count=0,
            )
        )
        value.add_all(workers.values())
        await value.commit()

        async def get_worker(session, _principal, worker_id):
            return await session.get(Worker, worker_id)

        monkeypatch.setattr(
            post_training,
            "_worker",
            get_worker,
        )
        monkeypatch.setattr(
            post_training, "_busy_with_inference", AsyncMock(return_value=False)
        )
        yield value
    await engine.dispose()


async def _claims(session, worker_id=9):
    request = PostTrainingClaimsRequest(worker_id=worker_id, supports_gpu_pinning=True)
    response = await post_training.claim_training_jobs(request, session, Mock())
    return [PostTrainingClaim.model_validate(item) for item in response["attempts"]]


async def _running(session, **job_fields) -> PostTrainingJob:
    session.add(_job(**job_fields))
    await session.commit()
    assert [claim.id for claim in await _claims(session)] == [1]
    return await session.get(PostTrainingJob, 1)


def _checkpoint(step: int, weights: bytes = b"weights") -> dict[str, bytes]:
    name = f"checkpoints/checkpoint-{step}"
    return {
        f"{name}/.complete": b"",
        f"{name}/trainer_state.json": f'{{"global_step": {step}}}'.encode(),
        f"{name}/adapter_model.safetensors": weights,
        "input-manifest.json": b"{}",
    }


def _zip() -> bytes:
    buffer = io.BytesIO()
    with ZipFile(buffer, "w") as archive:
        archive.writestr("adapter_model.safetensors", "tensor")
        archive.writestr("adapter_config.json", "{}")
    return buffer.getvalue()


def _manifest(files: dict[str, bytes]) -> list[dict]:
    return [
        {"path": path, "size_bytes": len(data), "sha256": _sha(data)}
        for path, data in files.items()
    ]


async def _register(
    session, kind, name, files, *, step=None, attempt=1, worker_id=9, manifest=None
):
    payload = PostTrainingOutputRegister(
        worker_id=worker_id,
        job_id=1,
        attempt=attempt,
        kind=kind,
        name=name,
        step=step,
        files=manifest if manifest is not None else _manifest(files),
    )
    return await post_training.register_training_output(payload, session, Mock())


def _key(url: str) -> str:
    return urlparse(url).path.lstrip("/")


def _upload(store: InMemoryObjectStore, uploads, files: dict[str, bytes]) -> list:
    """Upload like a Worker and return the ETags of multipart files."""
    parts = []
    for upload in uploads.uploads:
        data = files[upload.path]
        if upload.method == "PUT":
            store.put_bytes(_key(upload.url), data)
            continue
        etags = []
        for part in upload.parts:
            upload_id = parse_qs(urlparse(part.url).query)["uploadId"][0]
            start = (part.number - 1) * upload.part_size
            chunk = data[start : start + upload.part_size]
            etags.append(store.upload_part(upload_id, part.number, chunk))
        parts.append({"path": upload.path, "etags": etags})
    return parts


async def _complete(session, output_id, parts=(), *, attempt=1, worker_id=9):
    payload = PostTrainingOutputComplete(
        worker_id=worker_id, job_id=1, attempt=attempt, parts=list(parts)
    )
    return await post_training.complete_training_output(
        output_id, payload, session, Mock()
    )


async def _store(session, store, kind, name, files, **fields):
    uploads = await _register(session, kind, name, files, **fields)
    parts = _upload(store, uploads, files)
    return await _complete(session, uploads.id, parts, attempt=fields.get("attempt", 1))


async def _store_checkpoint(session, store, step, **fields):
    return await _store(
        session,
        store,
        "checkpoint",
        f"checkpoints/checkpoint-{step}",
        _checkpoint(step),
        step=step,
        **fields,
    )


async def _rows(session) -> list[PostTrainingOutput]:
    session.expire_all()
    statement = select(PostTrainingOutput).order_by(PostTrainingOutput.id)
    return list((await session.exec(statement)).all())


# --- Register ------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_register_needs_configured_output_storage(session):
    await _running(session)
    with pytest.raises(ConflictException) as raised:
        await _store_checkpoint(session, None, 2)
    assert raised.value.message == "Output storage is not configured"


_CKPT = "checkpoints/checkpoint-2"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("kind", "name", "step", "paths", "message"),
    [
        ("checkpoint", _CKPT, 2, ["/etc/passwd"], "normalized relative path"),
        ("checkpoint", _CKPT, 2, [f"{_CKPT}/../x"], "normalized relative path"),
        ("checkpoint", _CKPT, 2, [f"{_CKPT}//x"], "normalized relative path"),
        ("checkpoint", _CKPT, 3, list(_checkpoint(2)), "checkpoint-<step>"),
        ("checkpoint", "checkpoint-2", 2, list(_checkpoint(2)), "checkpoint-<step>"),
        (
            "checkpoint",
            _CKPT,
            2,
            [*_checkpoint(2), "checkpoints/checkpoint-1/x"],
            "outside",
        ),
        ("checkpoint", _CKPT, 2, [f"{_CKPT}/trainer_state.json"], ".complete"),
        ("checkpoint", _CKPT, 2, [f"{_CKPT}/.complete"], "trainer_state.json"),
        ("artifact", "output/adapter", None, ["adapter.zip"], "artifact.zip"),
        (
            "artifact",
            "output/adapter",
            None,
            ["artifact.zip", "extra.bin"],
            "artifact.zip",
        ),
    ],
)
async def test_register_rejects_invalid_manifests(
    session, store, kind, name, step, paths, message
):
    await _running(session)
    manifest = [{"path": path, "size_bytes": 1, "sha256": "a" * 64} for path in paths]
    with pytest.raises(InvalidException) as raised:
        await _register(session, kind, name, {}, step=step, manifest=manifest)
    assert message in raised.value.message
    assert await _rows(session) == []


@pytest.mark.parametrize(
    "files",
    [
        [],
        [{"path": "a", "size_bytes": 1, "sha256": "A" * 64}],
        [{"path": "a", "size_bytes": -1, "sha256": "a" * 64}],
        [{"path": "a", "size_bytes": 1, "sha256": "a" * 64}] * 1001,
    ],
)
def test_register_payload_bounds_files(files):
    with pytest.raises(ValidationError):
        PostTrainingOutputRegister(
            worker_id=9, job_id=1, attempt=1, kind="artifact", name="a", files=files
        )


@pytest.mark.asyncio
async def test_register_rejects_duplicate_paths(session, store):
    await _running(session)
    manifest = _manifest(_checkpoint(2)) * 2
    with pytest.raises(InvalidException) as raised:
        await _register(session, "checkpoint", _CKPT, {}, step=2, manifest=manifest)
    assert "unique" in raised.value.message


@pytest.mark.asyncio
async def test_register_rejects_outputs_over_the_size_limit(
    session, store, config, monkeypatch
):
    await _running(session)
    monkeypatch.setattr(config, "post_training_output_max_bytes", 10)
    with pytest.raises(PayloadTooLargeException) as raised:
        await _register(session, "checkpoint", _CKPT, _checkpoint(2, b"x" * 20), step=2)
    assert raised.value.status_code == 413
    huge = [{"path": "artifact.zip", "size_bytes": 257 * 1024**2, "sha256": "a" * 64}]
    monkeypatch.setattr(config, "post_training_output_max_bytes", 1024**4)
    with pytest.raises(PayloadTooLargeException):
        await _register(session, "artifact", "output/adapter", {}, manifest=huge)
    assert await _rows(session) == []


@pytest.mark.asyncio
async def test_register_refuses_attempts_that_no_longer_accept_outputs(session, store):
    job = await _running(session)
    with pytest.raises(ConflictException):
        await _register(session, "checkpoint", _CKPT, _checkpoint(2), step=2, attempt=2)
    job.state = "cancelling"
    session.add(job)
    await session.commit()
    # The checkpoint a runner saves on SIGTERM may still be uploaded.
    await _store_checkpoint(session, store, 2)
    with pytest.raises(ConflictException):
        await _register(session, "artifact", "output/adapter", {"artifact.zip": b"z"})
    job.state = "cancelled"
    session.add(job)
    await session.commit()
    with pytest.raises(ConflictException):
        await _store_checkpoint(session, store, 3)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("max_parts", "part_size", "part_count"),
    [
        (10000, 8, 4),
        # A part never gets so small that the upload needs over max_parts parts.
        (2, 15, 2),
    ],
)
async def test_register_uses_put_or_multipart_by_size_and_completes(
    session, store, monkeypatch, caplog, max_parts, part_size, part_count
):
    monkeypatch.setenv("GPUSTACK_POST_TRAINING_MULTIPART_THRESHOLD_BYTES", "20")
    monkeypatch.setenv("GPUSTACK_POST_TRAINING_MULTIPART_PART_BYTES", "8")
    monkeypatch.setattr(outputs, "OUTPUT_MAX_PARTS", max_parts)
    caplog.set_level(logging.DEBUG)
    await _running(session)
    files = _checkpoint(2, b"0123456789" * 3)

    uploads = await _register(session, "checkpoint", _CKPT, files, step=2)

    methods = {upload.path: upload for upload in uploads.uploads}
    big = methods[f"{_CKPT}/adapter_model.safetensors"]
    assert big.method == "MULTIPART" and big.url is None
    assert big.part_size == part_size
    assert [part.number for part in big.parts] == list(range(1, part_count + 1))
    assert {upload.method for path, upload in methods.items() if upload is not big} == {
        "PUT"
    }
    dumped = uploads.model_dump()["uploads"]
    assert {"path", "method", "url"} == set(
        next(item for item in dumped if item["method"] == "PUT")
    )
    (row,) = await _rows(session)
    assert row.state == "uploading" and row.step == 2 and row.attempt == 1
    assert row.key_prefix == f"gpustack/post-training/jobs/1/outputs/{row.id}"
    assert list(row.multipart) == [big.path]
    assert row.size_bytes == sum(len(data) for data in files.values())

    parts = _upload(store, uploads, files)
    public = await _complete(session, uploads.id, parts)

    assert public.state == "ready" and public.file_count == 4
    assert public.manifest_sha256 == outputs.manifest_sha256(_manifest(files))
    (row,) = await _rows(session)
    assert row.multipart is None and row.completed_at is not None
    assert store.objects[f"{row.key_prefix}/{big.path}"][0] == files[big.path]
    assert store.multipart == {}
    # Presigned URLs never reach logs or the database.
    assert _FAKE_HOST not in caplog.text
    assert _FAKE_HOST not in str(row.model_dump())


@pytest.mark.asyncio
async def test_complete_verifies_objects_and_is_idempotent(session, store):
    await _running(session)
    files = {"artifact.zip": _zip()}
    uploads = await _register(session, "artifact", "output/adapter", files)
    key = _key(uploads.uploads[0].url)

    for stored in (None, files["artifact.zip"][:-1]):
        if stored is not None:
            store.put_bytes(key, stored)
        with pytest.raises(InvalidException) as raised:
            await _complete(session, uploads.id)
        assert raised.value.message == "Uploaded output does not match its manifest"
        assert (await _rows(session))[0].state == "uploading"

    store.put_bytes(key, files["artifact.zip"])
    first = await _complete(session, uploads.id)
    again = await _complete(session, uploads.id)
    assert first.state == again.state == "ready"
    assert first.completed_at == again.completed_at

    with pytest.raises(NotFoundException):
        await _complete(session, uploads.id + 1)


@pytest.mark.asyncio
async def test_complete_needs_the_etags_of_every_multipart_file(
    session, store, monkeypatch
):
    monkeypatch.setenv("GPUSTACK_POST_TRAINING_MULTIPART_THRESHOLD_BYTES", "4")
    monkeypatch.setenv("GPUSTACK_POST_TRAINING_MULTIPART_PART_BYTES", "4")
    await _running(session)
    files = {"artifact.zip": b"0123456789"}
    uploads = await _register(session, "artifact", "output/adapter", files)
    parts = _upload(store, uploads, files)
    with pytest.raises(InvalidException):
        await _complete(session, uploads.id)
    with pytest.raises(InvalidException):
        await _complete(session, uploads.id, [{"path": "artifact.zip", "etags": ["x"]}])
    assert (await _complete(session, uploads.id, parts)).state == "ready"


@pytest.mark.asyncio
async def test_register_replaces_unfinished_uploads_of_the_same_output(
    session, store, monkeypatch
):
    monkeypatch.setenv("GPUSTACK_POST_TRAINING_MULTIPART_THRESHOLD_BYTES", "4")
    monkeypatch.setenv("GPUSTACK_POST_TRAINING_MULTIPART_PART_BYTES", "4")
    await _running(session)
    files = _checkpoint(2, b"0123456789")
    first = await _register(session, "checkpoint", _CKPT, files, step=2)
    started = set(store.multipart)
    assert len(started) == 2
    second = await _register(session, "checkpoint", _CKPT, files, step=2)
    assert [row.id for row in await _rows(session)] == [second.id] != [first.id]
    # The abandoned multipart uploads were aborted.
    assert len(store.multipart) == 2 and not started & set(store.multipart)


@pytest.mark.asyncio
async def test_ready_artifact_survives_until_its_replacement_completes(session, store):
    await _running(session)
    files = {"artifact.zip": _zip()}
    stored = await _store(session, store, "artifact", "output/adapter", files)
    replacement = await _register(session, "artifact", "output/adapter", files)

    assert {row.id: row.state for row in await _rows(session)} == {
        stored.id: "ready",
        replacement.id: "uploading",
    }
    assert any(f"/outputs/{stored.id}/" in key for key in store.objects)

    await _complete(session, replacement.id, _upload(store, replacement, files))
    assert [(row.id, row.state) for row in await _rows(session)] == [
        (replacement.id, "ready")
    ]
    assert not any(f"/outputs/{stored.id}/" in key for key in store.objects)


# --- Reports -------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_report_accepts_only_stored_checkpoints_and_purges_older_ones(
    session, store
):
    await _running(session)
    job = await post_training.report_training_job(
        _report(checkpoint="checkpoints/checkpoint-2"), session, Mock()
    )
    assert job.checkpoint is None

    two = await _store_checkpoint(session, store, 2)
    job = await post_training.report_training_job(
        _report(checkpoint="checkpoints/checkpoint-2"), session, Mock()
    )
    assert job.checkpoint == "checkpoints/checkpoint-2"

    pending = await _register(
        session, "checkpoint", "checkpoints/checkpoint-3", _checkpoint(3), step=3
    )
    newer = await _register(
        session, "checkpoint", "checkpoints/checkpoint-6", _checkpoint(6), step=6
    )
    four = await _store_checkpoint(session, store, 4)
    # An unknown or still uploading checkpoint never replaces the stored one.
    for name in ("checkpoints/checkpoint-5", "checkpoints/checkpoint-3"):
        job = await post_training.report_training_job(
            _report(checkpoint=name), session, Mock()
        )
        assert job.checkpoint == "checkpoints/checkpoint-2"

    job = await post_training.report_training_job(
        _report(checkpoint="checkpoints/checkpoint-4"), session, Mock()
    )

    assert job.checkpoint == "checkpoints/checkpoint-4"
    remaining = {row.id: row.state for row in await _rows(session)}
    assert remaining == {four.id: "ready", newer.id: "uploading"}
    assert pending.id not in remaining and two.id not in remaining
    assert all(f"/outputs/{four.id}/" in key for key in store.objects)


@pytest.mark.asyncio
async def test_success_accepts_a_stored_artifact_and_purges_checkpoints(session, store):
    await _running(session)
    with pytest.raises(InvalidException):
        await post_training.report_training_job(
            _report(state="succeeded", artifact="output/adapter"), session, Mock()
        )
    await _store_checkpoint(session, store, 2)
    await post_training.report_training_job(
        _report(checkpoint="checkpoints/checkpoint-2"), session, Mock()
    )
    artifact = await _store(
        session, store, "artifact", "output/adapter", {"artifact.zip": _zip()}
    )

    job = await post_training.report_training_job(
        _report(state="succeeded", artifact="output/adapter"), session, Mock()
    )

    assert job.state == "succeeded" and job.artifact == "output/adapter"
    assert [(row.id, row.kind) for row in await _rows(session)] == [
        (artifact.id, "artifact")
    ]
    assert list(store.objects) == [
        f"gpustack/post-training/jobs/1/outputs/{artifact.id}/artifact.zip"
    ]
    # Outputs of a finished attempt are sealed.
    with pytest.raises(ConflictException):
        await _store_checkpoint(session, store, 3)


@pytest.mark.asyncio
async def test_purge_failures_never_fail_a_report(session, store, monkeypatch, caplog):
    await _running(session)
    two = await _store_checkpoint(session, store, 2)
    await post_training.report_training_job(
        _report(checkpoint="checkpoints/checkpoint-2"), session, Mock()
    )
    await _store_checkpoint(session, store, 4)

    async def broken(key):
        raise outputs.ObjectStoreError("Object storage could not delete (503)")

    monkeypatch.setattr(store, "delete", broken)
    job = await post_training.report_training_job(
        _report(checkpoint="checkpoints/checkpoint-4"), session, Mock()
    )
    assert job.checkpoint == "checkpoints/checkpoint-4"
    # The row stays until its objects are really gone.
    assert two.id in [row.id for row in await _rows(session)]
    assert "Could not purge post-training output" in caplog.text


@pytest.mark.asyncio
async def test_reporting_a_checkpoint_preserves_a_newer_ready_checkpoint(
    session, store
):
    await _running(session)
    await _store_checkpoint(session, store, 2)
    newer = await _store_checkpoint(session, store, 4)

    await post_training.report_training_job(
        _report(checkpoint="checkpoints/checkpoint-2"), session, Mock()
    )
    job = await post_training.report_training_job(
        _report(checkpoint="checkpoints/checkpoint-4"), session, Mock()
    )

    assert job.checkpoint == "checkpoints/checkpoint-4"
    assert [row.id for row in await _rows(session)] == [newer.id]


@pytest.mark.asyncio
async def test_delayed_checkpoint_report_cannot_rewind_the_resume_point(
    session, store, monkeypatch
):
    await _running(session)
    await _store_checkpoint(session, store, 2)
    await _store_checkpoint(session, store, 4)
    with monkeypatch.context() as patch:
        patch.setattr(store, "delete", AsyncMock(side_effect=outputs.ObjectStoreError))
        await post_training.report_training_job(
            _report(checkpoint="checkpoints/checkpoint-4"), session, Mock()
        )
    job = await post_training.report_training_job(
        _report(checkpoint="checkpoints/checkpoint-2"), session, Mock()
    )

    assert job.checkpoint == "checkpoints/checkpoint-4"


# --- Claims and portability ------------------------------------------------------------


@pytest.mark.asyncio
async def test_claim_without_object_storage_keeps_local_checkpoints(session):
    await _running(session)
    job = await post_training.report_training_job(
        _report(checkpoint="checkpoints/checkpoint-2"), session, Mock()
    )
    assert job.checkpoint == "checkpoints/checkpoint-2"
    (claim,) = await _claims(session)
    assert claim.output_storage is None and claim.checkpoint_source is None
    assert await post_training.list_training_outputs(1, session, _context()) == []


@pytest.mark.asyncio
async def test_resumed_job_claims_a_presigned_checkpoint_on_any_worker(session, store):
    await _running(session)
    stored = await _store_checkpoint(session, store, 2)
    await post_training.report_training_job(
        _report(checkpoint="checkpoints/checkpoint-2"), session, Mock()
    )
    (claim,) = await _claims(session)
    assert claim.output_storage == "s3"
    assert claim.checkpoint_source.name == "checkpoints/checkpoint-2"
    await post_training.report_training_job(
        _report(state="failed", error="boom", error_category="executor"),
        session,
        Mock(),
    )

    job = await post_training.resume_training_job(1, session, _context())

    assert job.state == "queued" and job.worker_id is None
    # Resuming again is harmless.
    assert (await post_training.resume_training_job(1, session, _context())).id == 1
    (claim,) = await _claims(session, worker_id=10)
    source = claim.checkpoint_source
    assert claim.attempt == 2 and claim.worker_id == 10
    assert source.output_id == stored.id and source.step == 2
    assert source.manifest_sha256 == stored.manifest_sha256
    files = {item.path: item for item in source.files}
    assert set(files) == set(_checkpoint(2))
    first = files["input-manifest.json"].url
    assert first.startswith(f"https://{_FAKE_HOST}/gpustack/post-training/jobs/1/")
    # URLs are signed again for every claim and never stored.
    (renewed,) = await _claims(session, worker_id=10)
    again = {item.path: item.url for item in renewed.checkpoint_source.files}
    assert again["input-manifest.json"] != first
    job = await session.get(PostTrainingJob, 1)
    assert _FAKE_HOST not in str(job.model_dump())
    assert all(_FAKE_HOST not in str(row.model_dump()) for row in await _rows(session))


async def _oom(session):
    return await post_training.report_training_job(
        _report(state="failed", error="CUDA out of memory", error_category="oom"),
        session,
        Mock(),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("job_fields", "portable"),
    [
        ({}, True),
        ({"model_source": "modelscope"}, False),
        (
            {
                "recipe": "opd",
                "teacher_model_id": "owner/teacher",
                "teacher_model_source": "modelscope",
            },
            False,
        ),
        (
            {
                "recipe": "opd",
                "teacher_model_id": "owner/teacher",
                "teacher_model_source": "huggingface",
            },
            True,
        ),
    ],
)
async def test_oom_requeue_and_resume_follow_checkpoint_portability(
    session, store, job_fields, portable
):
    await _running(session, **job_fields)
    await _store_checkpoint(session, store, 2)
    await post_training.report_training_job(
        _report(checkpoint="checkpoints/checkpoint-2"), session, Mock()
    )

    requeued = await _oom(session)

    assert requeued.state == "queued"
    if portable:
        assert requeued.worker_id is None
        assert requeued.retry_note.endswith(
            "resumes from checkpoints/checkpoint-2 in shared storage"
        )
    else:
        assert requeued.worker_id == 9
        assert requeued.retry_note.endswith(
            "resumes from checkpoints/checkpoint-2 on the same worker"
        )

    claims = await _claims(session, worker_id=10)
    assert [claim.id for claim in claims] == ([1] if portable else [])
    if not portable:
        (claim,) = await _claims(session, worker_id=9)
    else:
        (claim,) = claims
    worker_id = claim.worker_id
    await post_training.report_training_job(
        _report(worker_id=worker_id, attempt=2, state="cancelled"), session, Mock()
    )
    job = await post_training.resume_training_job(1, session, _context())
    assert job.worker_id == (None if portable else worker_id)


@pytest.mark.asyncio
async def test_resume_without_a_worker_needs_a_stored_checkpoint(session, store):
    session.add(
        _job(
            state="failed",
            attempt=1,
            worker_id=None,
            checkpoint="checkpoints/checkpoint-2",
        )
    )
    await session.commit()
    with pytest.raises(ConflictException):
        await post_training.resume_training_job(1, session, _context())
    session.add(
        PostTrainingOutput(
            job_id=1,
            attempt=1,
            kind="checkpoint",
            name="checkpoints/checkpoint-2",
            step=2,
            state="ready",
            key_prefix="gpustack/post-training/jobs/1/outputs/1",
            files=[],
        )
    )
    await session.commit()
    job = await post_training.resume_training_job(1, session, _context())
    assert job.state == "queued" and job.worker_id is None


@pytest.mark.asyncio
async def test_no_larger_gpu_scope_is_the_cluster_for_a_stored_checkpoint(
    session, store, monkeypatch
):
    await _running(session)
    await _store_checkpoint(session, store, 2)
    await post_training.report_training_job(
        _report(checkpoint="checkpoints/checkpoint-2"), session, Mock()
    )
    monkeypatch.setattr(post_training, "_MAX_GPU_FLOOR_GIB", 10)
    failed = await _oom(session)
    assert failed.state == "failed"
    assert "no larger GPU in the cluster" in failed.error


# --- Artifact consumers ----------------------------------------------------------------


async def _succeeded(session, store, data=None) -> PostTrainingJob:
    await _running(session)
    data = _zip() if data is None else data
    await _store(session, store, "artifact", "output/adapter", {"artifact.zip": data})
    return await post_training.report_training_job(
        _report(state="succeeded", artifact="output/adapter"), session, Mock()
    )


@pytest.mark.asyncio
async def test_artifact_archive_is_cached_and_verified(session, store, data_dir):
    job = await _succeeded(session, store)
    path = data_dir / "post-training-artifacts" / "1" / "1.zip"
    sidecar = path.with_name("1.zip.sha256")

    assert await outputs.training_artifact_archive(session, job) == path
    assert path.read_bytes() == _zip()
    assert sidecar.read_text() == _sha(_zip())
    assert store.reads == 1
    await outputs.training_artifact_archive(session, job)
    assert store.reads == 1

    sidecar.write_text("0" * 64)
    await outputs.training_artifact_archive(session, job)
    assert store.reads == 2 and sidecar.read_text() == _sha(_zip())

    # A stored object that does not match its manifest is never cached.
    (key,) = store.objects
    path.unlink()
    store.put_bytes(key, bytes(reversed(_zip())))
    with pytest.raises(ConflictException) as raised:
        await outputs.training_artifact_archive(session, job)
    assert "checksum" in raised.value.message
    assert not path.exists()
    assert [item.name for item in path.parent.iterdir()] == ["1.zip.sha256"]


@pytest.mark.asyncio
async def test_artifact_archive_falls_back_to_the_uploaded_file(
    session, store, data_dir
):
    job = await _running(session)
    with pytest.raises(ConflictException) as raised:
        await outputs.training_artifact_archive(session, job)
    assert raised.value.message == "The current attempt's artifact archive is missing."
    path = data_dir / "post-training-artifacts" / "1" / "1.zip"
    path.parent.mkdir(parents=True)
    path.write_bytes(_zip())
    # A Worker that uploads to the server still reports success in S3 mode.
    job = await post_training.report_training_job(
        _report(state="succeeded", artifact="output/adapter"), session, Mock()
    )
    assert job.state == "succeeded"
    assert await outputs.training_artifact_archive(session, job) == path
    response = await post_training.download_training_artifact(1, session, _context())
    assert isinstance(response, FileResponse)


@pytest.mark.asyncio
async def test_artifact_download_redirects_to_a_presigned_url(session, store, caplog):
    caplog.set_level(logging.DEBUG)
    await _succeeded(session, store)

    response = await post_training.download_training_artifact(1, session, _context())

    assert isinstance(response, RedirectResponse)
    assert response.status_code == 307
    location = response.headers["location"]
    assert location.startswith(f"https://{_FAKE_HOST}/gpustack/post-training/jobs/1/")
    assert (
        "training-1-1.zip"
        in parse_qs(urlparse(location).query)["response-content-disposition"][0]
    )
    assert response.headers["cache-control"] == "private, no-store"
    assert _FAKE_HOST not in caplog.text


@pytest.mark.asyncio
async def test_unsucceeded_artifact_is_not_downloadable(session, store):
    await _running(session)
    with pytest.raises(NotFoundException):
        await post_training.download_training_artifact(1, session, _context())


# --- Listing -------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_outputs_list_newest_first_with_current_markers(session, store):
    await _running(session)
    two = await _store_checkpoint(session, store, 2)
    await post_training.report_training_job(
        _report(checkpoint="checkpoints/checkpoint-2"), session, Mock()
    )
    pending = await _register(
        session, "checkpoint", "checkpoints/checkpoint-4", _checkpoint(4), step=4
    )
    artifact = await _store(
        session, store, "artifact", "output/adapter", {"artifact.zip": _zip()}
    )

    listed = await post_training.list_training_outputs(1, session, _context())

    assert [item.id for item in listed] == [artifact.id, pending.id, two.id]
    assert [item.current for item in listed] == [False, False, True]
    assert listed[1].state == "uploading" and listed[1].manifest_sha256 is None
    assert listed[2].file_count == 4 and listed[2].storage == "s3"

    await post_training.report_training_job(
        _report(state="succeeded", artifact="output/adapter"), session, Mock()
    )
    listed = await post_training.list_training_outputs(1, session, _context())
    assert [(item.kind, item.current) for item in listed] == [("artifact", True)]


@pytest.mark.asyncio
async def test_outputs_of_hidden_jobs_are_not_listed(session, store):
    session.add(_job(owner_principal_id=5))
    await session.commit()
    with pytest.raises(NotFoundException):
        await post_training.list_training_outputs(1, session, _context())
