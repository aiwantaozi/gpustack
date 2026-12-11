"""Post-training checkpoints and artifacts kept in S3-compatible storage.

Workers upload outputs straight to the object store through presigned URLs
and register each one with a per-file manifest. A checkpoint row that is
``ready`` lets any Worker of the cluster resume the job; an artifact row is
the source of truth for the trained adapter, and the server's data directory
only caches it.

Presigned URLs are credentials: they are returned to the Worker that asked
for them and are never logged or stored.
"""

import hashlib
import json
import logging
import math
import os
import re
from contextlib import aclosing
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from tempfile import NamedTemporaryFile
from typing import Iterable, Optional

from sqlmodel import col, select
from sqlmodel.ext.asyncio.session import AsyncSession
from starlette.concurrency import run_in_threadpool

from gpustack.api.exceptions import (
    ConflictException,
    InvalidException,
    NotFoundException,
    PayloadTooLargeException,
    ServiceUnavailableException,
)
from gpustack.config.config import get_global_config
from gpustack.schemas.post_training import (
    OUTPUT_MAX_PARTS,
    PostTrainingCheckpointSource,
    PostTrainingJob,
    PostTrainingOutput,
    PostTrainingOutputComplete,
    PostTrainingOutputPublic,
    PostTrainingOutputRegister,
    PostTrainingOutputUploads,
)
from gpustack.server.object_store import ObjectStore, ObjectStoreError, get_object_store
from gpustack.server.post_training_dataset_store import presign_expiry_seconds

logger = logging.getLogger(__name__)

OUTPUT_UPLOAD_EXPIRES_SECONDS = 6 * 3600
ARTIFACT_FILE = "artifact.zip"
ARTIFACT_MAX_BYTES = 256 * 1024**2
INPUT_MANIFEST = "input-manifest.json"
MISSING_ARCHIVE_ERROR = "The current attempt's artifact archive is missing."
MANIFEST_MISMATCH_ERROR = "Uploaded output does not match its manifest"
NOT_CONFIGURED_ERROR = "Output storage is not configured"

_MIB = 1024**2
_DEFAULT_MULTIPART_THRESHOLD = 512 * _MIB
_DEFAULT_PART_BYTES = 128 * _MIB
# S3 rejects parts below 5 MiB except the last one.
_MIN_PART_BYTES = 5 * _MIB
_CHECKPOINT_NAME = re.compile(r"^checkpoints/checkpoint-([1-9][0-9]{0,9})$")
_CHUNK_BYTES = 1024 * 1024


def _env_bytes(name: str, default: int) -> int:
    try:
        value = int(os.getenv(name, "") or default)
    except ValueError:
        return default
    return value if value > 0 else default


def multipart_threshold_bytes() -> int:
    """Files larger than this upload in parts instead of one presigned PUT."""
    return _env_bytes(
        "GPUSTACK_POST_TRAINING_MULTIPART_THRESHOLD_BYTES",
        _DEFAULT_MULTIPART_THRESHOLD,
    )


def multipart_part_bytes() -> int:
    """Size of each multipart part, at least the 5 MiB S3 minimum."""
    value = _env_bytes(
        "GPUSTACK_POST_TRAINING_MULTIPART_PART_BYTES", _DEFAULT_PART_BYTES
    )
    if "PYTEST_CURRENT_TEST" in os.environ:
        return value
    return max(value, _MIN_PART_BYTES)


def output_max_bytes() -> int:
    config = get_global_config()
    return getattr(config, "post_training_output_max_bytes", None) or 512 * 1024**3


def artifact_archive_path(job: PostTrainingJob) -> Path:
    """Server-side archive of the job's current attempt (upload or cache)."""
    root = Path(get_global_config().data_dir) / "post-training-artifacts"
    return root / str(job.id) / f"{job.attempt}.zip"


def object_key(output: PostTrainingOutput, path: str) -> str:
    return f"{output.key_prefix}/{path}"


def manifest_sha256(files: Iterable[dict]) -> str:
    """Hash the canonical JSON of a manifest sorted by path."""
    ordered = sorted(
        (
            {
                "path": item["path"],
                "sha256": item["sha256"],
                "size_bytes": item["size_bytes"],
            }
            for item in files
        ),
        key=lambda item: item["path"],
    )
    text = json.dumps(ordered, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def require_store() -> ObjectStore:
    store = get_object_store()
    if store is None:
        raise ConflictException(message=NOT_CONFIGURED_ERROR)
    return store


# --- Validation ------------------------------------------------------------------


def _normalized_path(path: str) -> str:
    posix = PurePosixPath(path)
    if (
        "\\" in path
        or "\0" in path
        or posix.is_absolute()
        or ".." in posix.parts
        or posix.as_posix() != path
        or path in ("", ".")
    ):
        raise InvalidException(
            message=f"Output file path {path!r} must be a normalized relative path"
        )
    return path


def _check_checkpoint(name: str, step: Optional[int], paths: set[str]) -> None:
    match = _CHECKPOINT_NAME.fullmatch(name)
    if match is None or step is None or int(match.group(1)) != step:
        raise InvalidException(
            message="A checkpoint is named checkpoints/checkpoint-<step> with "
            "its step"
        )
    outside = [
        path
        for path in paths
        if path != INPUT_MANIFEST and not path.startswith(f"{name}/")
    ]
    if outside:
        raise InvalidException(
            message=f"Checkpoint file {sorted(outside)[0]!r} is outside {name}"
        )
    for required in (f"{name}/.complete", f"{name}/trainer_state.json"):
        if required not in paths:
            raise InvalidException(
                message=f"A committed checkpoint must include {required}"
            )


def validate_output(payload: PostTrainingOutputRegister) -> list[dict]:
    """Check a registered manifest and return its files as plain dicts.

    Raises:
        InvalidException: The manifest breaks a path or kind rule.
        PayloadTooLargeException: The output is larger than the configured limit.
    """
    paths = [_normalized_path(item.path) for item in payload.files]
    if len(set(paths)) != len(paths):
        raise InvalidException(message="Output file paths must be unique")
    if payload.kind == "checkpoint":
        _check_checkpoint(payload.name, payload.step, set(paths))
    else:
        _normalized_path(payload.name)
        if paths != [ARTIFACT_FILE]:
            raise InvalidException(
                message=f"An artifact is uploaded as a single {ARTIFACT_FILE}"
            )
        if payload.files[0].size_bytes > ARTIFACT_MAX_BYTES:
            raise PayloadTooLargeException(
                message="Training artifact exceeds the 256 MiB limit"
            )
    total = sum(item.size_bytes for item in payload.files)
    if total > output_max_bytes():
        raise PayloadTooLargeException(
            message=f"Training output exceeds the {output_max_bytes()} byte limit"
        )
    return [item.model_dump() for item in payload.files]


def check_upload_state(job: PostTrainingJob, kind: str) -> None:
    """An artifact needs a running attempt; a checkpoint may finish cancelling."""
    allowed = ("claimed", "running", "cancelling")
    if kind == "artifact":
        allowed = ("claimed", "running")
    if job.state not in allowed:
        raise ConflictException(
            message="The training attempt no longer accepts outputs"
        )


# --- Purging -----------------------------------------------------------------------


async def purge_outputs(
    session: AsyncSession, store: ObjectStore, rows: Iterable[PostTrainingOutput]
) -> int:
    """Abort uploads, delete objects and drop the rows whose objects are gone.

    A failure is logged without URLs and leaves that row for a later purge.

    Returns:
        The number of rows removed from the session.
    """
    removed = 0
    for row in rows:
        try:
            for path, upload_id in (row.multipart or {}).items():
                await store.abort_multipart(object_key(row, path), upload_id)
            for item in row.files or []:
                await store.delete(object_key(row, item["path"]))
        except ObjectStoreError as error:
            logger.warning(
                "Could not purge post-training output %s of job %s: %s",
                row.id,
                row.job_id,
                error,
            )
            continue
        except Exception as error:  # noqa: BLE001 - purging is best effort
            logger.warning(
                "Could not purge post-training output %s of job %s: %s",
                row.id,
                row.job_id,
                type(error).__name__,
            )
            continue
        await session.delete(row)
        removed += 1
    return removed


async def _rows(session: AsyncSession, *conditions) -> list[PostTrainingOutput]:
    statement = (
        select(PostTrainingOutput)
        .where(*conditions)
        .order_by(col(PostTrainingOutput.id).desc())
    )
    return list((await session.exec(statement)).all())


async def purge_checkpoints(
    session: AsyncSession,
    job: PostTrainingJob,
    *,
    keep: Optional[PostTrainingOutput] = None,
) -> int:
    """Drop the job's stored checkpoints, keeping ``keep`` and newer uploads.

    Without ``keep`` every checkpoint row goes (the job succeeded). Otherwise,
    a newer checkpoint may have finished while the Worker reported an older one.
    """
    store = get_object_store()
    if store is None:
        return 0
    rows = await _rows(
        session,
        PostTrainingOutput.job_id == job.id,
        PostTrainingOutput.kind == "checkpoint",
    )
    if keep is not None:
        rows = [
            row for row in rows if (row.step or 0, row.id) < (keep.step or 0, keep.id)
        ]
    return await purge_outputs(session, store, rows)


# --- Worker uploads ------------------------------------------------------------------


async def _abort_started(store: ObjectStore, started: list[tuple[str, str]]) -> None:
    for key, upload_id in started:
        try:
            await store.abort_multipart(key, upload_id)
        except Exception as error:  # noqa: BLE001 - the register already failed
            logger.warning(
                "Could not abort a post-training multipart upload: %s",
                type(error).__name__,
            )


async def _upload_plan(
    store: ObjectStore, output: PostTrainingOutput, files: list[dict]
) -> tuple[list[dict], dict]:
    threshold = multipart_threshold_bytes()
    part_bytes = multipart_part_bytes()
    uploads, multipart, started = [], {}, []
    try:
        for item in files:
            key = object_key(output, item["path"])
            size = item["size_bytes"]
            if size <= threshold:
                uploads.append(
                    {
                        "path": item["path"],
                        "method": "PUT",
                        "url": store.presign_put(key, OUTPUT_UPLOAD_EXPIRES_SECONDS),
                    }
                )
                continue
            part_size = max(part_bytes, math.ceil(size / OUTPUT_MAX_PARTS))
            upload_id = await store.create_multipart(key)
            started.append((key, upload_id))
            multipart[item["path"]] = upload_id
            uploads.append(
                {
                    "path": item["path"],
                    "method": "MULTIPART",
                    "part_size": part_size,
                    "parts": [
                        {
                            "number": number,
                            "url": store.presign_part(
                                key, upload_id, number, OUTPUT_UPLOAD_EXPIRES_SECONDS
                            ),
                        }
                        for number in range(1, math.ceil(size / part_size) + 1)
                    ],
                }
            )
    except ObjectStoreError as error:
        await _abort_started(store, started)
        raise ServiceUnavailableException(message=str(error)) from None
    except BaseException:
        await _abort_started(store, started)
        raise
    return uploads, multipart


async def register_output(
    session: AsyncSession, job: PostTrainingJob, payload: PostTrainingOutputRegister
) -> PostTrainingOutputUploads:
    """Create an uploading output row and presign its uploads.

    The caller holds the job row lock and has checked the assignment. Older
    unfinished uploads of the same output are purged before registration.
    """
    store = require_store()
    check_upload_state(job, payload.kind)
    files = validate_output(payload)
    stale = (
        PostTrainingOutput.attempt == payload.attempt
        if payload.kind == "artifact"
        else PostTrainingOutput.name == payload.name
    )
    await purge_outputs(
        session,
        store,
        await _rows(
            session,
            PostTrainingOutput.job_id == job.id,
            PostTrainingOutput.kind == payload.kind,
            PostTrainingOutput.state == "uploading",
            stale,
        ),
    )
    output = PostTrainingOutput(
        job_id=job.id,
        attempt=payload.attempt,
        worker_id=payload.worker_id,
        kind=payload.kind,
        name=payload.name,
        step=payload.step if payload.kind == "checkpoint" else None,
        state="uploading",
        storage="s3",
        files=files,
        size_bytes=sum(item["size_bytes"] for item in files),
    )
    session.add(output)
    await session.flush()
    output.key_prefix = f"{store.prefix}/jobs/{job.id}/outputs/{output.id}"
    uploads, multipart = await _upload_plan(store, output, files)
    output.multipart = multipart or None
    session.add(output)
    await session.commit()
    return PostTrainingOutputUploads.model_validate(
        {"id": output.id, "uploads": uploads}
    )


async def _complete_parts(
    store: ObjectStore, output: PostTrainingOutput, etags: dict[str, list[str]]
) -> bool:
    complete = True
    for path, upload_id in (output.multipart or {}).items():
        tags = etags.get(path)
        if not tags:
            complete = False
            continue
        try:
            await store.complete_multipart(object_key(output, path), upload_id, tags)
        except ObjectStoreError as error:
            # A retried completion finds the upload already finished; the size
            # check below decides whether the object is there.
            logger.info(
                "Multipart completion of post-training output %s: %s",
                output.id,
                error,
            )
    return complete


async def _matches_manifest(store: ObjectStore, output: PostTrainingOutput) -> bool:
    for item in output.files or []:
        try:
            size = await store.head(object_key(output, item["path"]))
        except ObjectStoreError as error:
            raise ServiceUnavailableException(message=str(error)) from None
        if size != item["size_bytes"]:
            return False
    return True


async def complete_output(
    session: AsyncSession,
    job: PostTrainingJob,
    output_id: int,
    payload: PostTrainingOutputComplete,
) -> PostTrainingOutputPublic:
    """Finish multipart uploads, verify every object and mark the output ready.

    The caller holds the job row lock and has checked the assignment. A row
    that is already ready is returned unchanged.
    """
    store = require_store()
    output = await session.get(PostTrainingOutput, output_id)
    if output is None or output.job_id != job.id or output.attempt != payload.attempt:
        raise NotFoundException(message="Training output not found")
    if output.state == "ready":
        return output_public(output, job)
    check_upload_state(job, output.kind)
    etags = {item.path: item.etags for item in payload.parts}
    complete = await _complete_parts(store, output, etags)
    if not complete or not await _matches_manifest(store, output):
        raise InvalidException(message=MANIFEST_MISMATCH_ERROR)
    output.state = "ready"
    output.completed_at = datetime.now(timezone.utc)
    output.manifest_sha256 = manifest_sha256(output.files)
    output.multipart = None
    session.add(output)
    await session.commit()
    await session.refresh(output)
    public = output_public(output, job)
    if output.kind == "artifact":
        # Keep the previous ready artifact until its replacement is durable.
        superseded = await _rows(
            session,
            PostTrainingOutput.job_id == output.job_id,
            PostTrainingOutput.attempt == output.attempt,
            PostTrainingOutput.kind == "artifact",
            PostTrainingOutput.id < output.id,
        )
        if await purge_outputs(session, store, superseded):
            await session.commit()
    return public


# --- Checkpoints -------------------------------------------------------------------


async def ready_checkpoint(
    session: AsyncSession, job: PostTrainingJob, name: Optional[str] = None
) -> Optional[PostTrainingOutput]:
    """The newest ready checkpoint row named ``name`` (default job.checkpoint)."""
    name = job.checkpoint if name is None else name
    if not name or get_object_store() is None:
        return None
    rows = await _rows(
        session,
        PostTrainingOutput.job_id == job.id,
        PostTrainingOutput.kind == "checkpoint",
        PostTrainingOutput.state == "ready",
        PostTrainingOutput.name == name,
    )
    return rows[0] if rows else None


async def checkpoint_portable(session: AsyncSession, job: PostTrainingJob) -> bool:
    """Whether any Worker can resume the job from its stored checkpoint.

    The runner keeps ModelScope snapshots in the job's local output directory,
    so jobs that download from ModelScope stay on the Worker that holds them.
    """
    if get_object_store() is None or not job.checkpoint:
        return False
    if job.model_source == "modelscope":
        return False
    if job.recipe == "opd" and job.teacher_model_source == "modelscope":
        return False
    return await ready_checkpoint(session, job) is not None


async def accept_reported_checkpoint(
    session: AsyncSession, job: PostTrainingJob, name: str
) -> Optional[PostTrainingOutput]:
    """Move ``job.checkpoint`` to a reported checkpoint that is stored and ready.

    A name without a ready row is ignored so the job never points at a
    checkpoint that another Worker could not download.

    Returns:
        The accepted row when ``job.checkpoint`` changed, else ``None``.
    """
    current = _CHECKPOINT_NAME.fullmatch(job.checkpoint or "")
    row = await ready_checkpoint(session, job, name)
    if row is None or row.step is None or (current and row.step <= int(current[1])):
        return None
    job.checkpoint = name
    return row


async def checkpoint_source(
    session: AsyncSession, job: PostTrainingJob
) -> Optional[dict]:
    """Presign downloads of the checkpoint the next attempt resumes from."""
    store = get_object_store()
    row = await ready_checkpoint(session, job)
    if store is None or row is None:
        return None
    expires = presign_expiry_seconds()
    return PostTrainingCheckpointSource(
        output_id=row.id,
        name=row.name,
        step=row.step,
        manifest_sha256=row.manifest_sha256,
        files=[
            {**item, "url": store.presign_get(object_key(row, item["path"]), expires)}
            for item in row.files
        ],
    ).model_dump()


# --- Artifacts ---------------------------------------------------------------------


async def ready_artifact(
    session: AsyncSession, job: PostTrainingJob
) -> Optional[PostTrainingOutput]:
    """The newest ready artifact row of the job's current attempt."""
    if get_object_store() is None or job.attempt < 1:
        return None
    rows = await _rows(
        session,
        PostTrainingOutput.job_id == job.id,
        PostTrainingOutput.kind == "artifact",
        PostTrainingOutput.state == "ready",
        PostTrainingOutput.attempt == job.attempt,
    )
    return rows[0] if rows else None


def _sidecar(path: Path) -> Path:
    return path.with_name(path.name + ".sha256")


def _cached(path: Path, item: dict) -> bool:
    try:
        if path.is_symlink() or not path.is_file():
            return False
        if path.stat().st_size != item["size_bytes"]:
            return False
        return _sidecar(path).read_text(encoding="utf-8").strip() == item["sha256"]
    except OSError:
        return False


def _replace_text(path: Path, text: str) -> None:
    with NamedTemporaryFile("w", dir=path.parent, delete=False) as stream:
        staged = Path(stream.name)
        try:
            stream.write(text)
            stream.flush()
            staged.replace(path)
        finally:
            staged.unlink(missing_ok=True)


def _promote(temporary: Path, path: Path, digest: str) -> None:
    _sidecar(path).unlink(missing_ok=True)
    temporary.replace(path)
    _replace_text(_sidecar(path), digest)


async def _download(store: ObjectStore, key: str, item: dict, path: Path) -> None:
    await run_in_threadpool(path.parent.mkdir, mode=0o700, parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            digest, size = hashlib.sha256(), 0
            try:
                async with aclosing(store.open_stream(key)) as chunks:
                    async for chunk in chunks:
                        size += len(chunk)
                        if size > item["size_bytes"]:
                            break
                        digest.update(chunk)
                        await run_in_threadpool(stream.write, chunk)
            except ObjectStoreError as error:
                raise ServiceUnavailableException(message=str(error)) from None
            stream.flush()
            if size != item["size_bytes"] or digest.hexdigest() != item["sha256"]:
                raise ConflictException(
                    message="The stored training artifact failed its checksum."
                )
            stream.close()
            await run_in_threadpool(_promote, temporary, path, item["sha256"])
        finally:
            temporary.unlink(missing_ok=True)


async def training_artifact_archive(
    session: AsyncSession, job: PostTrainingJob
) -> Path:
    """Return a local, verified archive of the job's current attempt.

    A ready artifact row is downloaded once into the server data directory
    and reused while its sha256 sidecar matches; without a row the archive a
    Worker uploaded to the server is used.

    Raises:
        ConflictException: No archive exists, or the stored one is corrupt.
    """
    path = artifact_archive_path(job)
    store = get_object_store()
    row = await ready_artifact(session, job) if store is not None else None
    if row is None:
        if await run_in_threadpool(lambda: path.is_symlink() or not path.is_file()):
            raise ConflictException(message=MISSING_ARCHIVE_ERROR)
        return path
    item = row.files[0]
    if not await run_in_threadpool(_cached, path, item):
        await _download(store, object_key(row, item["path"]), item, path)
    return path


def artifact_download_url(job: PostTrainingJob, row: PostTrainingOutput) -> str:
    store = require_store()
    item = row.files[0]
    return store.presign_get(
        object_key(row, item["path"]),
        presign_expiry_seconds(),
        filename=f"training-{job.id}-{job.attempt}.zip",
    )


# --- Listing ----------------------------------------------------------------------


def output_public(
    output: PostTrainingOutput, job: PostTrainingJob
) -> PostTrainingOutputPublic:
    if output.kind == "checkpoint":
        current = output.state == "ready" and output.name == job.checkpoint
    else:
        current = (
            output.state == "ready"
            and output.attempt == job.attempt
            and job.state == "succeeded"
        )
    return PostTrainingOutputPublic(
        id=output.id,
        attempt=output.attempt,
        kind=output.kind,
        name=output.name,
        step=output.step,
        state=output.state,
        storage="s3",
        size_bytes=output.size_bytes,
        file_count=len(output.files or []),
        manifest_sha256=output.manifest_sha256,
        current=current,
        created_at=output.created_at,
        completed_at=output.completed_at,
    )


async def list_outputs(
    session: AsyncSession, job: PostTrainingJob
) -> list[PostTrainingOutputPublic]:
    if get_object_store() is None:
        return []
    rows = await _rows(session, PostTrainingOutput.job_id == job.id)
    publics = [output_public(row, job) for row in rows]
    # A failed purge can leave older rows for the current checkpoint or artifact.
    seen = set()
    for public in publics:
        if public.current:
            public.current = public.kind not in seen
            seen.add(public.kind)
    return publics
