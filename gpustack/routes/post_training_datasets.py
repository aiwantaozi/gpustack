"""Versioned post-training datasets stored in S3-compatible object storage."""

import asyncio
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated, Optional

from fastapi import APIRouter, Depends, Query, Request
from fastapi.responses import Response, StreamingResponse
from pydantic import TypeAdapter, ValidationError
from python_multipart.multipart import MultipartParser, parse_options_header
from sqlmodel import col, select

from gpustack.api.exceptions import (
    ConflictException,
    HTTPException,
    InvalidException,
    NotFoundException,
    PayloadTooLargeException,
)
from gpustack.config.config import get_global_config
from gpustack.routes.post_training import (
    _require_enabled,
    _require_user,
    _saved,
    _visible_training_dataset,
    require_active_training_dataset,
)
from gpustack.schemas.post_training import (
    SPLIT_COLUMNS,
    DatasetSource,
    DatasetSplit,
    DatasetVersionPreview,
    DatasetVersionSplit,
    PostTrainingDataset,
    PostTrainingDatasetPublic,
    PostTrainingDatasetVersion,
    PostTrainingDatasetVersionPublic,
    PostTrainingJob,
    PostTrainingStorage,
)
from gpustack.server.deps import SessionDep, TenantContextDep
from gpustack.server.object_store import get_object_store
from gpustack.server.post_training_dataset_store import (
    INLINE_DATASET_BYTES,
    dataset_public,
    inline_view,
    read_rows,
    require_ready,
    split_bytes,
    version_by_number,
    version_public,
    version_view,
)
from gpustack.server.post_training_dataset_versions import (
    ACTIVE_JOB_STATES,
    add_version,
    apply_latest,
    assert_unreferenced,
    delete_objects,
    ingest_upload,
    keys_still_used,
    make_upload_dir,
    remove_upload_dir,
    store_ingested,
    upload_error_response,
    version_keys,
)

logger = logging.getLogger(__name__)

router = APIRouter(dependencies=[Depends(_require_enabled), Depends(_require_user)])

_FILE_FIELDS = ("train", "validation", "evaluation")
_TEXT_FIELDS = {"name": 1024, "sources": 256 * 1024}
_FORM_OVERHEAD_BYTES = 1024**2
_SOURCES = TypeAdapter(dict[DatasetSplit, DatasetSource])


def _max_bytes() -> int:
    return get_global_config().post_training_dataset_max_bytes


def _require_object_storage() -> None:
    if get_object_store() is None:
        raise ConflictException(
            message="Dataset file uploads need S3-compatible object storage; "
            "configure --post-training-s3-endpoint"
        )


@router.get("/storage", response_model=PostTrainingStorage)
async def get_training_storage():
    """Report where datasets are stored, without any endpoint or credential."""
    if get_object_store() is None:
        return PostTrainingStorage(backend="inline", max_bytes=INLINE_DATASET_BYTES)
    return PostTrainingStorage(backend="s3", max_bytes=_max_bytes())


# --- Streaming multipart -------------------------------------------------------


class _DatasetForm:
    """Stream a multipart body to files without buffering an upload in memory."""

    def __init__(self, work_dir: Path, max_bytes: int):
        self.work_dir = work_dir
        self.max_bytes = max_bytes
        self.fields: dict[str, str] = {}
        self.files: dict[str, Path] = {}
        self._header_field = b""
        self._header_value = b""
        self._headers: dict[bytes, bytes] = {}
        self._name: Optional[str] = None
        self._stream = None
        self._text = bytearray()
        self._size = 0

    def callbacks(self) -> dict:
        return {
            "on_part_begin": self._part_begin,
            "on_header_field": self._on_header_field,
            "on_header_value": self._on_header_value,
            "on_header_end": self._header_end,
            "on_headers_finished": self._headers_finished,
            "on_part_data": self._part_data,
            "on_part_end": self._part_end,
        }

    def _part_begin(self) -> None:
        self._headers = {}
        self._name = None
        self._text = bytearray()
        self._size = 0

    def _on_header_field(self, data: bytes, start: int, end: int) -> None:
        self._header_field += data[start:end]

    def _on_header_value(self, data: bytes, start: int, end: int) -> None:
        self._header_value += data[start:end]

    def _header_end(self) -> None:
        self._headers[self._header_field.lower()] = self._header_value
        self._header_field = b""
        self._header_value = b""

    def _headers_finished(self) -> None:
        _, options = parse_options_header(
            self._headers.get(b"content-disposition", b"")
        )
        name = options.get(b"name", b"").decode("utf-8", "replace")
        if name in self.fields or name in self.files:
            raise InvalidException(message=f"The form field {name} is repeated")
        is_file = b"filename" in options
        if name in _FILE_FIELDS and is_file:
            path = self.work_dir / f"upload-{name}.jsonl"
            self._stream = path.open("wb")
            self.files[name] = path
        elif name in _TEXT_FIELDS and not is_file:
            self._stream = None
        else:
            raise InvalidException(message=f"Unexpected form field {name or '?'}")
        self._name = name

    def _part_data(self, data: bytes, start: int, end: int) -> None:
        self._size += end - start
        if self._stream is not None:
            if self._size > self.max_bytes:
                raise PayloadTooLargeException(
                    message=f"The {self._name} split exceeds the "
                    f"{self.max_bytes}-byte upload limit"
                )
            self._stream.write(data[start:end])
        else:
            if self._size > _TEXT_FIELDS[self._name]:
                raise PayloadTooLargeException(
                    message=f"The form field {self._name} is too large"
                )
            self._text += data[start:end]

    def _part_end(self) -> None:
        if self._stream is not None:
            self._stream.close()
            self._stream = None
        elif self._name is not None:
            try:
                self.fields[self._name] = self._text.decode("utf-8")
            except UnicodeDecodeError:
                raise InvalidException(
                    message=f"The form field {self._name} is not valid UTF-8"
                ) from None

    def close(self) -> None:
        if self._stream is not None:
            self._stream.close()
            self._stream = None


async def _receive_form(request: Request, work_dir: Path) -> _DatasetForm:
    max_bytes = _max_bytes()
    content_type, options = parse_options_header(
        request.headers.get("content-type", "")
    )
    boundary = options.get(b"boundary")
    if content_type != b"multipart/form-data" or not boundary:
        raise InvalidException(message="Upload the dataset as multipart/form-data")
    declared = request.headers.get("content-length")
    if declared and declared.isdecimal():
        if int(declared) > len(_FILE_FIELDS) * max_bytes + _FORM_OVERHEAD_BYTES:
            raise PayloadTooLargeException(
                message=f"Each dataset split is limited to {max_bytes} bytes"
            )
    form = _DatasetForm(work_dir, max_bytes)
    parser = MultipartParser(boundary, form.callbacks())
    try:
        async for chunk in request.stream():
            # File writes happen inside the parser's callbacks.
            await asyncio.to_thread(parser.write, chunk)
        parser.finalize()
    finally:
        form.close()
    if "train" not in form.files:
        raise InvalidException(message="Upload a train split file")
    return form


def _sources(form: _DatasetForm) -> Optional[dict]:
    text = form.fields.get("sources", "").strip()
    if not text:
        return None
    try:
        raw = json.loads(text)
        if isinstance(raw, dict):
            # Accept version split names as well as the inline column names.
            raw = {SPLIT_COLUMNS.get(key, key): value for key, value in raw.items()}
        sources = _SOURCES.validate_python(raw)
    except (ValueError, ValidationError):
        raise InvalidException(message="sources must map splits to dataset sources")
    present = {SPLIT_COLUMNS[split] for split in form.files}
    if any(split not in present for split in sources):
        raise InvalidException(
            message="A dataset source must belong to an uploaded split"
        )
    return {
        split: source.model_dump(mode="json") for split, source in sources.items()
    } or None


async def _uploaded_form(request: Request):
    """Receive and validate the form; returns ``(form, work_dir)``."""
    work_dir = await asyncio.to_thread(make_upload_dir)
    try:
        form = await _receive_form(request, work_dir)
    except BaseException:
        await remove_upload_dir(work_dir)
        raise
    return form, work_dir


@router.post(
    "/datasets/upload", response_model=PostTrainingDatasetPublic, status_code=201
)
async def upload_training_dataset(
    request: Request, session: SessionDep, ctx: TenantContextDep
):
    """Create a dataset and its version 1 from uploaded JSONL files."""
    try:
        return await _upload_training_dataset(request, session, ctx)
    except HTTPException as error:
        response = upload_error_response(error)
        if response is None:
            raise
        return response


async def _upload_training_dataset(
    request: Request, session: SessionDep, ctx: TenantContextDep
):
    _require_object_storage()
    form, work_dir = await _uploaded_form(request)
    try:
        name = form.fields.get("name", "").strip()
        if not name or len(name) > 120:
            raise InvalidException(message="Dataset name must be 1 to 120 characters")
        sources = _sources(form)
        result = await ingest_upload(form.files, work_dir)
        dataset = PostTrainingDataset(
            name=name,
            owner_principal_id=ctx.current_principal_id,
            row_count=0,
            validation_row_count=0,
            evaluation_row_count=0,
            rows=[],
            validation_rows=[],
            evaluation_rows=[],
        )
        session.add(dataset)
        await session.flush()
        splits = await store_ingested(dataset.id, result)
        version = await add_version(
            session,
            dataset,
            splits,
            result.facts,
            source=sources,
            created_by=ctx.current_principal_id,
        )
        await _saved(session, dataset)
        await session.refresh(version)
        return dataset_public(dataset, version)
    finally:
        await remove_upload_dir(work_dir)


@router.post(
    "/datasets/{dataset_id}/versions",
    response_model=PostTrainingDatasetVersionPublic,
    status_code=201,
)
async def upload_training_dataset_version(
    dataset_id: int, request: Request, session: SessionDep, ctx: TenantContextDep
):
    """Add a version to a dataset from uploaded JSONL files."""
    try:
        return await _upload_training_dataset_version(dataset_id, request, session, ctx)
    except HTTPException as error:
        response = upload_error_response(error)
        if response is None:
            raise
        return response


async def _upload_training_dataset_version(
    dataset_id: int, request: Request, session: SessionDep, ctx: TenantContextDep
):
    _require_object_storage()
    await require_active_training_dataset(session, ctx, dataset_id, lock=False)
    # Do not hold a transaction while the body streams in.
    await session.rollback()
    form, work_dir = await _uploaded_form(request)
    try:
        sources = _sources(form)
        result = await ingest_upload(form.files, work_dir)
        splits = await store_ingested(dataset_id, result)
        dataset = await require_active_training_dataset(session, ctx, dataset_id)
        version = await add_version(
            session,
            dataset,
            splits,
            result.facts,
            source=sources,
            created_by=ctx.current_principal_id,
        )
        await session.commit()
        await session.refresh(version)
        await session.refresh(dataset)
        return version_public(version_view(dataset, version), dataset.latest_version_id)
    finally:
        await remove_upload_dir(work_dir)


# --- Reading versions ----------------------------------------------------------


@router.get(
    "/datasets/{dataset_id}/versions",
    response_model=list[PostTrainingDatasetVersionPublic],
)
async def list_training_dataset_versions(
    dataset_id: int, session: SessionDep, ctx: TenantContextDep
):
    dataset = await _visible_training_dataset(session, ctx, dataset_id)
    counts = await _job_counts(session, dataset.id)
    if dataset.latest_version_id is None:
        return [_with_counts(version_public(inline_view(dataset), None), counts)]
    versions = (
        await session.exec(
            select(PostTrainingDatasetVersion)
            .where(PostTrainingDatasetVersion.dataset_id == dataset.id)
            .order_by(col(PostTrainingDatasetVersion.version).desc())
        )
    ).all()
    return [
        _with_counts(
            version_public(version_view(dataset, version), dataset.latest_version_id),
            counts,
        )
        for version in versions
    ]


async def _job_counts(session: SessionDep, dataset_id: int) -> dict:
    """Count jobs per dataset version id; ``None`` collects inline-row jobs."""
    counts: dict = {}
    for version_id, state in (
        await session.exec(
            select(PostTrainingJob.dataset_version_id, PostTrainingJob.state).where(
                PostTrainingJob.dataset_id == dataset_id
            )
        )
    ).all():
        total, active = counts.get(version_id, (0, 0))
        counts[version_id] = (total + 1, active + (state in ACTIVE_JOB_STATES))
    return counts


def _with_counts(
    public: PostTrainingDatasetVersionPublic, counts: dict
) -> PostTrainingDatasetVersionPublic:
    keys = {public.id}
    if public.storage == "inline":
        # Jobs created before versioning read the inline rows.
        keys.add(None)
    public.job_count = sum(counts.get(key, (0, 0))[0] for key in keys)
    public.active_job_count = sum(counts.get(key, (0, 0))[1] for key in keys)
    return public


@router.get(
    "/datasets/{dataset_id}/versions/{version}/preview",
    response_model=DatasetVersionPreview,
)
async def preview_training_dataset_version(
    dataset_id: int,
    version: int,
    session: SessionDep,
    ctx: TenantContextDep,
    split: DatasetVersionSplit = "train",
    offset: Annotated[int, Query(ge=0)] = 0,
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
):
    dataset = await _visible_training_dataset(session, ctx, dataset_id)
    view = await version_by_number(session, dataset, version)
    require_ready(view)
    await session.rollback()
    return DatasetVersionPreview(
        version=view.version,
        split=split,
        total=view.row_count(split),
        offset=offset,
        rows=await read_rows(view, split, offset=offset, limit=limit),
        source=(view.source or {}).get(SPLIT_COLUMNS[split]),
    )


def jsonl_response(chunks, filename: str) -> StreamingResponse:
    return StreamingResponse(
        chunks,
        media_type="application/x-ndjson",
        headers={
            "Content-Disposition": f'attachment; filename="{filename}"',
            "Cache-Control": "private, no-store",
        },
    )


@router.get(
    "/datasets/{dataset_id}/versions/{version}/download", response_class=Response
)
async def download_training_dataset_version(
    dataset_id: int,
    version: int,
    session: SessionDep,
    ctx: TenantContextDep,
    split: DatasetVersionSplit = "train",
):
    """Stream a split through the server; presigned URLs are never exposed."""
    dataset = await _visible_training_dataset(session, ctx, dataset_id)
    view = await version_by_number(session, dataset, version)
    require_ready(view)
    if not view.row_count(split):
        raise NotFoundException(message="Training dataset split is empty")
    await session.rollback()
    return jsonl_response(
        split_bytes(view, split),
        f"dataset-{dataset_id}-v{view.version}-{split}.jsonl",
    )


# --- Deleting ------------------------------------------------------------------


async def _delete_unused_objects(keys: set[str]) -> None:
    try:
        await delete_objects(get_object_store(), keys)
    except Exception as error:  # noqa: BLE001 - retried by deleting again
        logger.warning(
            "Could not delete %d dataset objects: %s", len(keys), type(error).__name__
        )


@router.delete(
    "/datasets/{dataset_id}/versions/{version}",
    response_model=PostTrainingDatasetVersionPublic,
)
async def delete_training_dataset_version(
    dataset_id: int, version: int, session: SessionDep, ctx: TenantContextDep
):
    """Delete one version's objects; finished jobs keep their reference."""
    dataset = await _visible_training_dataset(session, ctx, dataset_id, lock=True)
    if dataset.latest_version_id is None:
        raise ConflictException(
            message="A dataset keeps at least one version; delete the dataset instead"
        )
    row = (
        await session.exec(
            select(PostTrainingDatasetVersion)
            .where(
                PostTrainingDatasetVersion.dataset_id == dataset.id,
                PostTrainingDatasetVersion.version == version,
            )
            .with_for_update()
        )
    ).first()
    if row is None:
        raise NotFoundException(message="Training dataset version not found")
    if row.state == "ready":
        others = (
            await session.exec(
                select(PostTrainingDatasetVersion)
                .where(
                    PostTrainingDatasetVersion.dataset_id == dataset.id,
                    PostTrainingDatasetVersion.state == "ready",
                    PostTrainingDatasetVersion.id != row.id,
                )
                .order_by(col(PostTrainingDatasetVersion.version).desc())
            )
        ).all()
        if not others:
            raise ConflictException(
                message="A dataset keeps at least one version; delete the dataset "
                "instead"
            )
        await assert_unreferenced(session, dataset.id, row)
        row.state = "deleted"
        session.add(row)
        if dataset.latest_version_id == row.id:
            apply_latest(dataset, others[0])
            session.add(dataset)
    keys = version_keys(row) - await keys_still_used(session, dataset.id, {row.id})
    await session.commit()
    await session.refresh(row)
    await session.refresh(dataset)
    public = version_public(version_view(dataset, row), dataset.latest_version_id)
    await _delete_unused_objects(keys)
    return public


@router.delete("/datasets/{dataset_id}", status_code=204, response_class=Response)
async def delete_training_dataset(
    dataset_id: int, session: SessionDep, ctx: TenantContextDep
):
    """Delete a dataset with every version once nothing active uses it."""
    dataset = await _visible_training_dataset(session, ctx, dataset_id, lock=True)
    await assert_unreferenced(session, dataset.id, None)
    keys: set[str] = set()
    if dataset.latest_version_id is not None:
        versions = (
            await session.exec(
                select(PostTrainingDatasetVersion)
                .where(PostTrainingDatasetVersion.dataset_id == dataset.id)
                .with_for_update()
            )
        ).all()
        for version in versions:
            keys |= version_keys(version)
            version.state = "deleted"
            session.add(version)
    dataset.deleted_at = datetime.now(timezone.utc)
    session.add(dataset)
    await session.commit()
    await _delete_unused_objects(keys)
    return Response(status_code=204)
