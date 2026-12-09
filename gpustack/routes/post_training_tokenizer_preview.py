import os
from datetime import datetime, timedelta, timezone

from fastapi import APIRouter, Depends
from sqlalchemy import delete, update
from sqlmodel import col, select

from gpustack.api.exceptions import (
    ConflictException,
    InvalidException,
    NotFoundException,
)
from gpustack.api.tenant import assert_resource_visible
from gpustack.routes.post_training import (
    _require_enabled,
    _require_user,
    _resolve_training_model,
    _saved,
    _target_cluster,
    _worker,
    _WorkerPrincipal,
    require_active_training_dataset,
)
from gpustack.schemas.post_training import (
    PostTrainingClaimRequest,
    PostTrainingDataset,
    PostTrainingDatasetInput,
    _validate_model_reference,
)
from gpustack.schemas.post_training_tokenizer_preview import (
    DEFAULT_PREVIEW_SEQUENCE_LENGTH,
    MAX_TOKENIZER_PREVIEW_ROWS,
    PostTrainingTokenizerPreview,
    TokenizerPreviewClaim,
    TokenizerPreviewCreate,
    TokenizerPreviewPublic,
    TokenizerPreviewReport,
    TokenizerPreviewResult,
)
from gpustack.schemas.principals import Principal, platform_principal_id
from gpustack.schemas.workers import WorkerStateEnum
from gpustack.server.deps import SessionDep, TenantContextDep
from gpustack.server.post_training_dataset_store import (
    DatasetVersionView,
    check_recipe,
    read_rows,
    resolve_version,
)
from gpustack.utils.post_training import is_tokenizer_preview_worker

_PATH = "/tokenizer-previews"
_WORKER_PATH = "/worker/tokenizer-previews"
_QUEUED_TTL = timedelta(minutes=5)
_RUNNING_TTL = timedelta(minutes=3)
_RETENTION = timedelta(hours=1)
_DATASET_BYTE_LIMIT = 768 * 1024
_ACTIVE_STATES = ("queued", "running")
_WORKER_ERROR = (
    "Tokenizer preview failed. Check that the selected model directory has "
    "a supported tokenizer and chat template."
)
_STALE = "The tokenizer preview is no longer active."

router = APIRouter(dependencies=[Depends(_require_enabled), Depends(_require_user)])
worker_router = APIRouter(dependencies=[Depends(_require_enabled)])


def _enabled() -> bool:
    return os.getenv("GPUSTACK_POST_TRAINING_TOKENIZER_PREVIEW", "").lower() in (
        "1",
        "true",
        "yes",
    )


def _require_preview():
    if not _enabled():
        raise NotFoundException(message="Tokenizer preview is disabled")


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


@router.get(f"{_PATH}/capabilities")
async def get_tokenizer_preview_capabilities() -> dict[str, bool]:
    return {"enabled": _enabled()}


def _selected_local_model(payload: TokenizerPreviewCreate) -> str:
    model = _resolve_training_model(
        payload.recipe, payload.model_id, payload.model_source
    )
    if payload.model_source not in (None, "local_path") or not model.startswith("/"):
        raise InvalidException(
            message="Tokenizer preview requires a local model directory"
        )
    try:
        _validate_model_reference("model", model, "local_path")
    except ValueError as exc:
        raise InvalidException(message=str(exc)) from exc
    return model


async def _supersede_previews(
    session: SessionDep, requested_by: int, owner: int, now: datetime
) -> None:
    # Serialize enqueue requests by user, including requests using different datasets.
    await session.exec(
        select(col(Principal.id)).where(Principal.id == requested_by).with_for_update()
    )
    await session.exec(
        delete(PostTrainingTokenizerPreview).where(
            PostTrainingTokenizerPreview.requested_by == requested_by,
            col(PostTrainingTokenizerPreview.created_at) < now - _RETENTION,
        )
    )
    await session.exec(
        update(PostTrainingTokenizerPreview)
        .where(
            PostTrainingTokenizerPreview.requested_by == requested_by,
            PostTrainingTokenizerPreview.owner_principal_id == owner,
            col(PostTrainingTokenizerPreview.state).in_(_ACTIVE_STATES),
        )
        .values(
            state="failed", error="A newer tokenizer preview replaced this request."
        )
    )


@router.post(
    _PATH,
    response_model=TokenizerPreviewPublic,
    status_code=201,
    dependencies=[Depends(_require_preview)],
)
async def create_tokenizer_preview(
    payload: TokenizerPreviewCreate, session: SessionDep, ctx: TenantContextDep
):
    model_id = _selected_local_model(payload)
    dataset = await require_active_training_dataset(session, ctx, payload.dataset_id)
    view = await resolve_version(session, dataset.id, None, dataset=dataset)
    check_recipe(view, payload.recipe)
    await _sample_view(view)
    owner = ctx.current_principal_id or dataset.owner_principal_id
    cluster = await _target_cluster(session, ctx, payload.cluster_id, owner)
    owner = owner or cluster.owner_principal_id or platform_principal_id()
    now = _utcnow()
    await _supersede_previews(session, ctx.user.id, owner, now)
    return await _saved(
        session,
        PostTrainingTokenizerPreview(
            requested_by=ctx.user.id,
            owner_principal_id=owner,
            cluster_id=cluster.id,
            dataset_id=dataset.id,
            recipe=payload.recipe,
            model_id=model_id,
            dpo_options=payload.stored_options(),
            expires_at=now + _QUEUED_TTL,
        ),
    )


async def _preview(
    session: SessionDep, preview_id: int, *, lock: bool = False
) -> PostTrainingTokenizerPreview:
    statement = select(PostTrainingTokenizerPreview).where(
        PostTrainingTokenizerPreview.id == preview_id
    )
    if lock:
        statement = statement.with_for_update().execution_options(
            populate_existing=True
        )
    preview = (await session.exec(statement)).first()
    if preview is None:
        raise NotFoundException(message="Tokenizer preview not found")
    return preview


@router.get(
    f"{_PATH}/{{preview_id}}",
    response_model=TokenizerPreviewPublic,
    dependencies=[Depends(_require_preview)],
)
async def get_tokenizer_preview(
    preview_id: int, session: SessionDep, ctx: TenantContextDep
):
    preview = await _preview(session, preview_id)
    assert_resource_visible(
        ctx, preview, not_found_message="Tokenizer preview not found"
    )
    if preview.state in _ACTIVE_STATES and preview.expires_at <= _utcnow():
        preview = await _preview(session, preview_id, lock=True)
        if preview.state in _ACTIVE_STATES and preview.expires_at <= _utcnow():
            preview.error = (
                "No eligible Worker accepted the tokenizer preview before it expired."
                if preview.state == "queued"
                else "The Worker did not finish the tokenizer preview in time."
            )
            preview.state = "failed"
            return await _saved(session, preview)
    return preview


async def _sample_dataset(
    session: SessionDep, dataset_id: int
) -> PostTrainingDatasetInput:
    """The leading rows of the dataset's newest version, sent inline."""
    dataset = await session.get(PostTrainingDataset, dataset_id)
    return await _sample_view(
        await resolve_version(session, dataset_id, None, dataset=dataset)
    )


async def _sample_view(view: DatasetVersionView) -> PostTrainingDatasetInput:
    validation_count = min(
        view.row_count("validation"), MAX_TOKENIZER_PREVIEW_ROWS // 2
    )
    rows = await read_rows(
        view, "train", limit=MAX_TOKENIZER_PREVIEW_ROWS - validation_count
    )
    sample = PostTrainingDatasetInput(
        id=view.dataset_id,
        rows=rows,
        validation_rows=await read_rows(
            view, "validation", limit=MAX_TOKENIZER_PREVIEW_ROWS - len(rows)
        ),
    )
    while len(sample.model_dump_json().encode("utf-8")) > _DATASET_BYTE_LIMIT:
        if len(sample.rows) > max(1, len(sample.validation_rows)):
            sample.rows.pop()
        elif sample.validation_rows:
            sample.validation_rows.pop()
        else:
            raise InvalidException(
                message="The first training sample exceeds the tokenizer preview size limit."
            )
    return sample


def _preview_length(preview: PostTrainingTokenizerPreview) -> int:
    return (preview.dpo_options or {}).get(
        "max_length", DEFAULT_PREVIEW_SEQUENCE_LENGTH
    )


async def _claim_payload(
    session: SessionDep, preview: PostTrainingTokenizerPreview
) -> TokenizerPreviewClaim:
    return TokenizerPreviewClaim(
        id=preview.id,
        recipe=preview.recipe,
        model_id=preview.model_id,
        dpo_options=preview.dpo_options if preview.recipe == "dpo" else None,
        max_length=_preview_length(preview),
        expires_at=preview.expires_at,
        dataset=await _sample_dataset(session, preview.dataset_id),
    )


@worker_router.post(
    f"{_WORKER_PATH}/claim",
    response_model=TokenizerPreviewClaim | None,
    dependencies=[Depends(_require_preview)],
)
async def claim_tokenizer_preview(
    payload: PostTrainingClaimRequest, session: SessionDep, principal: _WorkerPrincipal
):
    worker = await _worker(session, principal, payload.worker_id)
    if (
        worker.deleted_at is not None
        or worker.unreachable
        or worker.state != WorkerStateEnum.READY
        or not is_tokenizer_preview_worker(worker)
    ):
        return None

    now = _utcnow()
    eligible = select(PostTrainingTokenizerPreview).where(
        PostTrainingTokenizerPreview.cluster_id == worker.cluster_id,
        PostTrainingTokenizerPreview.expires_at > now,
    )
    current = (
        await session.exec(
            eligible.where(
                PostTrainingTokenizerPreview.worker_id == worker.id,
                PostTrainingTokenizerPreview.state == "running",
            )
        )
    ).first()
    if current is not None:
        return await _claim_payload(session, current)

    queued = (
        await session.exec(
            eligible.where(PostTrainingTokenizerPreview.state == "queued")
            .order_by(col(PostTrainingTokenizerPreview.id))
            .limit(1)
            .with_for_update()
            .execution_options(populate_existing=True)
        )
    ).first()
    if queued is None or queued.state != "queued" or queued.expires_at <= _utcnow():
        return None
    queued.worker_id = worker.id
    queued.state = "running"
    queued.expires_at = _utcnow() + _RUNNING_TTL
    claim = await _claim_payload(session, queued)
    await session.commit()
    return claim


async def _check_result(
    session: SessionDep,
    preview: PostTrainingTokenizerPreview,
    result: TokenizerPreviewResult,
) -> None:
    max_length = _preview_length(preview)
    if (
        result.recipe != preview.recipe
        or result.model_revision is not None
        or result.max_length != max_length
    ):
        raise InvalidException(
            message="The tokenizer result does not match the request"
        )
    sample = await _sample_dataset(session, preview.dataset_id)
    expected = [
        (split, number)
        for split, rows in (
            ("train", sample.rows),
            ("validation", sample.validation_rows),
        )
        for number in range(1, len(rows) + 1)
    ]
    if [(row.split, row.row_number) for row in result.rows] != expected:
        raise InvalidException(message="The tokenizer result does not match the sample")


@worker_router.post(
    f"{_WORKER_PATH}/{{preview_id}}/report",
    response_model=TokenizerPreviewPublic,
    dependencies=[Depends(_require_preview)],
)
async def report_tokenizer_preview(
    preview_id: int,
    payload: TokenizerPreviewReport,
    session: SessionDep,
    principal: _WorkerPrincipal,
):
    worker = await _worker(session, principal, payload.worker_id)
    preview = await _preview(session, preview_id, lock=True)
    if (
        worker.deleted_at is not None
        or preview.worker_id != worker.id
        or preview.cluster_id != worker.cluster_id
    ):
        raise NotFoundException(message="Tokenizer preview assignment not found")
    result = payload.result.model_dump() if payload.result else None
    if preview.state == payload.state and preview.result == result:
        return preview
    if preview.state != "running" or preview.expires_at <= _utcnow():
        raise ConflictException(message=_STALE)
    if payload.result:
        await _check_result(session, preview, payload.result)
    preview.state = payload.state
    preview.result = result
    preview.error = _WORKER_ERROR if payload.state == "failed" else None
    return await _saved(session, preview)
