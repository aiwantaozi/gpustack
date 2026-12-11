"""REST endpoints for dedicated-worker post-training jobs."""

import json
import math
import os
from datetime import datetime, timedelta, timezone
from hashlib import file_digest
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Annotated, Optional
from zipfile import is_zipfile

import aiofiles
from fastapi import APIRouter, Depends, Query, Request
from fastapi.responses import (
    FileResponse,
    PlainTextResponse,
    RedirectResponse,
    Response,
    StreamingResponse,
)
from starlette.concurrency import run_in_threadpool
from sqlalchemy import func
from sqlalchemy.orm import load_only
from sqlmodel import col, select

from gpustack import envs

from gpustack.api.auth import get_worker_principal, is_server_token_principal
from gpustack.api.exceptions import (
    ConflictException,
    ForbiddenException,
    InvalidException,
    NotFoundException,
)
from gpustack.api.tenant import assert_resource_visible, tenant_list_conditions
from gpustack.config.config import get_global_config
from gpustack.schemas.clusters import Cluster
from gpustack.schemas.models import ModelInstance
from gpustack.schemas.post_training import (
    COLUMN_SPLITS,
    SPLIT_COLUMNS,
    MAX_TRAJECTORY_LINE_BYTES,
    DatasetFileRequest,
    DatasetPreview,
    DatasetRepositoryRequest,
    DatasetSourceBrowse,
    DatasetSourceBrowseResult,
    DatasetSourceCatalog,
    DatasetSourceDirectory,
    DatasetSourceDirectoryRequest,
    DatasetSourceFile,
    DatasetSourceFiles,
    DatasetSourceSearch,
    DatasetSplit,
    DatasetStatusFilter,
    DpoOptions,
    OpdOptions,
    PostTrainingClaim,
    PostTrainingClaims,
    PostTrainingClaimsRequest,
    PostTrainingDataset,
    PostTrainingDatasetCreate,
    PostTrainingDatasetPublic,
    PostTrainingDatasetUpdate,
    PostTrainingDatasetVersion,
    PostTrainingJob,
    PostTrainingJobClaimRequest,
    PostTrainingJobCreate,
    PostTrainingJobPublic,
    PostTrainingMetric,
    PostTrainingOutputComplete,
    PostTrainingOutputPublic,
    PostTrainingOutputRegister,
    PostTrainingOutputUploads,
    PostTrainingRecipe,
    PostTrainingWorkerReport,
    TrainingGPUAssignment,
    TrainingMetricPublic,
    TrainingModelSource,
    TrainingQueueReason,
    TRAINING_EXECUTOR_NAME,
    TrainingTrajectoryEvent,
    resolve_training_options,
)
from gpustack.schemas.principals import Principal, PrincipalType
from gpustack.schemas.workers import GPUDeviceStatus, Worker, WorkerStateEnum
from gpustack.server.deps import CurrentUserDep, SessionDep, TenantContextDep
from gpustack.server.post_training_dataset_sources import (
    browse_dataset_sources,
    inspect_dataset_source,
    list_dataset_source_files,
    list_modelscope_dataset_directory,
    read_dataset_source_file,
    search_dataset_sources,
)
from gpustack.utils.model_instance_workers import get_model_instance_worker_match
from gpustack.server.post_training_calibration import (
    PEAK_RESERVED_METRIC,
    oom_floor_gib,
)
from gpustack.server.object_store import get_object_store
from gpustack.server.post_training_dataset_store import (
    check_recipe,
    dataset_public,
    dataset_publics,
    job_version_numbers,
    read_rows,
    resolve_version,
    sizing_rows,
    split_bytes,
    training_dataset_payload,
    validate_job_dataset,
)
from gpustack.server.post_training_dataset_versions import (
    add_version,
    ingest_upload,
    make_upload_dir,
    remove_upload_dir,
    store_ingested,
    write_inline_splits,
)
from gpustack.server.post_training_lease import ACTIVE_STATES, WORKER_LOST_ERROR
from gpustack.server.post_training_outputs import (
    accept_reported_checkpoint,
    artifact_archive_path,
    artifact_download_url,
    checkpoint_portable,
    checkpoint_source,
    complete_output,
    list_outputs,
    purge_checkpoints,
    ready_artifact,
    register_output,
)
from gpustack.server.post_training_sizing import compute_job_estimate
from gpustack.utils.gpu import compare_compute_capability
from gpustack.utils.post_training import (
    GIB,
    pinnable_training_devices,
    training_cuda_devices,
    training_gpu_memory_bytes,
)

_ACTIVE = ACTIVE_STATES
# Recipe rules live with the dataset store; keep the route-level name.
_validate_job_dataset = validate_job_dataset
EXECUTOR_NAME = TRAINING_EXECUTOR_NAME
_TERMINAL = ("succeeded", "failed", "cancelled")
_RECIPE_NAMES = {
    "sft-lora": "SFT with LoRA",
    "grpo": "GRPO",
    "opd": "OPD",
    "dpo": "DPO",
    "agentic-grpo": "Agentic GRPO",
}
_DATASET_BYTES = 1024**2
_ARTIFACT_BYTES = 256 * 1024**2
_WorkerPrincipal = Annotated[Principal, Depends(get_worker_principal)]
_Offset = Annotated[int, Query(ge=0)]
_Limit = Annotated[int, Query(ge=1, le=100)]


def _require_enabled():
    if os.getenv("GPUSTACK_POST_TRAINING_ENABLED", "").lower() not in (
        "1",
        "true",
        "yes",
    ):
        raise NotFoundException(message="Post-training is disabled")


def _require_user(user: CurrentUserDep):
    if user.kind != PrincipalType.USER:
        raise ForbiddenException(message="Post-training requires an administrator")


router = APIRouter(dependencies=[Depends(_require_enabled), Depends(_require_user)])
worker_router = APIRouter(dependencies=[Depends(_require_enabled)])


def _configured_model(recipe: str) -> str:
    recipe_model_vars = {
        "agentic-grpo": "GPUSTACK_POST_TRAINING_AGENTIC_MODEL_ID",
        "dpo": "GPUSTACK_POST_TRAINING_DPO_MODEL_ID",
        "opd": "GPUSTACK_POST_TRAINING_OPD_MODEL_ID",
    }
    variable = recipe_model_vars.get(recipe)
    if variable:
        model = os.getenv(variable, "").strip()
        if model:
            return model
    return os.getenv(
        "GPUSTACK_POST_TRAINING_MODEL_ID", "HuggingFaceTB/SmolLM2-135M-Instruct"
    )


def _configured_models(recipe: str) -> list[str]:
    recipe_key = recipe.upper().replace("-", "_")
    extra = os.getenv(f"GPUSTACK_POST_TRAINING_{recipe_key}_MODEL_IDS", "")
    models = [_configured_model(recipe)]
    models.extend(model.strip() for model in extra.split(",") if model.strip())
    return list(dict.fromkeys(models))


def _resolve_training_model(
    recipe: str, model_id: Optional[str], model_source: Optional[TrainingModelSource]
) -> str:
    if recipe not in _enabled_recipes():
        raise InvalidException(message="Training recipe is not enabled")
    models = _configured_models(recipe)
    model = model_id if model_id is not None else models[0]
    if model_source is None and model not in models:
        raise InvalidException(
            message="Choose a base model configured for this training recipe"
        )
    return model


def _teacher_model() -> Optional[str]:
    return os.getenv("GPUSTACK_POST_TRAINING_TEACHER_MODEL_ID", "").strip() or None


def _enabled_recipes() -> dict[str, str]:
    selected = {
        recipe.strip()
        for recipe in os.getenv("GPUSTACK_POST_TRAINING_RECIPES", "sft-lora").split(",")
    }
    return {key: name for key, name in _RECIPE_NAMES.items() if key in selected}


def _training_worker(worker: Worker) -> bool:
    return (worker.labels or {}).get("post-training") == "enabled"


async def _saved(session: SessionDep, obj):
    session.add(obj)
    await session.commit()
    await session.refresh(obj)
    return obj


async def _job(session: SessionDep, job_id: int, *, lock=False) -> PostTrainingJob:
    statement = select(PostTrainingJob).where(PostTrainingJob.id == job_id)
    if lock:
        statement = statement.with_for_update().execution_options(
            populate_existing=True
        )
    job = (await session.exec(statement)).first()
    if job is None:
        raise NotFoundException(message="Post-training job not found")
    return job


async def _visible_job(
    session: SessionDep, ctx: TenantContextDep, job_id: int, *, lock=False
) -> PostTrainingJob:
    job = await _job(session, job_id, lock=lock)
    assert_resource_visible(ctx, job, not_found_message="Post-training job not found")
    return job


def _worker_credential(principal: Principal) -> Optional[int]:
    if is_server_token_principal(principal):
        return None
    if principal.kind != PrincipalType.SYSTEM or principal.id is None:
        raise ForbiddenException(
            message="Worker identity does not match the assignment"
        )
    return principal.id


async def _lock_worker(
    session: SessionDep, principal_id: Optional[int], worker_id: int
) -> Worker:
    worker = (
        await session.exec(
            select(Worker)
            .where(Worker.id == worker_id, col(Worker.deleted_at).is_(None))
            .with_for_update()
        )
    ).first()
    if worker is None:
        raise NotFoundException(message="Training worker not found")
    if principal_id is not None and worker.system_principal_id != principal_id:
        raise ForbiddenException(
            message="Worker identity does not match the assignment"
        )
    return worker


async def _worker(session: SessionDep, principal: Principal, worker_id: int) -> Worker:
    return await _lock_worker(session, _worker_credential(principal), worker_id)


async def _target_cluster(
    session: SessionDep,
    ctx: TenantContextDep,
    cluster_id: Optional[int],
    owner: Optional[int],
) -> Cluster:
    conditions = list(tenant_list_conditions(ctx, Cluster))
    if owner is not None:
        conditions.append(
            (Cluster.owner_principal_id == owner)
            | col(Cluster.owner_principal_id).is_(None)
        )
    if cluster_id is not None:
        cluster = (
            await session.exec(
                select(Cluster).where(Cluster.id == cluster_id, *conditions)
            )
        ).first()
        if cluster is None:
            raise NotFoundException(message="Training cluster not found")
        return cluster
    clusters = (await session.exec(select(Cluster).where(*conditions))).all()
    if len(clusters) == 1:
        return clusters[0]
    ids = [cluster.id for cluster in clusters]
    if ids:
        options = (
            await session.exec(
                select(Worker.cluster_id, Worker.labels).where(
                    col(Worker.cluster_id).in_(ids)
                )
            )
        ).all()
        training_cluster_ids = {
            key
            for key, labels in options
            if (labels or {}).get("post-training") == "enabled"
        }
        if len(training_cluster_ids) == 1:
            return next(
                cluster for cluster in clusters if cluster.id in training_cluster_ids
            )
    raise InvalidException(message="Specify a training cluster with a dedicated Worker")


@router.get("/recipes", response_model=list[PostTrainingRecipe])
async def list_training_recipes():
    recipes = []
    for key, name in _enabled_recipes().items():
        models = _configured_models(key)
        recipe = {
            "id": key,
            "name": name,
            "model_id": models[0],
            "model_ids": models,
            "training_options": resolve_training_options(key, None).model_dump(),
        }
        if key == "opd":
            teacher = _teacher_model()
            if teacher is not None:
                recipe["teacher_model_id"] = teacher
            recipe["opd_options"] = OpdOptions().model_dump()
        elif key == "dpo":
            recipe["dpo_options"] = DpoOptions().model_dump()
        recipes.append(recipe)
    return recipes


@router.get("/datasets", response_model=list[PostTrainingDatasetPublic])
async def list_training_datasets(
    session: SessionDep,
    ctx: TenantContextDep,
    offset: _Offset = 0,
    limit: _Limit = 100,
    status: DatasetStatusFilter = "active",
):
    statement = (
        select(PostTrainingDataset)
        .where(
            col(PostTrainingDataset.deleted_at).is_(None),
            *tenant_list_conditions(ctx, PostTrainingDataset),
        )
        .options(
            load_only(
                PostTrainingDataset.id,
                PostTrainingDataset.name,
                PostTrainingDataset.row_count,
                PostTrainingDataset.validation_row_count,
                PostTrainingDataset.evaluation_row_count,
                PostTrainingDataset.created_at,
                PostTrainingDataset.archived_at,
                PostTrainingDataset.sources,
                PostTrainingDataset.latest_version_id,
            )
        )
        .order_by(col(PostTrainingDataset.id).desc())
        .offset(offset)
        .limit(limit)
    )
    if status == "active":
        statement = statement.where(col(PostTrainingDataset.archived_at).is_(None))
    elif status == "archived":
        statement = statement.where(col(PostTrainingDataset.archived_at).is_not(None))
    return await dataset_publics(session, list((await session.exec(statement)).all()))


@router.post("/datasets/sources/search", response_model=list[str])
async def find_training_dataset_repositories(payload: DatasetSourceSearch):
    return await search_dataset_sources(payload.provider, payload.query)


@router.post("/datasets/sources/browse", response_model=list[DatasetSourceBrowseResult])
async def browse_training_dataset_repositories(payload: DatasetSourceBrowse):
    return await browse_dataset_sources(payload.provider, payload.query, payload.sort)


@router.post("/datasets/sources/files", response_model=DatasetSourceFiles)
async def discover_training_dataset_files(payload: DatasetRepositoryRequest):
    return await list_dataset_source_files(
        payload.provider, payload.repository, payload.revision
    )


@router.post("/datasets/sources/catalog", response_model=DatasetSourceCatalog)
async def inspect_training_dataset_repository(payload: DatasetRepositoryRequest):
    return await inspect_dataset_source(
        payload.provider, payload.repository, payload.revision
    )


@router.post("/datasets/sources/directory", response_model=DatasetSourceDirectory)
async def browse_training_dataset_directory(payload: DatasetSourceDirectoryRequest):
    return await list_modelscope_dataset_directory(
        payload.repository, payload.revision, payload.directory, payload.page
    )


@router.post("/datasets/sources/read", response_model=DatasetSourceFile)
async def read_training_dataset_file(payload: DatasetFileRequest):
    return await read_dataset_source_file(
        payload.provider, payload.repository, payload.revision, payload.path
    )


async def _visible_training_dataset(
    session: SessionDep,
    ctx: TenantContextDep,
    dataset_id: int,
    *,
    columns: tuple = (),
    lock: bool = False,
    refresh: bool = False,
) -> PostTrainingDataset:
    statement = select(PostTrainingDataset).where(
        PostTrainingDataset.id == dataset_id,
        col(PostTrainingDataset.deleted_at).is_(None),
        *tenant_list_conditions(ctx, PostTrainingDataset),
    )
    if columns:
        statement = statement.options(
            load_only(PostTrainingDataset.owner_principal_id, *columns)
        )
    if lock:
        statement = statement.with_for_update()
    if lock or refresh:
        statement = statement.execution_options(populate_existing=True)
    dataset = (await session.exec(statement)).first()
    assert_resource_visible(
        ctx, dataset, not_found_message="Training dataset not found"
    )
    return dataset


async def require_active_training_dataset(
    session: SessionDep, ctx: TenantContextDep, dataset_id: int, *, lock: bool = True
) -> PostTrainingDataset:
    """Check input eligibility, locking by default through the caller's commit."""
    dataset = await _visible_training_dataset(session, ctx, dataset_id, lock=lock)
    if dataset.archived_at is not None:
        raise ConflictException(message="Training dataset is archived")
    return dataset


@router.get("/datasets/{dataset_id}/preview", response_model=DatasetPreview)
async def preview_training_dataset(
    dataset_id: int,
    session: SessionDep,
    ctx: TenantContextDep,
    split: DatasetSplit = "rows",
    offset: _Offset = 0,
    limit: Annotated[int, Query(ge=1, le=20)] = 10,
):
    dataset = await _visible_training_dataset(
        session,
        ctx,
        dataset_id,
        columns=(
            PostTrainingDataset.sources,
            PostTrainingDataset.latest_version_id,
            getattr(PostTrainingDataset, split),
        ),
    )
    if dataset.latest_version_id is not None:
        dataset = await _visible_training_dataset(
            session, ctx, dataset_id, refresh=True
        )
        view = await resolve_version(session, dataset_id, None, dataset=dataset)
        name = COLUMN_SPLITS[split]
        return DatasetPreview(
            total=view.row_count(name),
            rows=await read_rows(view, name, offset=offset, limit=limit),
            source=(view.source or {}).get(split),
        )
    rows = getattr(dataset, split)
    return DatasetPreview(
        total=len(rows),
        rows=rows[offset : offset + limit],
        source=(dataset.sources or {}).get(split),
    )


@router.get("/datasets/{dataset_id}/download", response_class=Response)
async def download_training_dataset(
    dataset_id: int,
    session: SessionDep,
    ctx: TenantContextDep,
    split: DatasetSplit = "rows",
) -> Response:
    dataset = await _visible_training_dataset(
        session,
        ctx,
        dataset_id,
        columns=(
            PostTrainingDataset.latest_version_id,
            getattr(PostTrainingDataset, split),
        ),
    )
    split_name = {
        "rows": "training",
        "validation_rows": "validation",
        "evaluation_rows": "evaluation",
    }[split]
    filename = f"dataset-{dataset_id}-{split_name}.jsonl"
    if dataset.latest_version_id is not None:
        dataset = await _visible_training_dataset(
            session, ctx, dataset_id, refresh=True
        )
        view = await resolve_version(session, dataset_id, None, dataset=dataset)
        if not view.row_count(COLUMN_SPLITS[split]):
            raise NotFoundException(message="Training dataset split is empty")
        await session.rollback()
        return StreamingResponse(
            split_bytes(view, COLUMN_SPLITS[split]),
            media_type="application/x-ndjson",
            headers={
                "Content-Disposition": f'attachment; filename="{filename}"',
                "Cache-Control": "private, no-store",
            },
        )
    rows = getattr(dataset, split)
    if not rows:
        raise NotFoundException(message="Training dataset split is empty")
    return Response(
        content="".join(
            json.dumps(
                {key: value for key, value in row.items() if value is not None},
                ensure_ascii=False,
                separators=(",", ":"),
            )
            + "\n"
            for row in rows
        ),
        media_type="application/x-ndjson",
        headers={
            "Content-Disposition": f'attachment; filename="{filename}"',
            "Cache-Control": "private, no-store",
        },
    )


_DATASET_ROLE_NAME = {
    "rows": "training",
    "validation_rows": "validation",
    "evaluation_rows": "held-out evaluation",
}


def _check_dataset_source_overlap(payload: PostTrainingDatasetCreate) -> None:
    used_paths = {}
    used_hashes = {}
    for role, source in (payload.sources or {}).items():
        for part in source.source_parts():
            key = (source.provider, source.repository, source.revision, part.path)
            previous = used_paths.get(key) or used_hashes.get(part.sha256)
            if previous is not None and previous != role:
                raise InvalidException(
                    message=(
                        f"The {_DATASET_ROLE_NAME[previous]} and {_DATASET_ROLE_NAME[role]} "
                        f"data share the source file {part.path}"
                    )
                )
            used_paths[key] = role
            used_hashes[part.sha256] = role


@router.post("/datasets", response_model=PostTrainingDatasetPublic, status_code=201)
async def create_training_dataset(
    payload: PostTrainingDatasetCreate, session: SessionDep, ctx: TenantContextDep
):
    if (
        len(payload.model_dump_json(exclude_unset=True).encode("utf-8"))
        > _DATASET_BYTES
    ):
        raise InvalidException(
            message="Training dataset exceeds the 1 MiB upload limit"
        )
    name = payload.name.strip()
    if not name:
        raise InvalidException(message="Dataset name must not be blank")
    if payload.sources and any(
        not getattr(payload, split) for split in payload.sources
    ):
        raise InvalidException(
            message="A dataset source must belong to a non-empty split"
        )
    _check_dataset_source_overlap(payload)
    if get_object_store() is not None:
        return await _create_stored_dataset(payload, name, session, ctx)
    dataset = PostTrainingDataset(
        **payload.model_dump(mode="json", exclude={"name"}),
        name=name,
        owner_principal_id=ctx.current_principal_id,
        row_count=len(payload.rows),
        validation_row_count=len(payload.validation_rows),
        evaluation_row_count=len(payload.evaluation_rows),
    )
    return await _saved(session, dataset)


async def _create_stored_dataset(
    payload: PostTrainingDatasetCreate,
    name: str,
    session: SessionDep,
    ctx: TenantContextDep,
) -> PostTrainingDatasetPublic:
    """Store submitted rows (including Hub imports) as version 1 in S3."""
    document = payload.model_dump(mode="json", exclude={"name"})
    work_dir = await run_in_threadpool(make_upload_dir)
    try:
        raw = await run_in_threadpool(
            write_inline_splits,
            {split: document[column] for split, column in SPLIT_COLUMNS.items()},
            work_dir,
        )
        result = await ingest_upload(raw, work_dir)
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
        version = await add_version(
            session,
            dataset,
            await store_ingested(dataset.id, result),
            result.facts,
            source=document.get("sources"),
            created_by=ctx.current_principal_id,
        )
        await _saved(session, dataset)
        await session.refresh(version)
        return dataset_public(dataset, version)
    finally:
        await remove_upload_dir(work_dir)


@router.patch("/datasets/{dataset_id}", response_model=PostTrainingDatasetPublic)
async def update_training_dataset(
    dataset_id: int,
    payload: PostTrainingDatasetUpdate,
    session: SessionDep,
    ctx: TenantContextDep,
):
    dataset = await _visible_training_dataset(session, ctx, dataset_id, lock=True)
    if payload.name is not None:
        dataset.name = payload.name
    if payload.archived and dataset.archived_at is None:
        dataset.archived_at = datetime.now(timezone.utc)
    elif payload.archived is False:
        dataset.archived_at = None
    dataset = await _saved(session, dataset)
    if dataset.latest_version_id is None:
        return dataset
    return (await dataset_publics(session, [dataset]))[0]


@router.get("/jobs", response_model=list[PostTrainingJobPublic])
async def list_training_jobs(
    session: SessionDep,
    ctx: TenantContextDep,
    offset: _Offset = 0,
    limit: _Limit = 100,
    search: Annotated[str, Query(max_length=120)] = "",
):
    statement = select(PostTrainingJob).where(
        *tenant_list_conditions(ctx, PostTrainingJob)
    )
    query = search.strip()
    if query:
        predicate = col(PostTrainingJob.name).icontains(query, autoescape=True)
        identifier = query.removeprefix("#")
        if identifier.isascii() and identifier.isdecimal() and len(identifier) <= 10:
            if int(identifier) <= 2**31 - 1:
                predicate = predicate | (PostTrainingJob.id == int(identifier))
        statement = statement.where(predicate)
    statement = (
        statement.order_by(col(PostTrainingJob.id).desc()).offset(offset).limit(limit)
    )
    return await _job_publics(session, list((await session.exec(statement)).all()))


async def _job_publics(
    session: SessionDep, jobs: list[PostTrainingJob]
) -> list[PostTrainingJobPublic]:
    numbers = await job_version_numbers(session, jobs)
    publics = []
    for job in jobs:
        public = PostTrainingJobPublic.model_validate(job, from_attributes=True)
        public.dataset_version = numbers.get(job.id)
        publics.append(public)
    return publics


async def _job_resource_estimate(
    session, ctx, cluster_id, payload, model, teacher, options, view, owner
):
    workers = []
    if payload.recipe in {"grpo", "agentic-grpo", "opd"} or model.startswith("/"):
        workers = (
            await session.exec(
                select(Worker)
                .where(
                    Worker.cluster_id == cluster_id,
                    Worker.state == WorkerStateEnum.READY,
                    col(Worker.deleted_at).is_(None),
                    *tenant_list_conditions(ctx, Worker),
                )
                .order_by(Worker.id)
            )
        ).all()
    # Release the read transaction before Hub requests or CPU tokenizer work.
    for worker in workers:
        session.expunge(worker)
    await session.commit()
    rows, validation_rows, total_rows = await sizing_rows(view)
    estimate = await compute_job_estimate(
        session,
        payload=payload,
        model=model,
        teacher=teacher,
        options=options,
        workers=workers,
        rows=rows,
        validation_rows=validation_rows,
        total_rows=total_rows,
        owner_id=owner,
        cluster_id=cluster_id,
    )
    await _apply_oom_floor(session, estimate, payload, model, teacher, options, owner)
    return estimate


async def _apply_oom_floor(
    session, estimate, payload, model, teacher, training_options, owner
) -> None:
    """Keep an automatic estimate above GPUs this setup already ran out of.

    A sized estimate's per-precision floors are raised in place. The observed
    floor is also kept as ``oom_floor_gib``: an unavailable estimate has no
    floor of its own, so the job stores it as ``min_gpu_memory_gib``.
    """
    floor = await oom_floor_gib(
        session,
        payload.recipe,
        training_options,
        payload.gpu_count,
        _executor(),
        owner_id=owner,
        dataset_id=payload.dataset_id,
        model_id=model,
        model_source=payload.model_source,
        teacher_model_id=teacher,
        teacher_model_source=payload.teacher_model_source,
    )
    if floor is None:
        return
    estimate["oom_floor_gib"] = floor
    if estimate.get("method") == "static_v1":
        for key in ("bf16_gib", "fp32_gib"):
            if estimate.get(key) is not None:
                estimate[key] = max(estimate[key], floor)
    estimate["assumptions"] = [
        *estimate.get("assumptions", []),
        f"This configuration ran out of memory on a {floor - 1} GiB GPU before; "
        f"the per-GPU floor is at least {floor} GiB.",
    ]


@router.post("/jobs", response_model=PostTrainingJobPublic, status_code=201)
async def create_training_job(
    payload: PostTrainingJobCreate, session: SessionDep, ctx: TenantContextDep
):
    model = _resolve_training_model(
        payload.recipe, payload.model_id, payload.model_source
    )
    teacher = None
    if payload.recipe == "opd":
        teacher = payload.teacher_model_id or _teacher_model()
        if teacher is None:
            raise InvalidException(message="Choose a teacher model for the OPD recipe")
    automatic = payload.min_gpu_memory_gib is None
    dataset = await require_active_training_dataset(
        session, ctx, payload.dataset_id, lock=not automatic
    )
    view = await resolve_version(
        session, dataset.id, payload.dataset_version_id, dataset=dataset
    )
    check_recipe(view, payload.recipe)
    owner = ctx.current_principal_id or dataset.owner_principal_id
    cluster = await _target_cluster(session, ctx, payload.cluster_id, owner)
    name = payload.name.strip()
    if not name:
        raise InvalidException(message="Job name must not be blank")
    training_options = resolve_training_options(
        payload.recipe, payload.training_options, gpu_count=payload.gpu_count
    ).model_dump(mode="json")
    if training_options.get("use_vllm") and not envs.POST_TRAINING_VLLM_ROLLOUT:
        raise InvalidException(
            message="vLLM rollouts are not available in this training image; "
            "turn off use_vllm"
        )
    cluster_id = cluster.id
    estimate = None
    minimum = payload.min_gpu_memory_gib
    if automatic:
        estimate = await _job_resource_estimate(
            session,
            ctx,
            cluster_id,
            payload,
            model,
            teacher,
            training_options,
            view,
            owner,
        )
        if payload.gpu_count > 1 and estimate.get("method") != "static_v1":
            raise InvalidException(
                message="Automatic sizing is unavailable for this job; set "
                "min_gpu_memory_gib to request more than one GPU"
            )
        if estimate.get("method") != "static_v1":
            minimum = estimate.get("oom_floor_gib")
        # Recheck archive/ownership under lock after the bounded metadata lookup.
        await require_active_training_dataset(session, ctx, payload.dataset_id)
        await _target_cluster(session, ctx, cluster_id, owner)
    return await _saved(
        session,
        PostTrainingJob(
            name=name,
            dataset_id=payload.dataset_id,
            dataset_version_id=view.version_id,
            cluster_id=cluster_id,
            owner_principal_id=owner,
            recipe=payload.recipe,
            model_id=model,
            model_source=payload.model_source,
            teacher_model_id=teacher,
            teacher_model_source=payload.teacher_model_source,
            training_options=training_options,
            max_steps=payload.max_steps,
            gpu_count=payload.gpu_count,
            min_gpu_memory_gib=minimum,
            oom_retry_limit=payload.oom_retry_limit,
            resource_estimate=estimate,
        ),
    )


@router.get("/jobs/{job_id}", response_model=PostTrainingJobPublic)
async def get_training_job(job_id: int, session: SessionDep, ctx: TenantContextDep):
    job = await _visible_job(session, ctx, job_id)
    if job.dataset_version_id is None:
        count = await session.scalar(
            select(PostTrainingDataset.evaluation_row_count).where(
                PostTrainingDataset.id == job.dataset_id
            )
        )
    else:
        version = await session.get(PostTrainingDatasetVersion, job.dataset_version_id)
        count = ((version.splits or {}).get("evaluation") or {}).get("row_count", 0)
    public = (await _job_publics(session, [job]))[0]
    public.evaluation_row_count = count
    if job.state == "queued":
        public.queue_reason = await _queue_reason(session, job)
    return public


def lease_cutoff(now: datetime) -> datetime:
    return now - timedelta(seconds=envs.POST_TRAINING_LEASE_SECONDS)


def _lease_expired(job: PostTrainingJob, now: datetime) -> bool:
    seen = job.heartbeat_at or job.updated_at
    if seen is None:
        return True
    if seen.tzinfo is None:
        seen = seen.replace(tzinfo=timezone.utc)
    return seen < lease_cutoff(now)


def _worker_lost(worker: Optional[Worker]) -> bool:
    return (
        worker is None
        or worker.deleted_at is not None
        or worker.unreachable
        or worker.state in (WorkerStateEnum.NOT_READY, WorkerStateEnum.UNREACHABLE)
    )


async def _force_cancel(session: SessionDep, job: PostTrainingJob) -> None:
    if job.state not in _ACTIVE:
        raise ConflictException(message="Only an active training job can be forced")
    worker = (
        await session.get(Worker, job.worker_id) if job.worker_id is not None else None
    )
    if not _worker_lost(worker) and not _lease_expired(job, datetime.now(timezone.utc)):
        raise ConflictException(
            message="The training worker is still reporting; cancel normally"
        )
    job.state = "cancelled"
    job.error_category = "worker_lost"
    job.error = WORKER_LOST_ERROR


@router.post("/jobs/{job_id}/cancel", response_model=PostTrainingJobPublic)
async def cancel_training_job(
    job_id: int,
    session: SessionDep,
    ctx: TenantContextDep,
    force: bool = False,
):
    job = await _visible_job(session, ctx, job_id, lock=True)
    if force:
        # The router is mounted for platform administrators only.
        await _force_cancel(session, job)
    elif job.state == "queued":
        job.state = "cancelled"
    elif job.state in _ACTIVE:
        job.state = "cancelling"
    elif job.state != "cancelled":
        raise ConflictException(message="A terminal training job cannot be cancelled")
    return await _saved(session, job)


@router.post("/jobs/{job_id}/resume", response_model=PostTrainingJobPublic)
async def resume_training_job(job_id: int, session: SessionDep, ctx: TenantContextDep):
    job = await _visible_job(session, ctx, job_id, lock=True)
    if job.state == "queued" and job.checkpoint:
        return job
    portable = job.state in ("failed", "cancelled") and await checkpoint_portable(
        session, job
    )
    if (
        job.state not in ("failed", "cancelled")
        or not job.checkpoint
        or not (job.worker_id or portable)
    ):
        raise ConflictException(
            message="A stopped job with a committed checkpoint is required"
        )
    if job.dataset_version_id is not None:
        version = await session.get(PostTrainingDatasetVersion, job.dataset_version_id)
        if version is None or version.state != "ready":
            raise ConflictException(
                message="The job's dataset version was deleted; it cannot resume"
            )
    job.state = "queued"
    job.error = None
    job.error_category = None
    job.artifact = None
    job.assigned_gpu = None
    job.assigned_gpus = None
    job.heartbeat_at = None
    job.started_at = None
    # A stored checkpoint resumes on any Worker; otherwise it is on the
    # previous Worker's persistent volume.
    if portable:
        job.worker_id = None
    return await _saved(session, job)


@router.get("/jobs/{job_id}/metrics", response_model=list[TrainingMetricPublic])
async def get_training_metrics(job_id: int, session: SessionDep, ctx: TenantContextDep):
    await _visible_job(session, ctx, job_id)
    statement = select(PostTrainingMetric).where(PostTrainingMetric.job_id == job_id)
    statement = statement.order_by(PostTrainingMetric.attempt, PostTrainingMetric.seq)
    return (await session.exec(statement)).all()


@router.get("/jobs/{job_id}/outputs", response_model=list[PostTrainingOutputPublic])
async def list_training_outputs(
    job_id: int, session: SessionDep, ctx: TenantContextDep
):
    """List the job's stored checkpoints and artifacts, newest first."""
    job = await _visible_job(session, ctx, job_id)
    return await list_outputs(session, job)


def _trajectory_directory(job_id: int) -> Path:
    data_dir = Path(get_global_config().data_dir)
    return data_dir / "post-training-trajectories" / str(job_id)


def _read_trajectory_file(path: Path) -> list[TrainingTrajectoryEvent]:
    if not path.is_file():
        return []
    return [
        TrainingTrajectoryEvent.model_validate_json(line)
        for line in path.read_bytes().split(b"\n")
        if line
    ]


def _read_job_trajectories(job_id: int, attempt: int) -> list[TrainingTrajectoryEvent]:
    directory = _trajectory_directory(job_id)
    attempts = sorted(
        int(path.stem)
        for path in directory.glob("*.jsonl")
        if path.stem.isdecimal() and int(path.stem) <= attempt
    )
    return [
        event
        for number in attempts
        for event in _read_trajectory_file(directory / f"{number}.jsonl")
    ]


@router.get("/jobs/{job_id}/trajectories", response_model=list[TrainingTrajectoryEvent])
async def get_training_trajectories(
    job_id: int, session: SessionDep, ctx: TenantContextDep
):
    job = await _visible_job(session, ctx, job_id)
    return await run_in_threadpool(_read_job_trajectories, job_id, job.attempt)


def _training_log_path(job_id: int, attempt: int) -> Path:
    data_dir = Path(get_global_config().data_dir)
    return data_dir / "post-training-logs" / str(job_id) / f"{attempt}.log"


def _read_training_log(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return ""


def _save_training_log(path: Path, text: str) -> None:
    if _read_training_log(path) == text:
        return
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        staged = Path(stream.name)
        try:
            stream.write(text.encode("utf-8", errors="replace"))
            stream.flush()
            staged.replace(path)
        finally:
            staged.unlink(missing_ok=True)


@router.get("/jobs/{job_id}/logs", response_class=PlainTextResponse)
async def get_training_logs(
    job_id: int,
    session: SessionDep,
    ctx: TenantContextDep,
    attempt: Annotated[Optional[int], Query(gt=0)] = None,
):
    job = await _visible_job(session, ctx, job_id)
    current = job.attempt if attempt is None else attempt
    if current > job.attempt:
        raise NotFoundException(message="Training attempt not found")
    text = (
        await run_in_threadpool(_read_training_log, _training_log_path(job_id, current))
        if current
        else ""
    )
    return PlainTextResponse(text, headers={"Cache-Control": "no-store"})


@router.head("/jobs/{job_id}/logs", response_class=Response)
async def has_training_logs(
    job_id: int,
    session: SessionDep,
    ctx: TenantContextDep,
    attempt: Annotated[Optional[int], Query(gt=0)] = None,
):
    job = await _visible_job(session, ctx, job_id)
    current = job.attempt if attempt is None else attempt
    if current > job.attempt:
        raise NotFoundException(message="Training attempt not found")
    exists = current and await run_in_threadpool(
        _training_log_path(job_id, current).is_file
    )
    return Response(
        status_code=200 if exists else 204, headers={"Cache-Control": "no-store"}
    )


def _planned_revision(job: PostTrainingJob, key: str) -> str | None:
    evidence = (job.resource_estimate or {}).get("evidence", {}).get(key) or {}
    return (
        evidence.get("revision")
        if evidence.get("source") == "huggingface_safetensors"
        else None
    )


def _executor() -> dict:
    """Describe the executor frozen into a claimed attempt.

    The Worker reports the digest of the image it actually launched.
    """
    return {
        "name": EXECUTOR_NAME,
        "version": envs.POST_TRAINING_EXECUTOR_VERSION,
        "image": os.getenv("GPUSTACK_POST_TRAINING_IMAGE", "").strip() or None,
        "image_digest": None,
    }


def _job_assignments(job: PostTrainingJob) -> list[dict]:
    if job.assigned_gpus:
        return list(job.assigned_gpus)
    return [job.assigned_gpu] if job.assigned_gpu else []


async def _claim_payload(session: SessionDep, job: PostTrainingJob) -> dict:
    assignments = _job_assignments(job)
    floors = [
        assignment["required_memory_gib"]
        for assignment in assignments
        if assignment.get("required_memory_gib")
    ]
    return {
        **job.model_dump(),
        "assigned_gpu": assignments[0] if assignments else None,
        "assigned_gpus": assignments,
        "model_revision": _planned_revision(job, "model_weights"),
        "teacher_model_revision": _planned_revision(job, "teacher_weights"),
        # The Worker/runner contract enforces the frozen per-GPU floor.
        "min_gpu_memory_gib": job.min_gpu_memory_gib or max(floors, default=None),
        "dataset_version": (await job_version_numbers(session, [job])).get(job.id),
        # Presigned URLs are signed again for every claim response.
        "dataset": await training_dataset_payload(session, job),
        "output_storage": "s3" if get_object_store() is not None else None,
        "checkpoint_source": await checkpoint_source(session, job),
    }


async def _busy_with_inference(session: SessionDep, worker: Worker) -> bool:
    # Distributed instances may reserve a subordinate on this worker.
    statement = (
        select(ModelInstance)
        .where(ModelInstance.cluster_id == worker.cluster_id)
        .options(
            load_only(
                ModelInstance.worker_id,
                ModelInstance.worker_name,
                ModelInstance.distributed_servers,
            )
        )
    )
    return any(
        get_model_instance_worker_match(
            instance, worker_id=worker.id, worker_name=worker.name
        ).matched
        for instance in (await session.exec(statement)).all()
    )


def _estimate_precision(device: GPUDeviceStatus) -> str:
    return (
        "bf16_gib"
        if compare_compute_capability(device.compute_capability, "8.0") >= 0
        else "fp32_gib"
    )


def _needs_training_gpu_assignment(job: PostTrainingJob) -> bool:
    return (
        job.min_gpu_memory_gib is not None
        or (job.resource_estimate or {}).get("method") == "static_v1"
    )


def _device_floor_gib(job: PostTrainingJob, device: GPUDeviceStatus) -> int:
    return job.min_gpu_memory_gib or job.resource_estimate[_estimate_precision(device)]


def _fits_training_gpu(job: PostTrainingJob, device: GPUDeviceStatus) -> bool:
    return (training_gpu_memory_bytes(device) or 0) >= _device_floor_gib(
        job, device
    ) * GIB


def _device_memory(device: GPUDeviceStatus) -> int:
    return training_gpu_memory_bytes(device) or 0


def _device_order(device: GPUDeviceStatus) -> tuple[int, int]:
    return _device_memory(device), device.index


def _select_training_gpus(
    job: PostTrainingJob, devices: list[GPUDeviceStatus]
) -> Optional[list[GPUDeviceStatus]]:
    """Choose ``gpu_count`` free devices for a job, or ``None`` if impossible.

    A sized job takes the N smallest devices that each meet its per-GPU floor,
    all of one estimate precision so every rank trains with the same dtype; ties
    in total memory go to the lower indexes. Without any floor, a single-GPU job
    takes the largest free device whole, so it has the best chance to fit.

    Args:
        job: The queued job.
        devices: Pinnable devices not used by another active attempt.

    Returns:
        Devices ordered by index, or ``None``.
    """
    count = job.gpu_count or 1
    if not _needs_training_gpu_assignment(job):
        if count != 1 or not devices:
            return None
        return [
            max(devices, key=lambda device: (_device_memory(device), -device.index))
        ]
    best = None
    for precision in ("bf16_gib", "fp32_gib"):
        group = sorted(
            (
                device
                for device in devices
                if _estimate_precision(device) == precision
                and _fits_training_gpu(job, device)
            ),
            key=_device_order,
        )[:count]
        if len(group) < count:
            continue
        rank = (
            sum(_device_memory(device) for device in group),
            [device.index for device in group],
        )
        if best is None or rank < best[0]:
            best = (rank, group)
    return None if best is None else sorted(best[1], key=lambda device: device.index)


def _assignment_record(job: PostTrainingJob, device: GPUDeviceStatus) -> dict:
    sized = (job.resource_estimate or {}).get("method") == "static_v1"
    return TrainingGPUAssignment(
        index=device.index,
        uuid=device.uuid,
        name=device.name,
        memory_bytes=training_gpu_memory_bytes(device),
        required_memory_gib=(
            _device_floor_gib(job, device)
            if job.min_gpu_memory_gib is None and sized
            else None
        ),
    ).model_dump()


def _occupancy(attempts: list[PostTrainingJob]) -> tuple[set[str], bool]:
    """Return GPU UUIDs held by active attempts and whether one holds the Worker."""
    occupied, whole_worker = set(), False
    for attempt in attempts:
        assignments = _job_assignments(attempt)
        if not assignments:
            whole_worker = True
        occupied.update(item["uuid"] for item in assignments if item.get("uuid"))
    return occupied, whole_worker


def _admissible_gpus(
    job: PostTrainingJob,
    worker: Worker,
    attempts: list[PostTrainingJob],
    pinning: bool,
) -> Optional[list[GPUDeviceStatus]]:
    """Return the devices a job would get now, ``[]`` for the whole Worker.

    Args:
        job: The queued job.
        worker: The candidate Worker.
        attempts: Active attempts already running on the Worker.
        pinning: Whether the Worker can pin a container to specific GPUs.

    Returns:
        The devices to assign, ``[]`` for an unpinned exclusive attempt, or
        ``None`` when the job cannot start on this Worker now.
    """
    occupied, whole_worker = _occupancy(attempts)
    if whole_worker:
        return None
    devices = (
        [
            device
            for device in pinnable_training_devices(worker)
            if device.uuid not in occupied
        ]
        if pinning
        else []
    )
    if devices or _needs_training_gpu_assignment(job):
        return _select_training_gpus(job, devices)
    # An unsized job on a Worker that cannot pin GPUs owns the whole Worker.
    if (job.gpu_count or 1) == 1 and not attempts:
        return []
    return None


def _eligible_training_resources(devices: list[GPUDeviceStatus]):
    capacity = {"bf16_gib": 0, "fp32_gib": 0}
    for device in devices:
        precision = _estimate_precision(device)
        capacity[precision] = max(
            capacity[precision], (training_gpu_memory_bytes(device) or 0) // GIB
        )
    manual = col(PostTrainingJob.min_gpu_memory_gib)
    estimate = col(PostTrainingJob.resource_estimate)
    auto_fits = (
        estimate.is_(None)
        | (estimate["method"].as_string() == "unavailable")
        | (estimate["bf16_gib"].as_integer() <= capacity["bf16_gib"])
        | (estimate["fp32_gib"].as_integer() <= capacity["fp32_gib"])
    )
    return (manual <= max(capacity.values())) | (manual.is_(None) & auto_fits)


async def _active_attempts(
    session: SessionDep, worker_ids: list[int], *, lock: bool = False
) -> list[PostTrainingJob]:
    statement = (
        select(PostTrainingJob)
        .where(
            col(PostTrainingJob.worker_id).in_(worker_ids),
            col(PostTrainingJob.state).in_(_ACTIVE),
        )
        .order_by(PostTrainingJob.id)
    )
    if lock:
        statement = statement.with_for_update().execution_options(
            populate_existing=True
        )
    return list((await session.exec(statement)).all())


async def _queue_reason(  # noqa: C901 - one ordered diagnosis per admission rule
    session: SessionDep, job: PostTrainingJob
) -> TrainingQueueReason:
    statement = select(Worker).where(
        Worker.cluster_id == job.cluster_id, col(Worker.deleted_at).is_(None)
    )
    if job.worker_id is not None:
        statement = statement.where(Worker.id == job.worker_id)
    workers = [
        worker
        for worker in (await session.exec(statement)).all()
        if _training_worker(worker)
    ]
    if not workers:
        return "no_training_worker"
    ready = [
        worker
        for worker in workers
        if worker.state == WorkerStateEnum.READY and not worker.unreachable
    ]
    if not ready:
        return "worker_unavailable"
    cuda = [worker for worker in ready if training_cuda_devices(worker)]
    if not cuda:
        return "no_cuda_worker"
    if _requires_vllm(job):
        cuda = [worker for worker in cuda if _vllm_workers.get(worker.id)]
        if not cuda:
            return "no_vllm_training_worker"
    sized = _needs_training_gpu_assignment(job)
    if sized:
        pinnable = [(worker, pinnable_training_devices(worker)) for worker in cuda]
        if not any(devices for _, devices in pinnable):
            return "gpu_pinning_unavailable"
        if not any(
            _fits_training_gpu(job, device)
            for _, devices in pinnable
            for device in devices
        ):
            return "insufficient_gpu_memory"
        cuda = [
            worker
            for worker, devices in pinnable
            if _select_training_gpus(job, devices) is not None
        ]
        if not cuda:
            return "insufficient_gpu_count"
    available = [
        worker for worker in cuda if not await _busy_with_inference(session, worker)
    ]
    if not available:
        return "inference_busy"
    attempts = await _active_attempts(session, [worker.id for worker in available])
    for worker in available:
        current = [attempt for attempt in attempts if attempt.worker_id == worker.id]
        if _admissible_gpus(job, worker, current, pinning=True) is not None:
            return "waiting_for_assignment"
    return "insufficient_free_gpus" if sized else "training_busy"


def _accepts_training(worker: Worker) -> bool:
    return (
        _training_worker(worker)
        and not worker.unreachable
        and worker.state == WorkerStateEnum.READY
        and bool(training_cuda_devices(worker))
    )


def _start_attempt(
    job: PostTrainingJob, worker: Worker, devices: list[GPUDeviceStatus]
) -> None:
    now = datetime.now(timezone.utc)
    assignments = [_assignment_record(job, device) for device in devices]
    job.worker_id = worker.id
    job.attempt += 1
    job.state = "claimed"
    job.assigned_gpus = assignments or None
    job.assigned_gpu = assignments[0] if assignments else None
    job.executor = _executor()
    job.error_category = None
    job.started_at = now
    job.heartbeat_at = now


_CLAIM_SCAN_LIMIT = 64
# Last ``vllm_rollout`` flag each Worker sent with a claims poll, used only to
# explain why a vLLM job waits. Admission always uses the flag of the current
# request. Polls arrive every few seconds, so a restarted server or another
# replica relearns it at once; until then the Worker counts as without vLLM.
_vllm_workers: dict[int, bool] = {}


def _requires_vllm(job: PostTrainingJob) -> bool:
    return bool((job.training_options or {}).get("use_vllm"))


def _runs_on(job: PostTrainingJob, vllm_rollout: bool) -> bool:
    return vllm_rollout or not _requires_vllm(job)


async def _claim_next(
    session: SessionDep,
    worker: Worker,
    attempts: list[PostTrainingJob],
    pinning: bool,
    vllm_rollout: bool = False,
) -> Optional[PostTrainingJob]:
    occupied, whole_worker = _occupancy(attempts)
    if whole_worker:
        return None
    devices = (
        [
            device
            for device in pinnable_training_devices(worker)
            if device.uuid not in occupied
        ]
        if pinning
        else []
    )
    candidates = (
        await session.exec(
            select(PostTrainingJob)
            .where(
                PostTrainingJob.cluster_id == worker.cluster_id,
                PostTrainingJob.state == "queued",
                (col(PostTrainingJob.worker_id).is_(None))
                | (PostTrainingJob.worker_id == worker.id),
                PostTrainingJob.gpu_count <= max(1, len(devices)),
                _eligible_training_resources(devices),
            )
            .order_by(PostTrainingJob.id)
            .limit(_CLAIM_SCAN_LIMIT)
        )
    ).all()
    for candidate in candidates:
        if not _runs_on(candidate, vllm_rollout):
            continue
        selected = _admissible_gpus(candidate, worker, attempts, pinning)
        if selected is None:
            continue
        # Lock only the job being taken; another Worker may have claimed it.
        job = (
            await session.exec(
                select(PostTrainingJob)
                .where(PostTrainingJob.id == candidate.id)
                .with_for_update()
                .execution_options(populate_existing=True)
            )
        ).first()
        if job is None or job.state != "queued":
            continue
        _start_attempt(job, worker, selected)
        return job
    return None


@worker_router.post("/worker/claims", response_model=PostTrainingClaims)
async def claim_training_jobs(
    payload: PostTrainingClaimsRequest,
    session: SessionDep,
    principal: _WorkerPrincipal,
):
    """Renew this Worker's active attempts and admit up to ``max_new`` jobs.

    The Worker row lock serializes concurrent polls of one Worker, so GPU
    occupancy computed here cannot be raced by another claim for the Worker.
    """
    worker = await _worker(session, principal, payload.worker_id)
    _vllm_workers[worker.id] = payload.vllm_rollout
    attempts = await _active_attempts(session, [worker.id], lock=True)
    now = datetime.now(timezone.utc)
    for attempt in attempts:
        attempt.heartbeat_at = now
    if (
        payload.max_new
        and _accepts_training(worker)
        and not await _busy_with_inference(session, worker)
    ):
        for _ in range(payload.max_new):
            job = await _claim_next(
                session,
                worker,
                attempts,
                payload.supports_gpu_pinning,
                payload.vllm_rollout,
            )
            if job is None:
                break
            attempts.append(job)
    await session.commit()
    return {"attempts": [await _claim_payload(session, job) for job in attempts]}


@worker_router.post("/worker/claim", response_model=Optional[PostTrainingClaim])
async def claim_training_job(
    payload: PostTrainingJobClaimRequest,
    session: SessionDep,
    principal: _WorkerPrincipal,
):
    """Single-attempt claim for Workers that predate concurrent training."""
    worker = await _worker(session, principal, payload.worker_id)
    current = (
        await session.exec(
            select(PostTrainingJob)
            .where(
                PostTrainingJob.worker_id == worker.id,
                col(PostTrainingJob.state).in_(_ACTIVE),
            )
            .limit(1)
            .with_for_update()
        )
    ).first()
    if current:
        if (current.gpu_count or 1) > 1 or (
            current.assigned_gpu is not None and not payload.supports_gpu_pinning
        ):
            return None
        current.heartbeat_at = datetime.now(timezone.utc)
        await _saved(session, current)
        return await _claim_payload(session, current)
    if not _accepts_training(worker):
        return None
    if await _busy_with_inference(session, worker):
        return None
    devices = pinnable_training_devices(worker) if payload.supports_gpu_pinning else []
    candidates = (
        await session.exec(
            select(PostTrainingJob)
            .where(
                PostTrainingJob.cluster_id == worker.cluster_id,
                PostTrainingJob.state == "queued",
                (col(PostTrainingJob.worker_id).is_(None))
                | (PostTrainingJob.worker_id == worker.id),
                PostTrainingJob.gpu_count == 1,
                _eligible_training_resources(devices),
            )
            .order_by(PostTrainingJob.id)
            .limit(_CLAIM_SCAN_LIMIT)
        )
    ).all()
    # Workers on this endpoint cannot declare a vLLM image.
    candidate = next((job for job in candidates if not _requires_vllm(job)), None)
    if candidate is None:
        return None
    job = (
        await session.exec(
            select(PostTrainingJob)
            .where(PostTrainingJob.id == candidate.id)
            .with_for_update()
            .execution_options(populate_existing=True)
        )
    ).first()
    if job is None or job.state != "queued":
        return None
    assignment = _training_gpu_assignment(job, devices)
    _start_attempt(job, worker, [assignment] if assignment else [])
    await _saved(session, job)
    return await _claim_payload(session, job)


def _training_gpu_assignment(
    job: PostTrainingJob, devices: list[GPUDeviceStatus]
) -> Optional[GPUDeviceStatus]:
    if not _needs_training_gpu_assignment(job):
        return None
    # Prefer the smallest device that meets the declared capacity.
    selected = _select_training_gpus(job, devices)
    return selected[0] if selected else None


def _assert_assignment(job: PostTrainingJob, worker: Worker, attempt: int) -> None:
    if job.cluster_id != worker.cluster_id:
        raise NotFoundException(message="Training assignment not found")
    if job.worker_id is None and job.state == "queued" and attempt == job.attempt:
        # The attempt was requeued off this Worker (e.g. after running out of
        # GPU memory); it is no longer active anywhere.
        raise ConflictException(message="The training attempt is no longer active")
    if job.worker_id != worker.id:
        raise NotFoundException(message="Training assignment not found")
    if job.attempt != attempt or job.state == "queued":
        raise ConflictException(message="The training attempt is no longer active")


async def _append_metrics(
    session: SessionDep, job: PostTrainingJob, report: PostTrainingWorkerReport
) -> None:
    if not report.metrics:
        return
    points = [
        (metric.seq if metric.seq is not None else idx, metric)
        for idx, metric in enumerate(report.metrics, 1)
    ]
    # Only rows inside the reported window can collide with this report.
    existing = {
        row.seq: (row.step, row.name, row.value)
        for row in (
            await session.exec(
                select(PostTrainingMetric).where(
                    PostTrainingMetric.job_id == job.id,
                    PostTrainingMetric.attempt == report.attempt,
                    PostTrainingMetric.seq >= min(seq for seq, _ in points),
                    PostTrainingMetric.seq <= max(seq for seq, _ in points),
                )
            )
        ).all()
    }
    for seq, metric in points:
        value = (metric.step, metric.name, metric.value)
        if seq in existing:
            if existing[seq] != value:
                # 409 is reserved for an attempt that is no longer active.
                raise InvalidException(
                    message="A metric sequence cannot be overwritten"
                )
            continue
        existing[seq] = value
        session.add(
            PostTrainingMetric(
                job_id=job.id,
                attempt=report.attempt,
                seq=seq,
                step=metric.step,
                name=metric.name,
                value=metric.value,
            )
        )


def _save_trajectories(job: PostTrainingJob, report: PostTrainingWorkerReport) -> None:
    if job.recipe != "agentic-grpo":
        raise InvalidException(
            message="This training recipe does not emit trajectories"
        )
    events = report.trajectories
    lines = [event.model_dump_json().encode("utf-8") for event in events]
    if any(len(line) >= MAX_TRAJECTORY_LINE_BYTES for line in lines):
        raise InvalidException(message="A trajectory event exceeds 8 KiB")
    if any(
        event.attempt != job.attempt or event.sequence != sequence
        for sequence, event in enumerate(events, 1)
    ):
        raise InvalidException(
            message="Trajectory events must follow the attempt sequence"
        )
    directory = _trajectory_directory(job.id)
    destination = directory / f"{job.attempt}.jsonl"
    existing = _read_trajectory_file(destination)
    shared = min(len(existing), len(events))
    if existing[:shared] != events[:shared]:
        raise InvalidException(message="Reported trajectory events are immutable")
    if len(events) <= len(existing):
        return
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=directory, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(b"\n".join(lines) + b"\n")
            stream.flush()
            os.replace(temporary, destination)
        finally:
            temporary.unlink(missing_ok=True)


@worker_router.post("/worker/report", response_model=PostTrainingJobPublic)
async def report_training_job(
    report: PostTrainingWorkerReport, session: SessionDep, principal: _WorkerPrincipal
):
    worker = await _worker(session, principal, report.worker_id)
    job = await _job(session, report.job_id, lock=True)
    _assert_assignment(job, worker, report.attempt)
    if job.state in _TERMINAL:
        # A lost HTTP response can trigger retries after the lease was sealed.
        if (
            job.state == report.state
            or job.state == "cancelled"
            and report.state in _TERMINAL
        ):
            return job
        raise ConflictException(
            message="A terminal training attempt cannot change state"
        )

    if (
        report.state == "succeeded"
        and not report.artifact
        and job.state != "cancelling"
    ):
        raise InvalidException(
            message="A successful training job must report an artifact"
        )
    if (
        report.state == "succeeded"
        and job.state != "cancelling"
        and await ready_artifact(session, job) is None
        and not _archive_path(job).is_file()
    ):
        raise InvalidException(
            message="Upload the training artifact before reporting success"
        )
    job.heartbeat_at = datetime.now(timezone.utc)
    if report.image_digest is not None:
        job.executor = {
            **(job.executor or _executor()),
            "image_digest": report.image_digest,
        }
    await _append_metrics(session, job, report)
    if report.trajectories:
        await run_in_threadpool(_save_trajectories, job, report)
    if report.logs:
        await run_in_threadpool(
            _save_training_log, _training_log_path(job.id, job.attempt), report.logs
        )
    accepted = None
    if report.checkpoint is not None and get_object_store() is None:
        job.checkpoint = report.checkpoint
    elif report.checkpoint is not None:
        # Only a checkpoint stored and ready in S3 may become the resume point.
        accepted = await accept_reported_checkpoint(session, job, report.checkpoint)
    if job.state == "cancelling":
        if report.state in _TERMINAL:
            job.state = "cancelled"
            # A control-plane reason such as ``timeout`` outranks the Worker's.
            job.error_category = job.error_category or report.error_category
    elif not (
        report.state == "failed"
        and report.error_category == "oom"
        and await _handle_oom(session, job, report)
    ):
        job.state = report.state
        job.artifact = report.artifact if report.state == "succeeded" else None
        job.error = report.error if report.state == "failed" else None
        job.error_category = _reported_category(report)
    if job.state == "succeeded" and job.assigned_gpu and report.calibration_runtime:
        job.assigned_gpu = {
            **job.assigned_gpu,
            "calibration_runtime": report.calibration_runtime.model_dump(),
        }
    job = await _saved(session, job)
    if job.state == "succeeded" or accepted is not None:
        # Objects are deleted only after the job stops referencing them.
        await _purge_superseded_checkpoints(session, job, accepted)
    return job


async def _purge_superseded_checkpoints(
    session: SessionDep, job: PostTrainingJob, accepted
) -> None:
    keep = None if job.state == "succeeded" else accepted
    if await purge_checkpoints(session, job, keep=keep):
        await session.commit()
        await session.refresh(job)


# Headroom over the larger of the previous floor and the measured peak.
_OOM_FLOOR_GROWTH = 1.25
_MAX_GPU_FLOOR_GIB = 1024
NO_LARGER_GPU_ERROR = (
    "Out of GPU memory, and no larger GPU {scope} offers the {floor} GiB needed "
    "to retry. Reduce per_device_train_batch_size or max_length, use ZeRO-3, "
    "or request more GPUs."
)


def _oom_capacity_gib(job: PostTrainingJob) -> Optional[float]:
    """Return the smallest assigned GPU's capacity, the one that ran out first."""
    sizes = [
        assignment["memory_bytes"] / GIB
        for assignment in _job_assignments(job)
        if assignment.get("memory_bytes")
    ]
    return min(sizes) if sizes else None


def _current_floor_gib(job: PostTrainingJob) -> int:
    if job.min_gpu_memory_gib:
        return job.min_gpu_memory_gib
    floors = [
        assignment.get("required_memory_gib") or 0
        for assignment in _job_assignments(job)
    ]
    return max(floors, default=0)


async def _attempt_peak_gib(
    session: SessionDep, job: PostTrainingJob, report: PostTrainingWorkerReport
) -> Optional[float]:
    stored = await session.scalar(
        select(func.max(PostTrainingMetric.value)).where(
            PostTrainingMetric.job_id == job.id,
            PostTrainingMetric.attempt == report.attempt,
            PostTrainingMetric.name == PEAK_RESERVED_METRIC,
        )
    )
    values = [stored] if stored is not None else []
    values += [
        metric.value for metric in report.metrics if metric.name == PEAK_RESERVED_METRIC
    ]
    return max(values, default=None)


async def _larger_gpus_exist(
    session: SessionDep, job: PostTrainingJob, floor_gib: int, worker_id
) -> bool:
    """Whether some training Worker has ``gpu_count`` pinnable GPUs of the floor.

    Occupancy and current Worker health are ignored: the requeued job waits
    for such GPUs instead of failing while they are busy or briefly offline.

    Args:
        session: The database session.
        job: The job that ran out of memory.
        floor_gib: The per-GPU floor of the next attempt.
        worker_id: The only Worker to consider, or ``None`` for the cluster.
    """
    statement = select(Worker).where(
        Worker.cluster_id == job.cluster_id, col(Worker.deleted_at).is_(None)
    )
    if worker_id is not None:
        statement = statement.where(Worker.id == worker_id)
    for worker in (await session.exec(statement)).all():
        if not _training_worker(worker):
            continue
        fitting = {"bf16_gib": 0, "fp32_gib": 0}
        for device in pinnable_training_devices(worker):
            if _device_memory(device) >= floor_gib * GIB:
                fitting[_estimate_precision(device)] += 1
        if max(fitting.values()) >= (job.gpu_count or 1):
            return True
    return False


async def _handle_oom(
    session: SessionDep, job: PostTrainingJob, report: PostTrainingWorkerReport
) -> bool:
    """Requeue an out-of-memory attempt on larger GPUs while retries remain.

    The new per-GPU floor is 1.25x the larger of the previous floor and the
    attempt's measured reserved peak, and always above the GPU that ran out.
    A job with a committed checkpoint stays on its Worker, whose volume holds
    the checkpoint the next attempt resumes from.

    Returns:
        ``True`` when the job was requeued or failed for lack of larger GPUs;
        ``False`` leaves the ordinary failure handling to the caller.
    """
    capacity = _oom_capacity_gib(job)
    if capacity is not None:
        job.oom_gpu_memory_gib = max(job.oom_gpu_memory_gib or 0, math.ceil(capacity))
    if job.oom_retries >= job.oom_retry_limit:
        return False
    peak = await _attempt_peak_gib(session, job, report)
    base = max(_current_floor_gib(job), peak or 0)
    if capacity is None and not base:
        # Nothing tells how much memory the next attempt needs.
        return False
    floor = math.ceil(base * _OOM_FLOOR_GROWTH)
    if capacity is not None:
        floor = max(floor, math.ceil(capacity) + 1)
    # Without a checkpoint, or with one in shared storage, the next attempt
    # may start on any Worker.
    portable = await checkpoint_portable(session, job)
    pinned = job.worker_id if job.checkpoint and not portable else None
    if floor > _MAX_GPU_FLOOR_GIB or not await _larger_gpus_exist(
        session, job, floor, pinned
    ):
        job.state = "failed"
        job.error_category = "oom"
        advice = NO_LARGER_GPU_ERROR.format(
            scope=(
                "on the Worker holding the checkpoint" if pinned else "in the cluster"
            ),
            floor=floor,
        )
        job.error = f"{advice}\n{report.error}" if report.error else advice
        job.artifact = None
        return True
    where = f"{capacity:.1f} GiB GPU" if capacity is not None else "its GPU"
    note = f"Out of GPU memory on {where}; requeued with a {floor} GiB per-GPU floor"
    if peak is not None:
        note += f" (measured peak {peak:.1f} GiB reserved)"
    if job.checkpoint and portable:
        note += f"; resumes from {job.checkpoint} in shared storage"
    elif job.checkpoint:
        note += f"; resumes from {job.checkpoint} on the same worker"
    job.state = "queued"
    job.worker_id = pinned
    job.oom_retries += 1
    job.min_gpu_memory_gib = floor
    job.retry_note = note
    if isinstance(job.resource_estimate, dict):
        job.resource_estimate = {
            **job.resource_estimate,
            "assumptions": [*job.resource_estimate.get("assumptions", []), note],
        }
    job.error = None
    job.error_category = None
    job.artifact = None
    job.assigned_gpu = None
    job.assigned_gpus = None
    job.heartbeat_at = None
    job.started_at = None
    return True


def _reported_category(report: PostTrainingWorkerReport) -> Optional[str]:
    if report.state == "failed":
        return report.error_category or "unknown"
    if report.state == "cancelled":
        return report.error_category
    return None


def _archive_path(job: PostTrainingJob) -> Path:
    return artifact_archive_path(job)


async def _output_assignment(
    session: SessionDep, principal: Principal, worker_id: int, job_id: int, attempt: int
) -> PostTrainingJob:
    worker = await _worker(session, principal, worker_id)
    job = await _job(session, job_id, lock=True)
    _assert_assignment(job, worker, attempt)
    return job


@worker_router.post(
    "/worker/outputs", response_model=PostTrainingOutputUploads, status_code=201
)
async def register_training_output(
    payload: PostTrainingOutputRegister,
    session: SessionDep,
    principal: _WorkerPrincipal,
):
    """Register a checkpoint or artifact and hand out presigned upload URLs.

    The response holds credentials: it is returned only to this Worker.
    """
    if get_object_store() is None:
        raise ConflictException(message="Output storage is not configured")
    job = await _output_assignment(
        session, principal, payload.worker_id, payload.job_id, payload.attempt
    )
    return await register_output(session, job, payload)


@worker_router.post(
    "/worker/outputs/{output_id}/complete", response_model=PostTrainingOutputPublic
)
async def complete_training_output(
    output_id: int,
    payload: PostTrainingOutputComplete,
    session: SessionDep,
    principal: _WorkerPrincipal,
):
    """Verify the uploaded objects of a registered output and mark it ready."""
    if get_object_store() is None:
        raise ConflictException(message="Output storage is not configured")
    job = await _output_assignment(
        session, principal, payload.worker_id, payload.job_id, payload.attempt
    )
    return await complete_output(session, job, output_id, payload)


def _promote_archive(temporary: Path, destination: Path) -> int:
    if destination.is_file():
        with temporary.open("rb") as incoming, destination.open("rb") as stored:
            if (
                file_digest(incoming, "sha256").digest()
                != file_digest(stored, "sha256").digest()
            ):
                raise ConflictException(
                    message="An attempt's uploaded artifact is immutable"
                )
    else:
        temporary.replace(destination)
    return destination.stat().st_size


async def _write_upload(request: Request, path: Path) -> None:
    size = 0
    async with aiofiles.open(path, "wb") as stream:
        async for chunk in request.stream():
            size += len(chunk)
            if size > _ARTIFACT_BYTES:
                raise InvalidException(
                    message="Training artifact exceeds the 256 MiB limit"
                )
            await stream.write(chunk)
    if not is_zipfile(path):
        raise InvalidException(message="Training artifact is not a ZIP archive")


@worker_router.post("/worker/artifact")
async def upload_training_artifact(
    request: Request,
    session: SessionDep,
    principal: _WorkerPrincipal,
    worker_id: Annotated[int, Query(gt=0)],
    job_id: Annotated[int, Query(gt=0)],
    attempt: Annotated[int, Query(gt=0)],
):
    principal_id = _worker_credential(principal)
    worker = await _lock_worker(session, principal_id, worker_id)
    job = await _job(session, job_id)
    _assert_assignment(job, worker, attempt)
    if job.state not in ("claimed", "running"):
        raise ConflictException(message="Training attempt cannot accept an artifact")
    if request.headers.get("content-type", "").split(";")[0] != "application/zip":
        raise InvalidException(message="Training artifacts must use application/zip")
    destination = _archive_path(job)
    # Release the Worker row lock while streaming a potentially large body.
    await session.rollback()
    destination.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=destination.parent, delete=False) as tmp:
        temporary = Path(tmp.name)
    try:
        await _write_upload(request, temporary)
        worker = await _lock_worker(session, principal_id, worker_id)
        job = await _job(session, job_id, lock=True)
        _assert_assignment(job, worker, attempt)
        if job.state not in ("claimed", "running"):
            raise ConflictException(
                message="Training attempt no longer accepts artifacts"
            )
        size = await run_in_threadpool(_promote_archive, temporary, destination)
        await session.commit()
    finally:
        temporary.unlink(missing_ok=True)
    return {"size_bytes": size}


@router.get("/jobs/{job_id}/artifact", response_class=FileResponse)
async def download_training_artifact(
    job_id: int, session: SessionDep, ctx: TenantContextDep
):
    job = await _visible_job(session, ctx, job_id)
    if job.state != "succeeded" or not job.artifact:
        raise NotFoundException(message="Training artifact not found")
    stored = await ready_artifact(session, job)
    if stored is not None:
        # The presigned URL goes only to this caller and is never logged.
        return RedirectResponse(
            artifact_download_url(job, stored),
            status_code=307,
            headers={"Cache-Control": "private, no-store"},
        )
    path = _archive_path(job)
    if not path.is_file():
        raise NotFoundException(message="Training artifact not found")
    return FileResponse(
        path,
        media_type="application/zip",
        filename=f"training-{job.id}-{job.attempt}.zip",
    )
