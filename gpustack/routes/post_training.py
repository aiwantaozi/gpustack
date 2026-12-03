"""REST endpoints for dedicated-worker post-training jobs."""

import json
import os
from datetime import datetime, timezone
from hashlib import file_digest
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Annotated, Optional
from zipfile import is_zipfile

import aiofiles
from fastapi import APIRouter, Depends, Query, Request
from fastapi.responses import FileResponse, PlainTextResponse, Response
from starlette.concurrency import run_in_threadpool
from sqlalchemy.orm import load_only
from sqlmodel import col, select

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
    PostTrainingDataset,
    PostTrainingDatasetCreate,
    PostTrainingDatasetInput,
    PostTrainingDatasetPublic,
    PostTrainingDatasetUpdate,
    PostTrainingJob,
    PostTrainingJobClaimRequest,
    PostTrainingJobCreate,
    PostTrainingJobPublic,
    PostTrainingMetric,
    PostTrainingRecipe,
    PostTrainingWorkerReport,
    TrainingGPUAssignment,
    TrainingMetricPublic,
    TrainingModelSource,
    TrainingQueueReason,
    TrainingTrajectoryEvent,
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
from gpustack.server.post_training_sizing import compute_job_estimate
from gpustack.utils.gpu import compare_compute_capability
from gpustack.utils.post_training import (
    GIB,
    pinnable_training_devices,
    training_cuda_devices,
    training_gpu_memory_bytes,
)

_ACTIVE = ("claimed", "running", "cancelling")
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


def _validate_job_dataset(
    recipe: str, rows: list[dict], validation_rows: list[dict]
) -> None:
    for split, records in (("train", rows), ("validation", validation_rows)):
        for idx, row in enumerate(records, 1):
            last_role = row["messages"][-1]["role"]
            if recipe == "sft-lora" and last_role != "assistant":
                raise InvalidException(
                    message=f"SFT {split} record {idx} must end with an assistant message"
                )
            if recipe in ("grpo", "agentic-grpo", "opd", "dpo") and last_role != "user":
                raise InvalidException(
                    message=f"{recipe.upper()} {split} record {idx} must end "
                    "with a user message"
                )
            if (
                recipe in ("grpo", "agentic-grpo")
                and not (row.get("answer") or "").strip()
            ):
                raise InvalidException(
                    message=f"{recipe.upper()} {split} record {idx} needs a reference answer"
                )
            if recipe == "agentic-grpo":
                _validate_agentic_record(row, split, idx)
            if recipe == "dpo":
                chosen = (row.get("chosen") or "").strip()
                rejected = (row.get("rejected") or "").strip()
                if not chosen or not rejected or chosen == rejected:
                    raise InvalidException(
                        message=(
                            f"DPO {split} record {idx} needs distinct "
                            "chosen and rejected responses"
                        )
                    )


def _validate_agentic_record(row: dict, split: str, index: int) -> None:
    answer = row["answer"].strip()
    facts = row.get("facts") or {}
    if not facts:
        raise InvalidException(
            message=f"Agentic GRPO {split} record {index} needs tool facts"
        )
    if len(row["answer"]) > 4096 or not any(
        text.strip() == answer for text in facts.values()
    ):
        raise InvalidException(
            message=f"Agentic GRPO {split} record {index} needs the reference in a fact"
        )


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
        recipe = {"id": key, "name": name, "model_id": models[0], "model_ids": models}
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
    return (await session.exec(statement)).all()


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
        statement = statement.with_for_update().execution_options(
            populate_existing=True
        )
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
        columns=(PostTrainingDataset.sources, getattr(PostTrainingDataset, split)),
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
        session, ctx, dataset_id, columns=(getattr(PostTrainingDataset, split),)
    )
    rows = getattr(dataset, split)
    if not rows:
        raise NotFoundException(message="Training dataset split is empty")
    split_name = {
        "rows": "training",
        "validation_rows": "validation",
        "evaluation_rows": "evaluation",
    }[split]
    filename = f"dataset-{dataset_id}-{split_name}.jsonl"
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
    dataset = PostTrainingDataset(
        **payload.model_dump(mode="json", exclude={"name"}),
        name=name,
        owner_principal_id=ctx.current_principal_id,
        row_count=len(payload.rows),
        validation_row_count=len(payload.validation_rows),
        evaluation_row_count=len(payload.evaluation_rows),
    )
    return await _saved(session, dataset)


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
    return await _saved(session, dataset)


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
    return (await session.exec(statement)).all()


async def _job_resource_estimate(
    session, ctx, cluster_id, payload, model, teacher, options, dataset, owner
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
    rows, validation_rows = dataset.rows, dataset.validation_rows or []
    # Release the read transaction before Hub requests or CPU tokenizer work.
    for worker in workers:
        session.expunge(worker)
    await session.commit()
    return await compute_job_estimate(
        session,
        payload=payload,
        model=model,
        teacher=teacher,
        options=options,
        workers=workers,
        rows=rows,
        validation_rows=validation_rows,
        owner_id=owner,
        cluster_id=cluster_id,
    )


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
    _validate_job_dataset(payload.recipe, dataset.rows, dataset.validation_rows)
    owner = ctx.current_principal_id or dataset.owner_principal_id
    cluster = await _target_cluster(session, ctx, payload.cluster_id, owner)
    name = payload.name.strip()
    if not name:
        raise InvalidException(message="Job name must not be blank")
    opd_options = None
    dpo_options = None
    if payload.recipe == "opd":
        opd_options = (payload.opd_options or OpdOptions()).model_dump()
    elif payload.recipe == "dpo":
        dpo_options = (payload.dpo_options or DpoOptions()).model_dump()
    cluster_id = cluster.id
    estimate = None
    if automatic:
        estimate = await _job_resource_estimate(
            session,
            ctx,
            cluster_id,
            payload,
            model,
            teacher,
            opd_options or dpo_options,
            dataset,
            owner,
        )
        # Recheck archive/ownership under lock after the bounded metadata lookup.
        await require_active_training_dataset(session, ctx, payload.dataset_id)
        await _target_cluster(session, ctx, cluster_id, owner)
    return await _saved(
        session,
        PostTrainingJob(
            name=name,
            dataset_id=payload.dataset_id,
            cluster_id=cluster_id,
            owner_principal_id=owner,
            recipe=payload.recipe,
            model_id=model,
            model_source=payload.model_source,
            teacher_model_id=teacher,
            teacher_model_source=payload.teacher_model_source,
            opd_options=opd_options,
            dpo_options=dpo_options,
            max_steps=payload.max_steps,
            min_gpu_memory_gib=payload.min_gpu_memory_gib,
            resource_estimate=estimate,
        ),
    )


@router.get("/jobs/{job_id}", response_model=PostTrainingJobPublic)
async def get_training_job(job_id: int, session: SessionDep, ctx: TenantContextDep):
    job = await _visible_job(session, ctx, job_id)
    count = await session.scalar(
        select(PostTrainingDataset.evaluation_row_count).where(
            PostTrainingDataset.id == job.dataset_id
        )
    )
    public = PostTrainingJobPublic.model_validate(job, from_attributes=True)
    public.evaluation_row_count = count
    if job.state == "queued":
        public.queue_reason = await _queue_reason(session, job)
    return public


@router.post("/jobs/{job_id}/cancel", response_model=PostTrainingJobPublic)
async def cancel_training_job(job_id: int, session: SessionDep, ctx: TenantContextDep):
    job = await _visible_job(session, ctx, job_id, lock=True)
    if job.state == "queued":
        job.state = "cancelled"
    elif job.state in _ACTIVE:
        job.state = "cancelling"
    elif job.state != "cancelled":
        raise ConflictException(message="A terminal training job cannot be cancelled")
    return await _saved(session, job)


@router.post("/jobs/{job_id}/resume", response_model=PostTrainingJobPublic)
async def resume_training_job(job_id: int, session: SessionDep, ctx: TenantContextDep):
    job = await _visible_job(session, ctx, job_id, lock=True)
    if job.state == "queued" and job.checkpoint and job.worker_id:
        return job
    if (
        job.state not in ("failed", "cancelled")
        or not job.checkpoint
        or not job.worker_id
    ):
        raise ConflictException(
            message="A stopped job with a committed checkpoint is required"
        )
    job.state = "queued"
    job.error = None
    job.artifact = None
    job.assigned_gpu = None
    # Checkpoints are on the previous Worker's persistent volume.
    return await _saved(session, job)


@router.get("/jobs/{job_id}/metrics", response_model=list[TrainingMetricPublic])
async def get_training_metrics(job_id: int, session: SessionDep, ctx: TenantContextDep):
    await _visible_job(session, ctx, job_id)
    statement = select(PostTrainingMetric).where(PostTrainingMetric.job_id == job_id)
    statement = statement.order_by(PostTrainingMetric.attempt, PostTrainingMetric.seq)
    return (await session.exec(statement)).all()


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


async def _claim_payload(session: SessionDep, job: PostTrainingJob) -> dict:
    dataset = await session.get(PostTrainingDataset, job.dataset_id)
    return {
        **job.model_dump(),
        "model_revision": _planned_revision(job, "model_weights"),
        "teacher_model_revision": _planned_revision(job, "teacher_weights"),
        # The Worker/runner contract enforces the frozen floor for this attempt.
        "min_gpu_memory_gib": job.min_gpu_memory_gib
        or (job.assigned_gpu or {}).get("required_memory_gib"),
        "dataset": PostTrainingDatasetInput(
            id=dataset.id,
            rows=dataset.rows,
            validation_rows=dataset.validation_rows,
        ),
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


async def _queue_reason(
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
    if _needs_training_gpu_assignment(job):
        pinnable = [(worker, pinnable_training_devices(worker)) for worker in cuda]
        if not any(devices for _, devices in pinnable):
            return "gpu_pinning_unavailable"
        cuda = [
            worker
            for worker, devices in pinnable
            if any(_fits_training_gpu(job, device) for device in devices)
        ]
        if not cuda:
            return "insufficient_gpu_memory"
    available = [
        worker.id for worker in cuda if not await _busy_with_inference(session, worker)
    ]
    if not available:
        return "inference_busy"
    busy = (
        await session.exec(
            select(col(PostTrainingJob.worker_id))
            .where(
                col(PostTrainingJob.worker_id).in_(available),
                col(PostTrainingJob.state).in_(_ACTIVE),
            )
            .distinct()
        )
    ).all()
    if len(busy) == len(available):
        return "training_busy"
    return "waiting_for_assignment"


@worker_router.post("/worker/claim", response_model=Optional[PostTrainingClaim])
async def claim_training_job(
    payload: PostTrainingJobClaimRequest,
    session: SessionDep,
    principal: _WorkerPrincipal,
):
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
        if current.assigned_gpu is not None and not payload.supports_gpu_pinning:
            return None
        return await _claim_payload(session, current)
    if (
        not _training_worker(worker)
        or worker.unreachable
        or worker.state != WorkerStateEnum.READY
        or not training_cuda_devices(worker)
    ):
        return None
    if await _busy_with_inference(session, worker):
        return None
    devices = pinnable_training_devices(worker) if payload.supports_gpu_pinning else []
    statement = (
        select(PostTrainingJob)
        .where(
            PostTrainingJob.cluster_id == worker.cluster_id,
            PostTrainingJob.state == "queued",
            (col(PostTrainingJob.worker_id).is_(None))
            | (PostTrainingJob.worker_id == worker.id),
            _eligible_training_resources(devices),
        )
        .order_by(PostTrainingJob.id)
        .limit(1)
        .with_for_update()
    )
    job = (await session.exec(statement)).first()
    if job is None or job.state != "queued":
        return None
    job.worker_id = worker.id
    job.attempt += 1
    job.state = "claimed"
    job.assigned_gpu = _training_gpu_assignment(job, devices)
    await _saved(session, job)
    return await _claim_payload(session, job)


def _training_gpu_assignment(
    job: PostTrainingJob, devices: list[GPUDeviceStatus]
) -> dict | None:
    if not _needs_training_gpu_assignment(job):
        return None
    # Prefer the smallest device that meets the declared capacity.
    device = min(
        (device for device in devices if _fits_training_gpu(job, device)),
        key=lambda device: (training_gpu_memory_bytes(device), device.index),
    )
    return TrainingGPUAssignment(
        index=device.index,
        uuid=device.uuid,
        name=device.name,
        memory_bytes=training_gpu_memory_bytes(device),
        required_memory_gib=(
            _device_floor_gib(job, device) if job.min_gpu_memory_gib is None else None
        ),
    ).model_dump()


def _assert_assignment(job: PostTrainingJob, worker: Worker, attempt: int) -> None:
    if job.worker_id != worker.id or job.cluster_id != worker.cluster_id:
        raise NotFoundException(message="Training assignment not found")
    if job.attempt != attempt or job.state == "queued":
        raise ConflictException(message="The training attempt is no longer active")


async def _append_metrics(
    session: SessionDep, job: PostTrainingJob, report: PostTrainingWorkerReport
) -> None:
    if not report.metrics:
        return
    existing = {
        row.seq: (row.step, row.name, row.value)
        for row in (
            await session.exec(
                select(PostTrainingMetric).where(
                    PostTrainingMetric.job_id == job.id,
                    PostTrainingMetric.attempt == report.attempt,
                )
            )
        ).all()
    }
    for idx, metric in enumerate(report.metrics, 1):
        seq = metric.seq if metric.seq is not None else idx
        value = (metric.step, metric.name, metric.value)
        if seq in existing:
            if existing[seq] != value:
                raise ConflictException(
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
        raise ConflictException(message="Reported trajectory events are immutable")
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
        and not _archive_path(job).is_file()
    ):
        raise ConflictException(
            message="Upload the training artifact before reporting success"
        )
    await _append_metrics(session, job, report)
    if report.trajectories:
        await run_in_threadpool(_save_trajectories, job, report)
    if report.logs:
        await run_in_threadpool(
            _save_training_log, _training_log_path(job.id, job.attempt), report.logs
        )
    if report.checkpoint is not None:
        job.checkpoint = report.checkpoint
    if job.state == "cancelling":
        if report.state in _TERMINAL:
            job.state = "cancelled"
    else:
        job.state = report.state
        job.artifact = report.artifact if report.state == "succeeded" else None
        job.error = report.error if report.state == "failed" else None
    if job.state == "succeeded" and job.assigned_gpu and report.calibration_runtime:
        job.assigned_gpu = {
            **job.assigned_gpu,
            "calibration_runtime": report.calibration_runtime.model_dump(),
        }
    return await _saved(session, job)


def _archive_path(job: PostTrainingJob) -> Path:
    root = Path(get_global_config().data_dir) / "post-training-artifacts"
    return root / str(job.id) / f"{job.attempt}.zip"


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
    path = _archive_path(job)
    if job.state != "succeeded" or not job.artifact or not path.is_file():
        raise NotFoundException(message="Training artifact not found")
    return FileResponse(
        path,
        media_type="application/zip",
        filename=f"training-{job.id}-{job.attempt}.zip",
    )
