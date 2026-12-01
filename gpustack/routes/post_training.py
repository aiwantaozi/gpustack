"""REST endpoints for dedicated-worker post-training jobs."""

import os
from hashlib import file_digest
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Annotated, Optional
from zipfile import is_zipfile

import aiofiles
from fastapi import APIRouter, Depends, Query, Request
from fastapi.responses import FileResponse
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
    OpdOptions,
    PostTrainingClaim,
    PostTrainingClaimRequest,
    PostTrainingDataset,
    PostTrainingDatasetCreate,
    PostTrainingDatasetInput,
    PostTrainingDatasetPublic,
    PostTrainingJob,
    PostTrainingJobCreate,
    PostTrainingJobPublic,
    PostTrainingMetric,
    PostTrainingRecipe,
    PostTrainingWorkerReport,
    TrainingMetricPublic,
    TrainingTrajectoryEvent,
)
from gpustack.schemas.principals import Principal, PrincipalType
from gpustack.schemas.workers import Worker, WorkerStateEnum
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


def _teacher_model() -> Optional[str]:
    return os.getenv("GPUSTACK_POST_TRAINING_TEACHER_MODEL_ID", "").strip() or None


def _enabled_recipes() -> dict[str, str]:
    selected = {
        recipe.strip()
        for recipe in os.getenv("GPUSTACK_POST_TRAINING_RECIPES", "sft-lora").split(",")
    }
    if "opd" in selected and not _teacher_model():
        selected.remove("opd")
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
            select(Worker).where(Worker.id == worker_id).with_for_update()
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
            recipe["teacher_model_id"] = _teacher_model()
            recipe["opd_options"] = OpdOptions().model_dump()
        recipes.append(recipe)
    return recipes


@router.get("/datasets", response_model=list[PostTrainingDatasetPublic])
async def list_training_datasets(
    session: SessionDep,
    ctx: TenantContextDep,
    offset: _Offset = 0,
    limit: _Limit = 100,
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
                PostTrainingDataset.sources,
            )
        )
        .order_by(col(PostTrainingDataset.id).desc())
        .offset(offset)
        .limit(limit)
    )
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


@router.get("/datasets/{dataset_id}/preview", response_model=DatasetPreview)
async def preview_training_dataset(
    dataset_id: int,
    session: SessionDep,
    ctx: TenantContextDep,
    split: DatasetSplit = "rows",
    offset: _Offset = 0,
    limit: Annotated[int, Query(ge=1, le=20)] = 10,
):
    rows_column = getattr(PostTrainingDataset, split)
    dataset = (
        await session.exec(
            select(PostTrainingDataset)
            .where(
                PostTrainingDataset.id == dataset_id,
                col(PostTrainingDataset.deleted_at).is_(None),
                *tenant_list_conditions(ctx, PostTrainingDataset),
            )
            .options(
                load_only(
                    PostTrainingDataset.id,
                    PostTrainingDataset.owner_principal_id,
                    PostTrainingDataset.sources,
                    rows_column,
                )
            )
        )
    ).first()
    assert_resource_visible(
        ctx, dataset, not_found_message="Training dataset not found"
    )
    rows = getattr(dataset, split)
    return DatasetPreview(
        total=len(rows),
        rows=rows[offset : offset + limit],
        source=(dataset.sources or {}).get(split),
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


@router.post("/jobs", response_model=PostTrainingJobPublic, status_code=201)
async def create_training_job(
    payload: PostTrainingJobCreate, session: SessionDep, ctx: TenantContextDep
):
    if payload.recipe not in _enabled_recipes():
        raise InvalidException(message="Training recipe is not enabled")
    models = _configured_models(payload.recipe)
    model = payload.model_id if payload.model_id is not None else models[0]
    if model not in models:
        raise InvalidException(
            message="Choose a base model configured for this training recipe"
        )
    dataset = await session.get(PostTrainingDataset, payload.dataset_id)
    assert_resource_visible(
        ctx, dataset, not_found_message="Training dataset not found"
    )
    _validate_job_dataset(payload.recipe, dataset.rows, dataset.validation_rows)
    owner = ctx.current_principal_id or dataset.owner_principal_id
    cluster = await _target_cluster(session, ctx, payload.cluster_id, owner)
    name = payload.name.strip()
    if not name:
        raise InvalidException(message="Job name must not be blank")
    opd_options = None
    if payload.recipe == "opd":
        opd_options = (payload.opd_options or OpdOptions()).model_dump()
    return await _saved(
        session,
        PostTrainingJob(
            name=name,
            dataset_id=payload.dataset_id,
            cluster_id=cluster.id,
            owner_principal_id=owner,
            recipe=payload.recipe,
            model_id=model,
            teacher_model_id=_teacher_model() if payload.recipe == "opd" else None,
            opd_options=opd_options,
            max_steps=payload.max_steps,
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


async def _claim_payload(session: SessionDep, job: PostTrainingJob) -> dict:
    dataset = await session.get(PostTrainingDataset, job.dataset_id)
    return {
        **job.model_dump(),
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


@worker_router.post("/worker/claim", response_model=Optional[PostTrainingClaim])
async def claim_training_job(
    payload: PostTrainingClaimRequest, session: SessionDep, principal: _WorkerPrincipal
):
    worker = await _worker(session, principal, payload.worker_id)
    current = (
        await session.exec(
            select(PostTrainingJob).where(
                PostTrainingJob.worker_id == worker.id,
                col(PostTrainingJob.state).in_(_ACTIVE),
            )
        )
    ).first()
    if current:
        return await _claim_payload(session, current)
    if (
        not _training_worker(worker)
        or worker.unreachable
        or worker.state != WorkerStateEnum.READY
    ):
        return None
    if await _busy_with_inference(session, worker):
        return None
    statement = (
        select(PostTrainingJob)
        .where(
            PostTrainingJob.cluster_id == worker.cluster_id,
            PostTrainingJob.state == "queued",
            (col(PostTrainingJob.worker_id).is_(None))
            | (PostTrainingJob.worker_id == worker.id),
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
    await _saved(session, job)
    return await _claim_payload(session, job)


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
    if report.checkpoint is not None:
        job.checkpoint = report.checkpoint
    if job.state == "cancelling":
        if report.state in _TERMINAL:
            job.state = "cancelled"
    else:
        job.state = report.state
        job.artifact = report.artifact if report.state == "succeeded" else None
        job.error = report.error if report.state == "failed" else None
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
