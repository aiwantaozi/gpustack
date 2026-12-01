"""Create a dedicated vLLM deployment from a completed training attempt."""

from fastapi import APIRouter, Depends
from sqlmodel import col, select
from starlette.concurrency import run_in_threadpool

from gpustack.api.exceptions import ConflictException, NotFoundException
from gpustack.policies.worker_filters.label_matching_filter import label_matching
from gpustack.routes import models
from gpustack.routes.post_training import (
    _archive_path,
    _require_enabled,
    _require_user,
    _visible_job,
)
from gpustack.routes.post_training_candidates import _cluster
from gpustack.schemas.clusters import Cluster
from gpustack.schemas.model_routes import effective_route_name
from gpustack.schemas.models import BackendEnum, LoraListEntry, ModelCreate, SourceEnum
from gpustack.schemas.post_training import PostTrainingJob, _validate_model_reference
from gpustack.schemas.post_training_deployment import (
    PostTrainingDeploymentCreate,
    PostTrainingDeploymentPublic,
    PostTrainingDeploymentReadiness,
)
from gpustack.schemas.principals import Principal, platform_principal_id
from gpustack.schemas.workers import Worker, WorkerStateEnum
from gpustack.server.deps import SessionDep, TenantContextDep
from gpustack.server.post_training_candidates import (
    CANDIDATE_WORKER_LABEL,
    StagedAdapter,
    candidate_root,
    stage_adapter,
)
from gpustack.utils.lora_model_source import lora_route_name_for

router = APIRouter(dependencies=[Depends(_require_enabled), Depends(_require_user)])
_PATH = "/jobs/{job_id}/deployment"
_ADAPTER_NAME = "trained"
_WORKER_SELECTOR = {CANDIDATE_WORKER_LABEL: "enabled"}


async def _deployment_job(
    session: SessionDep, ctx: TenantContextDep, job_id: int, *, lock: bool = False
) -> tuple[PostTrainingJob, Cluster | None]:
    job = await _visible_job(session, ctx, job_id, lock=lock)
    if job.deleted_at is not None:
        raise NotFoundException(message="Post-training job not found")
    try:
        cluster = await _cluster(session, ctx, job)
    except NotFoundException as exc:
        # The training cluster scopes legacy jobs without an explicit owner.
        if job.owner_principal_id is None and ctx.current_principal_id is not None:
            raise NotFoundException(message="Post-training job not found") from exc
        cluster = None
    return job, cluster


def _require_mounted_base(job: PostTrainingJob) -> None:
    if job.model_source == "modelscope":
        raise ConflictException(
            message="The ModelScope snapshot is private to the training Worker. "
            "Direct deployment requires a shared mounted model snapshot."
        )
    if job.model_source == "huggingface" or (
        job.model_source is None and not job.model_id.startswith("/")
    ):
        raise ConflictException(
            message="The vLLM model download cannot pin the training Hugging Face "
            "revision. Direct deployment requires a shared mounted model snapshot."
        )
    try:
        _validate_model_reference("model", job.model_id, "local_path")
    except ValueError as exc:
        raise ConflictException(
            message="The training base is not a valid mounted model snapshot path."
        ) from exc


def _stage_deployment_adapter(job: PostTrainingJob, *, publish: bool) -> StagedAdapter:
    root = candidate_root()
    if root is None or not root.is_dir():
        raise ConflictException(
            message="Configure the shared adapter mount on the Server before deploying."
        )
    archive = _archive_path(job)
    if archive.is_symlink() or not archive.is_file():
        raise ConflictException(
            message="The current attempt's artifact archive is missing."
        )
    return stage_adapter(
        root=root,
        job_id=job.id,
        attempt=job.attempt,
        model_id=job.model_id,
        archive=archive,
        publish=publish,
    )


async def _deployment_artifact(
    session: SessionDep, job: PostTrainingJob, cluster: Cluster | None, *, publish: bool
) -> StagedAdapter:
    if cluster is None:
        raise ConflictException(
            message="The training cluster is unavailable in this organization."
        )
    if job.state != "succeeded" or job.attempt < 1:
        raise ConflictException(
            message="The current training attempt must have succeeded."
        )
    if not job.artifact:
        raise ConflictException(
            message="The succeeded attempt has no committed LoRA artifact."
        )
    _require_mounted_base(job)

    # This operator label attests that the Worker has the shared adapter mount
    # and the same read-only base snapshot at the training path.
    labels = await session.exec(
        select(Worker.labels).where(
            Worker.cluster_id == cluster.id,
            col(Worker.deleted_at).is_(None),
            Worker.state == WorkerStateEnum.READY,
            col(Worker.unreachable).is_(False),
        )
    )
    if not any(label_matching(_WORKER_SELECTOR, row or {}) for row in labels):
        raise ConflictException(
            message="The training cluster has no ready Worker labeled "
            f"{CANDIDATE_WORKER_LABEL}=enabled for the shared model and adapter mounts."
        )
    return await run_in_threadpool(_stage_deployment_adapter, job, publish=publish)


@router.get(_PATH, response_model=PostTrainingDeploymentReadiness)
async def get_training_deployment(
    job_id: int, session: SessionDep, ctx: TenantContextDep
) -> PostTrainingDeploymentReadiness:
    job, cluster = await _deployment_job(session, ctx, job_id)
    reason = None
    try:
        await _deployment_artifact(session, job, cluster, publish=False)
    except ConflictException as exc:
        reason = exc.message
    return PostTrainingDeploymentReadiness(
        deployable=reason is None,
        reason=reason,
        default_name=f"post-training-{job.id}-{job.attempt}-trained",
        cluster_id=cluster.id if cluster else None,
        cluster_name=cluster.name if cluster else None,
        base_model=job.model_id,
    )


@router.post(_PATH, response_model=PostTrainingDeploymentPublic, status_code=201)
async def create_training_deployment(
    job_id: int,
    payload: PostTrainingDeploymentCreate,
    session: SessionDep,
    ctx: TenantContextDep,
) -> PostTrainingDeploymentPublic:
    job, cluster = await _deployment_job(session, ctx, job_id, lock=True)
    artifact = await _deployment_artifact(session, job, cluster, publish=True)
    platform_org = cluster.owner_principal_id == platform_principal_id()
    owner = (
        None
        if platform_org
        else await session.get(Principal, cluster.owner_principal_id)
    )
    parameters = ["--load-format=safetensors"]
    if payload.gpu_memory_utilization is not None:
        parameters.append(f"--gpu-memory-utilization={payload.gpu_memory_utilization}")
    spec = ModelCreate(
        name=payload.name,
        description=f"LoRA deployment from post-training job {job.id}, attempt {job.attempt}",
        cluster_id=job.cluster_id,
        source=SourceEnum.LOCAL_PATH,
        local_path=job.model_id,
        backend=BackendEnum.VLLM,
        backend_version=payload.backend_version,
        backend_parameters=parameters,
        worker_selector=_WORKER_SELECTOR,
        distributed_inference_across_workers=False,
        enable_model_route=True,
        meta={
            "post_training_artifact": {
                "job_id": job.id,
                "attempt": job.attempt,
                "sha256": artifact.artifact_sha256,
            }
        },
        lora_list=[
            LoraListEntry(
                lora_name=_ADAPTER_NAME,
                source=SourceEnum.LOCAL_PATH,
                local_path=str(artifact.path),
            )
        ],
    )
    model = await models.create_model(session, ctx, spec)
    return PostTrainingDeploymentPublic(
        model_id=model.id,
        model_name=model.name,
        route_name=effective_route_name(
            lora_route_name_for(model.name, _ADAPTER_NAME),
            owner.name if owner else None,
            platform_org,
        ),
    )
