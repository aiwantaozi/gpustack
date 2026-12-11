"""Create a dedicated vLLM deployment from a completed training attempt."""

from pathlib import Path

from fastapi import APIRouter, Depends
from sqlmodel import col, select
from starlette.concurrency import run_in_threadpool

from gpustack.api.exceptions import (
    BadRequestException,
    ConflictException,
    NotFoundException,
)
from gpustack.policies.worker_filters.label_matching_filter import label_matching
from gpustack.routes import models
from gpustack.routes.post_training import (
    _require_enabled,
    _require_user,
    _visible_job,
)
from gpustack.routes.post_training_candidates import _cluster, artifact_release_gate
from gpustack.schemas.clusters import Cluster
from gpustack.schemas.model_routes import (
    AccessPolicyEnum,
    effective_route_name,
    validate_model_route_name,
)
from gpustack.schemas.models import BackendEnum, LoraListEntry, ModelCreate, SourceEnum
from gpustack.schemas.post_training import PostTrainingJob, _validate_model_reference
from gpustack.schemas.post_training_deployment import (
    ARTIFACT_META_KEY,
    PostTrainingDeploymentCreate,
    PostTrainingDeploymentFormCreate,
    PostTrainingDeploymentPublic,
    PostTrainingDeploymentReadiness,
    PostTrainingRouteGate,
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
from gpustack.server.post_training_outputs import training_artifact_archive
from gpustack.utils.command import flatten_to_argv
from gpustack.utils.lora_model_source import lora_route_name_for

router = APIRouter(dependencies=[Depends(_require_enabled), Depends(_require_user)])
_PATH = "/jobs/{job_id}/deployment"
_ADAPTER_NAME = "trained"
_WORKER_SELECTOR = {CANDIDATE_WORKER_LABEL: "enabled"}
_PROTECTED_RUNTIME_OPTIONS = {
    "config",
    "model",
    "model-tag",
    "revision",
    "tokenizer",
    "tokenizer-revision",
    "hf-config-path",
    "hf-overrides",
    "model-impl",
    "trust-remote-code",
    "lora-modules",
    "no-enable-lora",
}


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


def _adapter_root() -> Path:
    root = candidate_root()
    if root is None or not root.is_dir():
        raise ConflictException(
            message="Configure the shared adapter mount on the Server before deploying."
        )
    return root


def _stage_deployment_adapter(
    job: PostTrainingJob, archive: Path, *, publish: bool
) -> StagedAdapter:
    root = _adapter_root()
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
    await run_in_threadpool(_adapter_root)
    # Reads the stored artifact into the server cache when it is not there yet.
    archive = await training_artifact_archive(session, job)
    return await run_in_threadpool(
        _stage_deployment_adapter, job, archive, publish=publish
    )


async def _route_gate(
    session: SessionDep,
    job: PostTrainingJob,
    cluster: Cluster,
    artifact: StagedAdapter,
    *,
    lock: bool = False,
) -> PostTrainingRouteGate:
    candidate, comparison, reason = await artifact_release_gate(
        session, job, cluster, artifact, lock=lock
    )
    return PostTrainingRouteGate(
        passed=reason is None,
        reason=reason,
        candidate_id=candidate.id if candidate else None,
        candidate_version=candidate.version if candidate else None,
        comparison=comparison,
    )


@router.get(_PATH, response_model=PostTrainingDeploymentReadiness)
async def get_training_deployment(
    job_id: int, session: SessionDep, ctx: TenantContextDep
) -> PostTrainingDeploymentReadiness:
    job, cluster = await _deployment_job(session, ctx, job_id)
    reason = None
    try:
        artifact = await _deployment_artifact(session, job, cluster, publish=False)
    except ConflictException as exc:
        reason = exc.message
        route_gate = PostTrainingRouteGate(passed=False, reason=reason)
    else:
        route_gate = await _route_gate(session, job, cluster, artifact)
    return PostTrainingDeploymentReadiness(
        deployable=reason is None,
        reason=reason,
        default_name=f"post-training-{job.id}-{job.attempt}-trained",
        cluster_id=cluster.id if cluster else None,
        cluster_name=cluster.name if cluster else None,
        base_model=job.model_id,
        attempt=job.attempt,
        worker_selector=_WORKER_SELECTOR,
        route_gate=route_gate,
    )


def _legacy_spec(
    job: PostTrainingJob, payload: PostTrainingDeploymentCreate
) -> ModelCreate:
    parameters = ["--load-format=safetensors"]
    if payload.gpu_memory_utilization is not None:
        parameters.append(f"--gpu-memory-utilization={payload.gpu_memory_utilization}")
    return ModelCreate(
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
        enable_model_route=payload.enable_model_route,
    )


def _deployment_parameters(parameters: list[str] | None) -> list[str]:
    params = parameters or []
    try:
        argv = flatten_to_argv(params)
    except ValueError as exc:
        raise BadRequestException(message="Invalid vLLM backend parameters.") from exc
    has_load_format = False
    for i, token in enumerate(argv):
        if not token.startswith("-"):
            continue
        flag, equals, value = token.partition("=")
        flag = flag.lstrip("-").replace("_", "-")
        if flag in _PROTECTED_RUNTIME_OPTIONS:
            raise BadRequestException(
                message=f"--{flag} cannot override the training model or its adapter."
            )
        if flag == "load-format":
            has_load_format = True
            if not equals:
                value = argv[i + 1] if i + 1 < len(argv) else ""
            if value != "safetensors":
                raise BadRequestException(
                    message="The training deployment requires the Safetensors load format."
                )
    return params if has_load_format else ["--load-format=safetensors", *params]


def _native_spec(
    job: PostTrainingJob, payload: PostTrainingDeploymentFormCreate
) -> ModelCreate:
    if payload.attempt != job.attempt:
        raise ConflictException(
            message="The training attempt has changed. Reopen the deployment form."
        )
    spec = payload.deployment
    if spec.cluster_id != job.cluster_id:
        raise BadRequestException(message="Deploy to the training cluster.")
    if spec.source != SourceEnum.LOCAL_PATH or spec.local_path != job.model_id:
        raise BadRequestException(message="Use the mounted training base model.")
    if spec.backend != BackendEnum.VLLM:
        raise BadRequestException(message="The training artifact requires vLLM.")
    if spec.image_name or spec.run_command:
        raise BadRequestException(message="Use the standard vLLM runtime.")
    if (
        spec.roles
        or spec.disaggregation
        or spec.gather
        or spec.distributed_inference_across_workers
    ):
        raise BadRequestException(
            message="The training artifact requires single-worker placement per replica."
        )
    try:
        validate_model_route_name(spec.name)
    except ValueError as exc:
        raise BadRequestException(message=str(exc)) from exc
    worker_selector = spec.worker_selector or {}
    if worker_selector.get(CANDIDATE_WORKER_LABEL, "enabled") != "enabled":
        raise BadRequestException(
            message="The shared adapter requires the "
            f"{CANDIDATE_WORKER_LABEL}=enabled Worker label."
        )
    reserved_names = {_ADAPTER_NAME, lora_route_name_for(spec.name, _ADAPTER_NAME)}
    if any(entry.lora_name.strip() in reserved_names for entry in spec.lora_list or []):
        raise BadRequestException(
            message=f"The adapter name {_ADAPTER_NAME!r} is reserved."
        )
    return spec.model_copy(
        update={
            "backend_parameters": _deployment_parameters(spec.backend_parameters),
            "worker_selector": {**worker_selector, **_WORKER_SELECTOR},
            "distributed_inference_across_workers": False,
            "enable_model_route": bool(spec.enable_model_route),
        }
    )


@router.post(_PATH, response_model=PostTrainingDeploymentPublic, status_code=201)
async def create_training_deployment(
    job_id: int,
    payload: PostTrainingDeploymentFormCreate | PostTrainingDeploymentCreate,
    session: SessionDep,
    ctx: TenantContextDep,
) -> PostTrainingDeploymentPublic:
    job, cluster = await _deployment_job(session, ctx, job_id, lock=True)
    spec = (
        _native_spec(job, payload)
        if isinstance(payload, PostTrainingDeploymentFormCreate)
        else _legacy_spec(job, payload)
    )
    routed = bool(spec.enable_model_route)
    gate = None
    if routed:
        # Check the gate before publishing anything to the shared mount.
        preview = await _deployment_artifact(session, job, cluster, publish=False)
        gate = await _route_gate(session, job, cluster, preview, lock=True)
        if not gate.passed:
            raise ConflictException(
                message="A model route for a training artifact requires its "
                f"candidate to pass the release gate: {gate.reason}. Deploy "
                "without a model route to test the artifact in isolation."
            )
    artifact = await _deployment_artifact(session, job, cluster, publish=True)
    if routed and artifact.artifact_sha256 != preview.artifact_sha256:
        raise ConflictException(
            message="The training artifact changed while deploying. Try again."
        )
    platform_org = cluster.owner_principal_id == platform_principal_id()
    owner = (
        None
        if platform_org or not routed
        else await session.get(Principal, cluster.owner_principal_id)
    )
    record = {
        "job_id": job.id,
        "attempt": job.attempt,
        "sha256": artifact.artifact_sha256,
        "isolated": not routed,
    }
    if gate is not None:
        record["release_gate"] = _gate_reference(gate)
    else:
        # No route exists, and the deployment is visible only to principals
        # granted explicitly.
        spec.enable_model_route = False
        spec.access_policy = AccessPolicyEnum.ALLOWED_PRINCIPALS
    spec.meta = {**(spec.meta or {}), ARTIFACT_META_KEY: record}
    spec.lora_list = [
        LoraListEntry(
            lora_name=_ADAPTER_NAME,
            source=SourceEnum.LOCAL_PATH,
            local_path=str(artifact.path),
        ),
        *(spec.lora_list or []),
    ]
    model = await models.create_model(session, ctx, spec)
    return PostTrainingDeploymentPublic(
        model_id=model.id,
        model_name=model.name,
        route_name=(
            effective_route_name(
                lora_route_name_for(model.name, _ADAPTER_NAME),
                owner.name if owner else None,
                platform_org,
            )
            if routed
            else None
        ),
    )


def _gate_reference(gate: PostTrainingRouteGate) -> dict:
    """The passing comparison a routed deployment was admitted on."""
    comparison = gate.comparison
    return {
        "candidate_id": gate.candidate_id,
        "candidate_version": gate.candidate_version,
        "policy": comparison.policy,
        "paired": comparison.paired,
        "b": comparison.b,
        "c": comparison.c,
        "p_value": comparison.p_value,
        "diff": comparison.diff,
        "ci95": comparison.ci95,
    }
