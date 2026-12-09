"""Isolated deployment, held-out scoring and explicit route promotion."""

import sys
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, Depends, Query
from sqlmodel import col, select
from starlette.concurrency import run_in_threadpool

from gpustack import envs

from gpustack.api.exceptions import (
    ConflictException,
    InvalidException,
    NotFoundException,
)
from gpustack.api.tenant import assert_resource_visible
from gpustack.routes import model_routes, models
from gpustack.routes.post_training import (
    _archive_path,
    _require_enabled,
    _require_user,
    _visible_job,
)
from gpustack.schemas.clusters import Cluster
from gpustack.schemas.model_routes import (
    AccessPolicyEnum,
    ModelRoute,
    ModelRouteTarget,
    ModelRouteTargetUpdateItem,
)
from gpustack.schemas.models import (
    BackendEnum,
    Model,
    ModelConfigSnapshot,
    ModelCreate,
    ModelInstance,
    ModelInstanceLaunchIdentity,
    SourceEnum,
    get_backend,
)
from gpustack.schemas.post_training import PostTrainingDataset, PostTrainingJob
from gpustack.schemas.post_training_candidates import (
    CandidateBind,
    CandidateCompare,
    CandidateEvaluationPublic,
    CandidateGateThresholds,
    EvaluationOutcome,
    CandidatePublic,
    CandidateRouteChange,
    PostTrainingCandidate,
)
from gpustack.schemas.workers import Worker, WorkerStateEnum
from gpustack.server.deps import SessionDep, TenantContextDep
from gpustack.server.post_training_candidates import (
    CANDIDATE_WORKER_LABEL,
    GATE_POLICY,
    MINIMUM_CASES,
    ScoringInstance,
    StagedAdapter,
    adapter_fingerprint,
    bind_minimum_cases,
    candidate_root,
    case_digest,
    document_digest,
    maximum_cases,
    release_gate,
    score_cases,
    stage_adapter,
)
from gpustack.server.post_training_dataset_store import (
    held_out_cases_for,
    resolve_job_version,
)
from gpustack.server.post_training_evaluation import evaluation_page
from gpustack.server.post_training_inference import worker_scoring_endpoint
from gpustack.server.services import ModelRouteService
from gpustack.utils.command import flatten_to_argv, is_parameter_key
from gpustack.utils.model_instance_workers import model_instance_endpoints

router = APIRouter(dependencies=[Depends(_require_enabled), Depends(_require_user)])
_PATH = "/jobs/{job_id}/candidate"
_MODEL_CONFIG = {
    "name",
    "owner_principal_id",
    "cluster_id",
    "source",
    "local_path",
    "lora_list",
    "env",
    "backend",
    "backend_parameters",
    "backend_version",
    "image_name",
    "run_command",
    "roles",
    "disaggregation",
    "extended_kv_cache",
    "speculative_config",
    "gpu_selector",
    "gpu_type_selector",
    "worker_selector",
    "distributed_inference_across_workers",
    "gather",
    "scaling_schedule",
}
_TARGET_CONFIG = {
    "id",
    "name",
    "route_id",
    "route_name",
    "model_id",
    "provider_id",
    "weight",
    "overridden_model_name",
    "fallback_status_codes",
    "max_running_requests",
}
_ROUTE_CONFIG = {"id", "name", "owner_principal_id", "access_policy", "generic_proxy"}
_UNSAFE_FLAGS = {
    "model",
    "served-model-name",
    "tokenizer",
    "tokenizer-revision",
    "revision",
    "lora-modules",
    "enable-lora",
    "model-impl",
    "hf-overrides",
    "trust-remote-code",
}


def gate_thresholds() -> CandidateGateThresholds:
    return CandidateGateThresholds(
        policy=GATE_POLICY,
        minimum_pairs=envs.POST_TRAINING_GATE_MIN_PAIRS,
        alpha=envs.POST_TRAINING_GATE_ALPHA,
        max_invalid_ratio=envs.POST_TRAINING_GATE_MAX_INVALID_RATIO,
    )


@router.get("/candidates/capabilities")
async def get_candidate_capabilities():
    return {
        "enabled": candidate_root() is not None,
        "minimum_cases": bind_minimum_cases(),
        "maximum_cases": maximum_cases(),
        "gate": gate_thresholds().model_dump(),
    }


def _model_version(model: Model) -> str:
    return document_digest(model.model_dump(mode="json", include=_MODEL_CONFIG))


def _lora_name(model: Model) -> str:
    return f"{model.name}:trained"


def _owner(resource, owner: int, label: str):
    if (
        resource is None
        or resource.deleted_at is not None
        or resource.owner_principal_id != owner
    ):
        raise NotFoundException(message=f"{label} not found")
    return resource


async def _record(session: SessionDep, entity, id: int, *, lock: bool = False):
    query = (
        select(entity).where(entity.id == id).execution_options(populate_existing=True)
    )
    if lock:
        query = query.with_for_update()
    return (await session.exec(query)).first()


async def _cluster(
    session: SessionDep, ctx: TenantContextDep, job: PostTrainingJob
) -> Cluster:
    cluster = await _record(session, Cluster, job.cluster_id)
    assert_resource_visible(
        ctx, cluster, not_found_message="Training cluster not found"
    )
    if cluster.deleted_at is not None or job.owner_principal_id not in (
        None,
        cluster.owner_principal_id,
    ):
        raise NotFoundException(message="Training cluster not found")
    return cluster


async def _candidate(
    session: SessionDep, job: PostTrainingJob, cluster: Cluster, *, lock: bool = False
) -> PostTrainingCandidate:
    query = (
        select(PostTrainingCandidate)
        .where(PostTrainingCandidate.job_id == job.id)
        .execution_options(populate_existing=True)
    )
    if lock:
        query = query.with_for_update()
    candidate = (await session.exec(query)).first()
    return _owner(candidate, cluster.owner_principal_id, "Post-training candidate")


async def _route_target(
    session: SessionDep, target_id: int, owner: int, *, lock: bool = False
):
    target = await _record(session, ModelRouteTarget, target_id)
    if target is None or target.deleted_at is not None:
        raise NotFoundException(message="Model route target not found")
    route = _owner(
        await _record(session, ModelRoute, target.route_id), owner, "Model route"
    )
    query = (
        select(ModelRouteTarget)
        .where(
            ModelRouteTarget.route_id == route.id,
            col(ModelRouteTarget.deleted_at).is_(None),
        )
        .order_by(col(ModelRouteTarget.id))
        .execution_options(populate_existing=True)
    )
    if lock:
        query = query.with_for_update()
    targets = (await session.exec(query)).all()
    if len(targets) != 1 or targets[0].id != target_id:
        raise ConflictException(
            message="Choose a route with exactly one local model target"
        )
    if lock:
        route = _owner(
            await _record(session, ModelRoute, route.id, lock=True),
            owner,
            "Model route",
        )
    target = targets[0]
    if target.model_id is None or target.provider_id is not None:
        raise ConflictException(message="The route target must be a local model")
    return route, target


def _route_contract(route: ModelRoute, target: ModelRouteTarget) -> str:
    return document_digest(
        {
            "route": route.model_dump(mode="json", include=_ROUTE_CONFIG),
            "target": target.model_dump(mode="json", include=_TARGET_CONFIG),
        }
    )


def _route_version(route: ModelRoute, target: ModelRouteTarget) -> str:
    return document_digest(
        {
            "contract": _route_contract(route, target),
            "route_updated_at": (
                route.updated_at.isoformat() if route.updated_at else None
            ),
            "target_updated_at": (
                target.updated_at.isoformat() if target.updated_at else None
            ),
        }
    )


def _is_base_target(target: ModelRouteTarget, baseline_model_id: int) -> bool:
    return target.model_id == baseline_model_id and target.overridden_model_name is None


def _validate_baseline(model: Model, job: PostTrainingJob, cluster_id: int) -> None:
    if (
        model.cluster_id != cluster_id
        or get_backend(model) != BackendEnum.VLLM
        or model.roles
        or model.disaggregation
        or model.lora_list
        or model.replicas > 1
    ):
        raise InvalidException(
            message="Choose a single-replica vLLM baseline in the training cluster"
        )
    if (
        model.source != SourceEnum.LOCAL_PATH
        or not model.local_path
        or not Path(model.local_path).is_absolute()
        or model.local_path != job.model_id
    ):
        raise InvalidException(
            message="The baseline must use the same mounted model snapshot as training"
        )
    for arg in flatten_to_argv(model.backend_parameters or []):
        option = arg.split("=", 1)[0].lstrip("-").replace("_", "-")
        if is_parameter_key(arg) and option in _UNSAFE_FLAGS:
            raise InvalidException(
                message="The baseline overrides its model, tokenizer or LoRA configuration"
            )
    if model.image_name or model.run_command:
        raise InvalidException(message="A candidate requires the standard vLLM runner")


def _matching_launch(
    instance: ModelInstance, model: Model, candidate: PostTrainingCandidate | None
) -> bool:
    snapshot = instance.model_config_snapshot
    if (
        snapshot is None
        or snapshot.launch_identity is None
        or snapshot.launch_identity
        != ModelInstanceLaunchIdentity.from_instance(instance)
    ):
        return False
    expected = ModelConfigSnapshot.model_validate(model, from_attributes=True)
    if snapshot.model_dump(exclude={"launch_identity"}) != expected.model_dump(
        exclude={"launch_identity"}
    ):
        return False
    mounted = instance.mounted_loras or []
    if candidate is None:
        return not mounted
    return (
        len(mounted) == 1
        and mounted[0].lora_name == _lora_name(model)
        and mounted[0].path == candidate.adapter_path
    )


async def _runtime(
    session: SessionDep,
    cluster: Cluster,
    model: Model,
    *,
    candidate: PostTrainingCandidate | None = None,
) -> ScoringInstance | None:
    if model.replicas != 1 or not cluster.registration_token:
        return None
    instances = (
        await session.exec(
            select(ModelInstance)
            .where(
                ModelInstance.model_id == model.id,
                ModelInstance.cluster_id == cluster.id,
                col(ModelInstance.deleted_at).is_(None),
            )
            .execution_options(populate_existing=True)
        )
    ).all()
    eligible = [
        (instance, model_instance_endpoints(instance)) for instance in instances
    ]
    serving = [
        (instance, endpoints[0])
        for instance, endpoints in eligible
        if len(endpoints) == 1
    ]
    if len(serving) != 1:
        return None
    instance, endpoint = serving[0]
    if (
        instance.owner_principal_id != model.owner_principal_id
        or instance.resolved_path != model.local_path
    ):
        return None
    if not _matching_launch(instance, model, candidate):
        return None
    worker = await _record(session, Worker, endpoint.worker_id)
    if (
        worker is None
        or worker.deleted_at is not None
        or worker.cluster_id != cluster.id
        or worker.state != WorkerStateEnum.READY
        or worker.unreachable
    ):
        return None
    if candidate and (worker.labels or {}).get(CANDIDATE_WORKER_LABEL) != "enabled":
        return None
    url = worker_scoring_endpoint(worker)
    if url is None:
        return None
    return ScoringInstance(
        endpoint=url,
        registry_name=f"{endpoint.registry_name}.dns",
        registration_token=cluster.registration_token,
        served_name=_lora_name(model) if candidate else model.name,
        generation=document_digest(
            {
                "model": _model_version(model),
                "instance_id": instance.id,
                "worker_id": worker.id,
                "pid": instance.pid,
                "restart_count": instance.restart_count,
                "backend_version": instance.backend_version,
                "port": endpoint.port,
            }
        ),
    )


async def _has_candidate_routes(session: SessionDep, model_id: int) -> bool:
    return (
        await session.exec(
            select(ModelRouteTarget.id)
            .where(
                ModelRouteTarget.model_id == model_id,
                col(ModelRouteTarget.deleted_at).is_(None),
            )
            .limit(1)
        )
    ).first() is not None


async def _cases(
    session: SessionDep,
    job: PostTrainingJob,
    *,
    minimum: int = MINIMUM_CASES,
    maximum: int | None = None,
):
    dataset = await _record(session, PostTrainingDataset, job.dataset_id)
    dataset = _owner(dataset, job.owner_principal_id, "Training dataset")
    view = await resolve_job_version(session, job, dataset=dataset)
    return await held_out_cases_for(
        view, recipe=job.recipe, minimum=minimum, maximum=maximum
    )


def _assert_version(candidate: PostTrainingCandidate, expected: int) -> None:
    if candidate.version != expected:
        raise ConflictException(
            message="Candidate changed. Refresh it before trying again"
        )


async def _commit_candidate_change(
    session: SessionDep, candidate: PostTrainingCandidate, **changes
) -> None:
    table = PostTrainingCandidate.__table__
    # Also fence the write on engines where FOR UPDATE is a no-op.
    statement = (
        table.update()
        .where(table.c.id == candidate.id, table.c.version == candidate.version)
        .values(version=candidate.version + 1, **changes)
    )
    result = await session.exec(statement)
    if result.rowcount != 1:
        await session.rollback()
        raise ConflictException(
            message="Candidate changed. Refresh it before trying again"
        )
    await session.commit()
    await session.refresh(candidate)


def _comparison(candidate: PostTrainingCandidate) -> dict | None:
    """The release gate over the stored paired evidence, under current thresholds.

    Stored comparisons are always re-judged, so a record scored before a
    stricter policy cannot carry an earlier pass forward.
    """
    first, second = candidate.baseline_evidence, candidate.candidate_evidence
    if first is None or second is None or first["case_digest"] != second["case_digest"]:
        return None
    first_results, second_results = first["results"], second["results"]
    critical_cases = first.get("critical_cases", [])
    if len(first_results) != len(second_results) or critical_cases != second.get(
        "critical_cases", []
    ):
        return None
    thresholds = gate_thresholds()
    return release_gate(
        first_results,
        second_results,
        critical_cases,
        minimum_pairs=thresholds.minimum_pairs,
        alpha=thresholds.alpha,
        max_invalid_ratio=thresholds.max_invalid_ratio,
    )


async def _get_models(
    session: SessionDep, candidate: PostTrainingCandidate, *, lock: bool = False
):
    baseline = _owner(
        await _record(session, Model, candidate.baseline_model_id, lock=lock),
        candidate.owner_principal_id,
        "Baseline model",
    )
    model = _owner(
        await _record(session, Model, candidate.model_id, lock=lock),
        candidate.owner_principal_id,
        "Candidate model",
    )
    if baseline.cluster_id != model.cluster_id:
        raise ConflictException(
            message="The baseline and candidate must belong to the same cluster"
        )
    return baseline, model


def _publication_blocker(
    candidate, route, target, baseline, model, runtime, comparison
) -> str | None:
    if route.id != candidate.route_id or not _is_base_target(target, baseline.id):
        return "The route no longer points to the original baseline"
    if comparison is None:
        return "Complete the paired held-out comparison"
    if comparison["critical_regressions"]:
        return "The candidate regressed on a protected held-out case"
    if not comparison["passed"]:
        return _gate_blocker(comparison)
    if candidate.baseline_evidence["model_version"] != _model_version(baseline):
        return "The baseline configuration changed after scoring"
    if candidate.model_version != _model_version(model):
        return "The bound candidate configuration changed"
    if (
        runtime is None
        or candidate.candidate_evidence["generation"] != runtime.generation
    ):
        return "The scored candidate is unavailable or has restarted. Score it again"
    return None


def _gate_blocker(comparison: dict) -> str:
    reasons = "; ".join(reason["message"] for reason in comparison["reasons"])
    return f"The candidate did not pass the release gate: {reasons}"


def _rollback_blocker(candidate, route, target, model, baseline_runtime) -> str | None:
    if (
        route.id != candidate.route_id
        or target.model_id != model.id
        or target.overridden_model_name != _lora_name(model)
        or _route_contract(route, target) != candidate.published_contract
    ):
        return "The published route was changed after promotion"
    if baseline_runtime is None:
        return "Start the original baseline before rolling back"
    return None


async def artifact_release_gate(
    session: SessionDep,
    job: PostTrainingJob,
    cluster: Cluster,
    artifact: StagedAdapter,
    *,
    lock: bool = False,
) -> tuple[PostTrainingCandidate | None, dict | None, str | None]:
    """Find the passing comparison that lets this artifact serve a model route.

    Only the job's latest stored comparison counts. It must pass the current
    release gate, belong to the current training attempt, have scored the same
    artifact digest and still match the frozen held-out set.

    Returns:
        ``(candidate, comparison, reason)`` where ``reason`` is ``None`` only
        when routing traffic to the artifact is allowed.
    """
    try:
        candidate = await _candidate(session, job, cluster, lock=lock)
    except NotFoundException:
        return (
            None,
            None,
            "Bind this training attempt as a candidate and pass its release gate",
        )
    comparison = _comparison(candidate)
    if (
        candidate.attempt != job.attempt
        or candidate.artifact_sha256 != artifact.artifact_sha256
        or candidate.adapter_sha256 != artifact.adapter_sha256
    ):
        return (
            candidate,
            comparison,
            "The candidate was scored on a different artifact than the current attempt",
        )
    if candidate.state == "rolled_back":
        return candidate, comparison, "The candidate was rolled back after release"
    if comparison is None:
        return candidate, None, "Complete the candidate's paired held-out comparison"
    if not comparison["passed"]:
        return candidate, comparison, _gate_blocker(comparison)
    try:
        cases = await _cases(session, job, maximum=sys.maxsize)
    except (InvalidException, NotFoundException):
        cases = None
    if cases is None or candidate.candidate_evidence["case_digest"] != case_digest(
        cases
    ):
        return (
            candidate,
            comparison,
            "The held-out dataset changed. Score the candidate again",
        )
    return candidate, comparison, None


async def _view(
    session: SessionDep, cluster: Cluster, candidate: PostTrainingCandidate
) -> CandidatePublic:
    comparison = _comparison(candidate)
    version = route_name = None
    ready = baseline_ready = can_publish = can_rollback = False
    blocker = None
    try:
        baseline, model = await _get_models(session, candidate)
        baseline_runtime = await _runtime(session, cluster, baseline)
        candidate_runtime = await _runtime(session, cluster, model, candidate=candidate)
        baseline_ready, ready = (
            baseline_runtime is not None,
            candidate_runtime is not None,
        )
        route, target = await _route_target(
            session, candidate.route_target_id, candidate.owner_principal_id
        )
        version, route_name = _route_version(route, target), route.name
        if candidate.state == "published":
            blocker = _rollback_blocker(
                candidate, route, target, model, baseline_runtime
            )
            can_rollback = blocker is None
        elif candidate.state != "rolled_back":
            blocker = _publication_blocker(
                candidate, route, target, baseline, model, candidate_runtime, comparison
            )
            if blocker is None and await _has_candidate_routes(session, model.id):
                blocker = "The candidate already has a route outside this workflow"
            can_publish = blocker is None
    except (ConflictException, NotFoundException) as error:
        blocker = error.message
    return CandidatePublic.model_validate(
        candidate.model_dump()
        | dict(
            route_version=version,
            route_name=route_name,
            ready=ready,
            baseline_ready=baseline_ready,
            baseline_evaluated=candidate.baseline_evidence is not None,
            comparison=comparison,
            blocker=blocker,
            can_publish=can_publish,
            can_rollback=can_rollback,
        )
    )


@router.get(_PATH, response_model=CandidatePublic)
async def get_candidate(job_id: int, session: SessionDep, ctx: TenantContextDep):
    job = await _visible_job(session, ctx, job_id)
    cluster = await _cluster(session, ctx, job)
    return await _view(session, cluster, await _candidate(session, job, cluster))


@router.get(_PATH + "/evaluation", response_model=CandidateEvaluationPublic)
async def get_candidate_evaluation(
    job_id: int,
    session: SessionDep,
    ctx: TenantContextDep,
    offset: Annotated[int, Query(ge=0)] = 0,
    limit: Annotated[int, Query(ge=1, le=25)] = 10,
    outcome: EvaluationOutcome = "all",
    version: Annotated[int | None, Query(ge=1)] = None,
):
    job = await _visible_job(session, ctx, job_id)
    cluster = await _cluster(session, ctx, job)
    candidate = await _candidate(session, job, cluster)
    if version is not None:
        _assert_version(candidate, version)
    if _comparison(candidate) is None:
        raise ConflictException(message="Complete the paired held-out comparison")
    cases = await _cases(session, job, maximum=sys.maxsize)
    baseline = candidate.baseline_evidence
    contender = candidate.candidate_evidence
    if baseline["case_digest"] != case_digest(cases) or len(cases) != len(
        baseline["results"]
    ):
        raise ConflictException(
            message="The stored assessment uses a different held-out set"
        )
    return evaluation_page(
        cases,
        baseline["results"],
        contender["results"],
        offset=offset,
        limit=limit,
        outcome=outcome,
    )


@router.post(_PATH, response_model=CandidatePublic, status_code=201)
async def bind_candidate(
    job_id: int, payload: CandidateBind, session: SessionDep, ctx: TenantContextDep
):
    job = await _visible_job(session, ctx, job_id, lock=True)
    cluster = await _cluster(session, ctx, job)
    owner = cluster.owner_principal_id
    if candidate_root() is None:
        raise ConflictException(
            message="Configure the shared candidate adapter mount before binding"
        )
    if job.state != "succeeded" or not job.artifact or job.attempt < 1:
        raise ConflictException(
            message="A successful training attempt with an artifact is needed"
        )
    try:
        await _candidate(session, job, cluster, lock=True)
    except NotFoundException:
        pass
    else:
        raise ConflictException(message="This training job already has a candidate")
    await _cases(session, job, minimum=bind_minimum_cases())
    route, target = await _route_target(
        session, payload.route_target_id, owner, lock=True
    )
    baseline = _owner(
        await _record(session, Model, payload.baseline_model_id, lock=True),
        owner,
        "Baseline model",
    )
    _validate_baseline(baseline, job, cluster.id)
    if not _is_base_target(target, baseline.id):
        raise ConflictException(message="The route must point directly to the baseline")
    artifact = await run_in_threadpool(
        stage_adapter,
        root=candidate_root(),
        job_id=job.id,
        attempt=job.attempt,
        model_id=job.model_id,
        archive=_archive_path(job),
    )
    name = f"post-training-{job.id}-{job.attempt}"
    spec = ModelCreate.model_validate(
        baseline.model_dump(include=_MODEL_CONFIG)
        | dict(
            name=name,
            description=f"Isolated LoRA candidate from post-training job {job.id}",
            categories=baseline.categories,
            replicas=1,
            distributed_inference_across_workers=False,
            worker_selector=(baseline.worker_selector or {})
            | {CANDIDATE_WORKER_LABEL: "enabled"},
            enable_model_route=False,
            access_policy=AccessPolicyEnum.ALLOWED_PRINCIPALS,
            scaling_schedule=None,
            lora_list=[
                dict(
                    lora_name="trained",
                    source=SourceEnum.LOCAL_PATH,
                    local_path=str(artifact.path),
                )
            ],
        )
    )
    await models._check_model_create(session, ctx, spec, owner, cluster)
    model = await models._persist_model_create(session, spec, owner, ctx.user.id)
    candidate = PostTrainingCandidate(
        job_id=job.id,
        attempt=job.attempt,
        owner_principal_id=owner,
        model_id=model.id,
        model_name=model.name,
        baseline_model_id=baseline.id,
        route_id=route.id,
        route_target_id=target.id,
        artifact_sha256=artifact.artifact_sha256,
        adapter_path=str(artifact.path),
        adapter_sha256=artifact.adapter_sha256,
        baseline_revision=artifact.revision,
        model_version=_model_version(model),
        created_by=ctx.user.id,
    )
    await candidate.save(session)
    return await _view(session, cluster, candidate)


def _assert_train_attempt(
    candidate: PostTrainingCandidate, job: PostTrainingJob
) -> None:
    if job.state != "succeeded" or not job.artifact or candidate.attempt != job.attempt:
        raise ConflictException(
            message="The candidate is no longer bound to the completed attempt"
        )


async def _verify_adapter(candidate: PostTrainingCandidate):
    try:
        digest = await run_in_threadpool(
            adapter_fingerprint, Path(candidate.adapter_path)
        )
    except OSError as exc:
        raise ConflictException(
            message="The staged candidate adapter is unavailable"
        ) from exc
    if digest != candidate.adapter_sha256:
        raise ConflictException(message="The staged candidate adapter changed")


async def _comparison_inputs(session, ctx, job_id, payload, *, lock: bool):
    job = await _visible_job(session, ctx, job_id, lock=lock)
    cluster = await _cluster(session, ctx, job)
    candidate = await _candidate(session, job, cluster, lock=lock)
    _assert_train_attempt(candidate, job)
    _assert_version(candidate, payload.version)
    if candidate.state in ("published", "rolled_back"):
        raise ConflictException(message="This candidate can no longer be scored")
    route, target = await _route_target(
        session, candidate.route_target_id, candidate.owner_principal_id
    )
    if route.id != candidate.route_id or not _is_base_target(
        target, candidate.baseline_model_id
    ):
        raise ConflictException(
            message="The route no longer points to the original baseline"
        )
    if await _has_candidate_routes(session, candidate.model_id):
        raise ConflictException(
            message="The candidate already has a route outside this workflow"
        )
    baseline, model = await _get_models(session, candidate, lock=lock)
    _validate_baseline(baseline, job, cluster.id)
    if _model_version(model) != candidate.model_version:
        raise ConflictException(message="The bound candidate configuration changed")
    cases = await _cases(session, job)
    if payload.stage == "baseline":
        scoring_model = baseline
        runtime = await _runtime(session, cluster, scoring_model)
    else:
        evidence = candidate.baseline_evidence
        if (
            evidence is None
            or evidence["case_digest"] != case_digest(cases)
            or evidence["model_version"] != _model_version(baseline)
        ):
            raise ConflictException(
                message="Score the current baseline on the held-out data first"
            )
        await _verify_adapter(candidate)
        scoring_model = model
        runtime = await _runtime(session, cluster, scoring_model, candidate=candidate)
    if runtime is None:
        raise ConflictException(
            message=f"Wait for the {payload.stage} inference deployment to be ready"
        )
    return cluster, candidate, scoring_model, runtime, cases


@router.post(_PATH + "/compare", response_model=CandidatePublic)
async def compare_candidate(
    job_id: int, payload: CandidateCompare, session: SessionDep, ctx: TenantContextDep
):
    _, _, _, runtime, cases = await _comparison_inputs(
        session, ctx, job_id, payload, lock=False
    )
    identity = case_digest(cases)
    # Inference can take minutes. Do not hold any control-plane row lock or DB connection.
    await session.rollback()
    results = await score_cases(runtime, cases)
    cluster, candidate, model, current_runtime, current_cases = (
        await _comparison_inputs(session, ctx, job_id, payload, lock=True)
    )
    if (
        current_runtime.generation != runtime.generation
        or case_digest(current_cases) != identity
    ):
        raise ConflictException(
            message="The inference deployment or held-out dataset changed during scoring"
        )
    evidence = dict(
        case_digest=identity,
        model_version=_model_version(model),
        generation=runtime.generation,
        results=results,
        critical_cases=[index for index, row in enumerate(cases, 1) if row.critical],
    )
    if payload.stage == "baseline":
        changes = dict(
            baseline_evidence=evidence, candidate_evidence=None, state="bound"
        )
    else:
        changes = dict(candidate_evidence=evidence, state="evaluated")
    await _commit_candidate_change(
        session, candidate, compared_by=ctx.user.id, **changes
    )
    return await _view(session, cluster, candidate)


async def _change_route(job_id, payload, session, ctx, *, rollback: bool):
    job = await _visible_job(session, ctx, job_id, lock=True)
    cluster = await _cluster(session, ctx, job)
    candidate = await _candidate(session, job, cluster, lock=True)
    _assert_train_attempt(candidate, job)
    _assert_version(candidate, payload.version)
    expected_state = "published" if rollback else "evaluated"
    if candidate.state != expected_state:
        raise ConflictException(
            message=f"Route change requires a candidate in the {expected_state} state"
        )
    route, target = await _route_target(
        session, candidate.route_target_id, candidate.owner_principal_id, lock=True
    )
    if _route_version(route, target) != payload.route_version:
        raise ConflictException(
            message="Model route changed. Refresh it before trying again"
        )
    baseline, model = await _get_models(session, candidate, lock=True)
    _validate_baseline(baseline, job, cluster.id)
    if rollback:
        runtime = await _runtime(session, cluster, baseline)
        blocker = _rollback_blocker(candidate, route, target, model, runtime)
        model_id, override = baseline.id, None
    else:
        runtime = await _runtime(session, cluster, model, candidate=candidate)
        blocker = _publication_blocker(
            candidate, route, target, baseline, model, runtime, _comparison(candidate)
        )
        model_id, override = model.id, _lora_name(model)
    if blocker is not None:
        raise ConflictException(message=blocker)
    if not rollback:
        if await _has_candidate_routes(session, model.id):
            raise ConflictException(
                message="The candidate already has a route outside this workflow"
            )
        if candidate.candidate_evidence["case_digest"] != case_digest(
            await _cases(session, job)
        ):
            raise ConflictException(
                message="The held-out dataset changed. Score the candidate again"
            )
        await _verify_adapter(candidate)
    change = ModelRouteTargetUpdateItem(
        id=target.id, model_id=model_id, overridden_model_name=override
    )
    await model_routes.validate_targets(
        session, [change], route_owner_principal_id=candidate.owner_principal_id
    )
    await model_routes.update_model_route_targets(
        session, [change], {target.id: target}
    )
    await model_routes._recount_route_targets(session, route)
    await ModelRouteService(session).update(route, auto_commit=False)
    await model_routes._assert_consistent_lb_weights(session, route.id)
    if rollback:
        changes = dict(state="rolled_back", rolled_back_by=ctx.user.id)
    else:
        changes = dict(
            state="published",
            published_by=ctx.user.id,
            published_contract=_route_contract(route, target),
        )
    await _commit_candidate_change(session, candidate, **changes)
    await model_routes._notify_ai_proxy_models(session, {baseline.id, model.id})
    await model_routes._refresh_route_lb_mode(session, route.id)
    return await get_candidate(job_id, session, ctx)


@router.post(_PATH + "/publish", response_model=CandidatePublic)
async def publish_candidate(
    job_id: int,
    payload: CandidateRouteChange,
    session: SessionDep,
    ctx: TenantContextDep,
):
    return await _change_route(job_id, payload, session, ctx, rollback=False)


@router.post(_PATH + "/rollback", response_model=CandidatePublic)
async def rollback_candidate(
    job_id: int,
    payload: CandidateRouteChange,
    session: SessionDep,
    ctx: TenantContextDep,
):
    return await _change_route(job_id, payload, session, ctx, rollback=True)
