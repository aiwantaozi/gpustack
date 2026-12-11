"""Isolated deployment, held-out scoring and explicit route promotion."""

import sys
from typing import Annotated

from fastapi import APIRouter, Depends, Query, status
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
from gpustack.schemas.models import Model, ModelCreate, SourceEnum
from gpustack.schemas.post_training import PostTrainingJob
from gpustack.schemas.post_training_candidates import (
    CandidateBind,
    CandidateCompare,
    CandidateComparisonCancel,
    CandidateComparisonRunPublic,
    CandidateEvaluationPublic,
    CandidateGateThresholds,
    EvaluationOutcome,
    CandidatePublic,
    CandidateRouteChange,
    PostTrainingCandidate,
    PostTrainingCandidateComparison,
)
from gpustack.server.deps import SessionDep, TenantContextDep
from gpustack.server.post_training_candidate_comparisons import (
    COMPARISON_ACTIVE,
    _MODEL_CONFIG,
    _assert_train_attempt,
    _assert_version,
    _candidate,
    _cases,
    _get_models,
    _has_candidate_routes,
    _is_base_target,
    _lora_name,
    _model_version,
    _owner,
    _record,
    _route_contract,
    _route_target,
    _runtime,
    _validate_baseline,
    _verify_adapter,
    active_comparison,
    cancel_comparison,
    comparison_inputs,
    comparison_is_active,
    latest_comparison,
    update_candidate,
)
from gpustack.server.post_training_candidates import (
    CANDIDATE_WORKER_LABEL,
    GATE_POLICY,
    StagedAdapter,
    bind_minimum_cases,
    candidate_root,
    case_digest,
    document_digest,
    maximum_cases,
    release_gate,
    stage_adapter,
)
from gpustack.server.post_training_evaluation import evaluation_page
from gpustack.server.post_training_outputs import training_artifact_archive
from gpustack.server.services import ModelRouteService

router = APIRouter(dependencies=[Depends(_require_enabled), Depends(_require_user)])
_PATH = "/jobs/{job_id}/candidate"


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


async def _commit_candidate_change(
    session: SessionDep, candidate: PostTrainingCandidate, **changes
) -> None:
    await update_candidate(session, candidate, **changes)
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
    run = await latest_comparison(session, candidate)
    if comparison_is_active(run):
        blocker = COMPARISON_ACTIVE
        can_publish = can_rollback = False
    return CandidatePublic.model_validate(
        candidate.model_dump()
        | dict(
            route_version=version,
            route_name=route_name,
            ready=ready,
            baseline_ready=baseline_ready,
            baseline_evaluated=candidate.baseline_evidence is not None,
            comparison=comparison,
            comparison_run=(
                CandidateComparisonRunPublic.model_validate(run, from_attributes=True)
                if run is not None
                else None
            ),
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
    archive = await training_artifact_archive(session, job)
    artifact = await run_in_threadpool(
        stage_adapter,
        root=candidate_root(),
        job_id=job.id,
        attempt=job.attempt,
        model_id=job.model_id,
        archive=archive,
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


@router.post(
    _PATH + "/compare",
    response_model=CandidatePublic,
    status_code=status.HTTP_202_ACCEPTED,
)
async def compare_candidate(
    job_id: int, payload: CandidateCompare, session: SessionDep, ctx: TenantContextDep
) -> CandidatePublic:
    job = await _visible_job(session, ctx, job_id, lock=True)
    cluster = await _cluster(session, ctx, job)
    candidate = await _candidate(session, job, cluster, lock=True)
    if await active_comparison(session, candidate) is not None:
        raise ConflictException(
            message=COMPARISON_ACTIVE, details={"blocker": COMPARISON_ACTIVE}
        )
    inputs = await comparison_inputs(
        session, job_id, payload.stage, payload.version, lock=True
    )
    session.add(
        PostTrainingCandidateComparison(
            candidate_id=candidate.id,
            job_id=job.id,
            owner_principal_id=candidate.owner_principal_id,
            stage=payload.stage,
            candidate_version=candidate.version,
            case_digest=case_digest(inputs.cases),
            case_count=len(inputs.cases),
            created_by=ctx.user.id,
        )
    )
    await session.flush()
    view = await _view(session, cluster, candidate)
    await session.commit()
    return view


@router.post(_PATH + "/compare/cancel", response_model=CandidatePublic)
async def cancel_candidate_comparison(
    job_id: int,
    payload: CandidateComparisonCancel,
    session: SessionDep,
    ctx: TenantContextDep,
) -> CandidatePublic:
    job = await _visible_job(session, ctx, job_id, lock=True)
    cluster = await _cluster(session, ctx, job)
    candidate = await _candidate(session, job, cluster, lock=True)
    _assert_version(candidate, payload.version)
    run = await active_comparison(session, candidate)
    if run is None:
        raise ConflictException(message="There is no active candidate comparison")
    await cancel_comparison(session, run)
    view = await _view(session, cluster, candidate)
    await session.commit()
    return view


async def _change_route(job_id, payload, session, ctx, *, rollback: bool):
    job = await _visible_job(session, ctx, job_id, lock=True)
    cluster = await _cluster(session, ctx, job)
    candidate = await _candidate(session, job, cluster, lock=True)
    if await active_comparison(session, candidate) is not None:
        raise ConflictException(
            message=COMPARISON_ACTIVE, details={"blocker": COMPARISON_ACTIVE}
        )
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
