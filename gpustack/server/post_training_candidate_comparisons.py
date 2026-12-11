"""Validation, persistence and execution for held-out candidate comparisons."""

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal, Optional

from sqlmodel import col, select
from sqlmodel.ext.asyncio.session import AsyncSession
from starlette.concurrency import run_in_threadpool

from gpustack import envs
from gpustack.api.exceptions import (
    ConflictException,
    InvalidException,
    NotFoundException,
)
from gpustack.schemas.clusters import Cluster
from gpustack.schemas.model_routes import ModelRoute, ModelRouteTarget
from gpustack.schemas.models import (
    BackendEnum,
    Model,
    ModelConfigSnapshot,
    ModelInstance,
    ModelInstanceLaunchIdentity,
    SourceEnum,
    get_backend,
)
from gpustack.schemas.post_training import PostTrainingDataset, PostTrainingJob
from gpustack.schemas.post_training_candidates import (
    PostTrainingCandidate,
    PostTrainingCandidateComparison,
)
from gpustack.schemas.workers import Worker, WorkerStateEnum
from gpustack.server.db import async_session
from gpustack.server.post_training_candidates import (
    CANDIDATE_WORKER_LABEL,
    MINIMUM_CASES,
    HeldOutCase,
    ScoringInstance,
    ServedModelMismatch,
    adapter_fingerprint,
    case_digest,
    document_digest,
    score_cases,
)
from gpustack.server.post_training_dataset_store import (
    held_out_cases_for,
    resolve_job_version,
)
from gpustack.server.post_training_eval_lease import EvalLease, EvaluationInterrupted
from gpustack.server.post_training_inference import worker_scoring_endpoint
from gpustack.utils.command import flatten_to_argv, is_parameter_key
from gpustack.utils.model_instance_workers import model_instance_endpoints

if TYPE_CHECKING:
    from gpustack.server.post_training_scoring_sandbox import ScoringSandbox

logger = logging.getLogger(__name__)
COMPARISON_ACTIVE = "候选对比正在运行"
_ACTIVE_STATES = ("queued", "running")
_CHANGED = "The inference deployment or held-out dataset changed during scoring"
_SERVED_MODEL_MISMATCH = "The inference Worker answered for an unexpected served model"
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


async def _record(session: AsyncSession, entity, id: int, *, lock: bool = False):
    query = (
        select(entity).where(entity.id == id).execution_options(populate_existing=True)
    )
    if lock:
        query = query.with_for_update()
    return (await session.exec(query)).first()


async def _candidate(
    session: AsyncSession, job: PostTrainingJob, cluster: Cluster, *, lock: bool = False
) -> PostTrainingCandidate:
    if lock and session.get_bind().dialect.name == "sqlite":
        # SQLite ignores FOR UPDATE. Take its write lock before checking for an active run.
        table = PostTrainingCandidate.__table__
        await session.exec(
            table.update()
            .where(
                table.c.job_id == job.id,
                table.c.owner_principal_id == cluster.owner_principal_id,
                table.c.deleted_at.is_(None),
            )
            .values(updated_at=table.c.updated_at)
        )
    query = (
        select(PostTrainingCandidate)
        .where(
            PostTrainingCandidate.job_id == job.id,
            PostTrainingCandidate.owner_principal_id == cluster.owner_principal_id,
            col(PostTrainingCandidate.deleted_at).is_(None),
        )
        .execution_options(populate_existing=True)
    )
    if lock:
        query = query.with_for_update()
    candidate = (await session.exec(query)).first()
    return _owner(candidate, cluster.owner_principal_id, "Post-training candidate")


async def _route_target(
    session: AsyncSession, target_id: int, owner: int, *, lock: bool = False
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
    session: AsyncSession,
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


async def _has_candidate_routes(session: AsyncSession, model_id: int) -> bool:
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
    session: AsyncSession,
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


async def _get_models(
    session: AsyncSession, candidate: PostTrainingCandidate, *, lock: bool = False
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


@dataclass(frozen=True)
class ComparisonInputs:
    cluster: Cluster
    candidate: PostTrainingCandidate
    model: Model
    runtime: ScoringInstance
    cases: list[HeldOutCase]


async def _comparison_context(
    session: AsyncSession, job_id: int, *, lock: bool
) -> tuple[PostTrainingJob, Cluster, PostTrainingCandidate]:
    job = await _record(session, PostTrainingJob, job_id, lock=lock)
    if job is None or job.deleted_at is not None:
        raise NotFoundException(message="Post-training job not found")
    cluster = await _record(session, Cluster, job.cluster_id)
    if (
        cluster is None
        or cluster.deleted_at is not None
        or job.owner_principal_id
        not in (
            None,
            cluster.owner_principal_id,
        )
    ):
        raise NotFoundException(message="Training cluster not found")
    return job, cluster, await _candidate(session, job, cluster, lock=lock)


def _assert_comparable(
    job: PostTrainingJob, candidate: PostTrainingCandidate, version: int
) -> None:
    _assert_train_attempt(candidate, job)
    _assert_version(candidate, version)
    if candidate.state in ("published", "rolled_back"):
        raise ConflictException(message="This candidate can no longer be scored")


def _ready_runtime(runtime: Optional[ScoringInstance], stage: str) -> ScoringInstance:
    if runtime is None:
        raise ConflictException(
            message=f"Wait for the {stage} inference deployment to be ready"
        )
    return runtime


async def comparison_inputs(
    session: AsyncSession,
    job_id: int,
    stage: Literal["baseline", "candidate"],
    version: int,
    *,
    lock: bool,
) -> ComparisonInputs:
    """Validate that the selected deployment may score the job's held-out cases."""
    job, cluster, candidate = await _comparison_context(session, job_id, lock=lock)
    _assert_comparable(job, candidate, version)
    route, target = await _route_target(
        session, candidate.route_target_id, candidate.owner_principal_id, lock=lock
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
    if stage == "baseline":
        model = baseline
        runtime = await _runtime(session, cluster, model)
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
        runtime = await _runtime(session, cluster, model, candidate=candidate)
    return ComparisonInputs(
        cluster, candidate, model, _ready_runtime(runtime, stage), cases
    )


def _comparison_runs(candidate: PostTrainingCandidate):
    comparison = PostTrainingCandidateComparison
    return (
        select(comparison)
        .where(comparison.candidate_id == candidate.id)
        .order_by(col(comparison.id).desc())
        .limit(1)
        .execution_options(populate_existing=True)
    )


async def latest_comparison(
    session: AsyncSession, candidate: PostTrainingCandidate
) -> Optional[PostTrainingCandidateComparison]:
    return (await session.exec(_comparison_runs(candidate))).first()


def comparison_is_active(
    run: Optional[PostTrainingCandidateComparison],
) -> bool:
    return run is not None and run.state in _ACTIVE_STATES


async def active_comparison(
    session: AsyncSession, candidate: PostTrainingCandidate
) -> Optional[PostTrainingCandidateComparison]:
    comparison = PostTrainingCandidateComparison
    statement = _comparison_runs(candidate).where(
        col(comparison.state).in_(_ACTIVE_STATES)
    )
    return (await session.exec(statement.with_for_update())).first()


async def cancel_comparison(
    session: AsyncSession, run: PostTrainingCandidateComparison
) -> None:
    run.state = "cancelled"
    run.run_token = None
    run.runner_id = None
    run.lease_expires_at = None
    await session.flush()


async def update_candidate(
    session: AsyncSession, candidate: PostTrainingCandidate, **changes
) -> None:
    table = PostTrainingCandidate.__table__
    statement = (
        table.update()
        .where(table.c.id == candidate.id, table.c.version == candidate.version)
        .values(version=candidate.version + 1, **changes)
    )
    if (await session.exec(statement)).rowcount != 1:
        raise ConflictException(
            message="Candidate changed. Refresh it before trying again"
        )


def _lease_conditions(lease: EvalLease):
    table = PostTrainingCandidateComparison.__table__
    return (
        table.c.id == lease.id,
        table.c.state == "running",
        table.c.run_token == lease.run_token,
    )


async def _write_run(session: AsyncSession, lease: EvalLease, **changes) -> None:
    table = PostTrainingCandidateComparison.__table__
    statement = table.update().where(*_lease_conditions(lease)).values(**changes)
    if (await session.exec(statement)).rowcount != 1:
        raise EvaluationInterrupted()


async def _batch_inputs(
    session: AsyncSession, run: PostTrainingCandidateComparison
) -> tuple[ScoringInstance, list[HeldOutCase]]:
    job, cluster, candidate = await _comparison_context(session, run.job_id, lock=False)
    if candidate.id != run.candidate_id:
        raise ConflictException(
            message="Candidate changed. Refresh it before trying again"
        )
    _assert_comparable(job, candidate, run.candidate_version)
    baseline, model = await _get_models(session, candidate)
    runtime = (
        await _runtime(session, cluster, baseline)
        if run.stage == "baseline"
        else await _runtime(session, cluster, model, candidate=candidate)
    )
    return _ready_runtime(runtime, run.stage), await _cases(session, job)


def _assert_snapshot(
    run: PostTrainingCandidateComparison,
    generation: str,
    runtime: ScoringInstance,
    cases: list[HeldOutCase],
) -> None:
    if (
        runtime.generation != generation
        or len(cases) != run.case_count
        or case_digest(cases) != run.case_digest
    ):
        raise ConflictException(message=_CHANGED)


class CandidateComparisonExecutor:
    def __init__(self, sandbox: "ScoringSandbox"):
        self._sandbox = sandbox

    async def execute(
        self, run: PostTrainingCandidateComparison, lease: EvalLease
    ) -> None:
        """Score the outstanding cases with the claimed lease and store evidence."""
        try:
            await self._execute(run, lease)
        except ServedModelMismatch:
            await self._fail(lease, _SERVED_MODEL_MISMATCH)
        except (ConflictException, InvalidException, NotFoundException) as error:
            await self._fail(lease, error.message)
        except EvaluationInterrupted:
            raise
        except Exception as error:
            logger.warning(
                "Candidate comparison %s failed (%s)", lease.id, type(error).__name__
            )
            await self._fail(lease, "The candidate comparison failed")

    async def _execute(
        self, run: PostTrainingCandidateComparison, lease: EvalLease
    ) -> None:
        completed = run.completed_cases
        results = list(run.results)
        concurrency = envs.POST_TRAINING_COMPARE_CONCURRENCY
        async with async_session() as session:
            inputs = await comparison_inputs(
                session, run.job_id, run.stage, run.candidate_version, lock=False
            )
            if inputs.candidate.id != run.candidate_id:
                raise ConflictException(message=_CHANGED)
            generation = run.generation or inputs.runtime.generation
            if run.generation is None:
                _assert_snapshot(run, generation, inputs.runtime, inputs.cases)
                await _write_run(session, lease, generation=generation)
                await session.commit()
        while completed < run.case_count:
            async with async_session() as session:
                comparison = PostTrainingCandidateComparison
                statement = select(comparison.id).where(*_lease_conditions(lease))
                if (await session.exec(statement)).first() is None:
                    raise EvaluationInterrupted()
                runtime, cases = await _batch_inputs(session, run)
                _assert_snapshot(run, generation, runtime, cases)
            batch = cases[completed : completed + concurrency]
            results.extend(await score_cases(runtime, batch, self._sandbox))
            completed += len(batch)
            async with async_session() as session:
                await _write_run(
                    session, lease, results=results, completed_cases=completed
                )
                await session.commit()
        await self._finish(run, lease, generation, results)

    async def _finish(
        self,
        run: PostTrainingCandidateComparison,
        lease: EvalLease,
        generation: str,
        results: list[dict],
    ) -> None:
        async with async_session() as session:
            inputs = await comparison_inputs(
                session, run.job_id, run.stage, run.candidate_version, lock=True
            )
            if inputs.candidate.id != run.candidate_id:
                raise ConflictException(message=_CHANGED)
            _assert_snapshot(run, generation, inputs.runtime, inputs.cases)
            evidence = dict(
                case_digest=run.case_digest,
                model_version=_model_version(inputs.model),
                generation=generation,
                results=results,
                critical_cases=[
                    index for index, case in enumerate(inputs.cases, 1) if case.critical
                ],
            )
            if run.stage == "baseline":
                changes = dict(
                    baseline_evidence=evidence, candidate_evidence=None, state="bound"
                )
            else:
                changes = dict(candidate_evidence=evidence, state="evaluated")
            await _write_run(
                session,
                lease,
                state="succeeded",
                run_token=None,
                runner_id=None,
                lease_expires_at=None,
            )
            await update_candidate(
                session, inputs.candidate, compared_by=run.created_by, **changes
            )
            await session.commit()

    async def _fail(self, lease: EvalLease, message: str) -> None:
        async with async_session() as session:
            await _write_run(
                session,
                lease,
                state="failed",
                error=message,
                run_token=None,
                runner_id=None,
                lease_expires_at=None,
            )
            await session.commit()
