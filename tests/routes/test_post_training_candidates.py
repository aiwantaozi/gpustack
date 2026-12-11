import asyncio
import json
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock
from zipfile import ZipFile

import httpx
import pytest
import pytest_asyncio
from fastapi import FastAPI
from sqlalchemy.ext.asyncio import create_async_engine
from sqlmodel import col, select
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack import envs
from gpustack.api.exceptions import (
    ConflictException,
    InvalidException,
    NotFoundException,
    register_handlers,
)
from gpustack.api.tenant import TenantContext, get_tenant_context
from gpustack.gateway.utils import router_header_key
from gpustack.routes import post_training_candidates as routes
from gpustack.schemas.clusters import Cluster
from gpustack.schemas.model_provider import ModelProvider
from gpustack.schemas.model_revisions import ModelRevision
from gpustack.schemas.model_routes import ModelRoute, ModelRouteTarget
from gpustack.schemas.models import BackendEnum, Model, SourceEnum
from gpustack.schemas.post_training import PostTrainingDataset, PostTrainingJob
from gpustack.schemas.post_training_candidates import (
    CandidateBind,
    CandidateCompare,
    CandidateComparisonCancel,
    CandidateComparisonPublic,
    CandidateRouteChange,
    PostTrainingCandidate,
    PostTrainingCandidateComparison,
)
from gpustack.schemas.principals import Principal, PrincipalType
from gpustack.server import post_training_candidates as service
from gpustack.server import post_training_outputs as outputs
from gpustack.server import post_training_candidate_comparisons as comparisons
from gpustack.server.db import get_session
from gpustack.server.lora_model_routes import create_lora_model_routes
from gpustack.server.post_training_candidates import (
    MINIMUM_CASES,
    adapter_fingerprint,
    held_out_cases,
    matches_reference,
    stage_adapter,
)
from gpustack.server.post_training_eval_lease import (
    ClaimableWork,
    EvaluationInterrupted,
    claim_lease,
)

_SNAPSHOT = "/models/fixture"
# Enough held-out rows for the default gate minimum with room for unscored cases.
_HELD_OUT = 40


def _row(prompt, answer="2"):
    return {"messages": [{"role": "user", "content": prompt}], "answer": answer}


def _archive(path, *, model_id=_SNAPSHOT, duplicate=False):
    with ZipFile(path, "w") as zip_file:
        zip_file.writestr("../ignore", "not an adapter file")
        zip_file.writestr("adapter_model.safetensors", "tensor test fixture")
        zip_file.writestr(
            "adapter_config.json",
            json.dumps(
                {"peft_type": "LORA", "base_model_name_or_path": model_id, "r": 8}
            ),
        )
        if duplicate:
            with pytest.warns(UserWarning):
                zip_file.writestr("adapter_config.json", "{}")


def test_stage_adapter_checks_base_and_inert_members(tmp_path):
    archive, shared = tmp_path / "adapter.zip", tmp_path / "shared"
    _archive(archive)
    bound = stage_adapter(
        root=shared, job_id=1, attempt=1, model_id=_SNAPSHOT, archive=archive
    )
    assert {name.name for name in bound.path.iterdir()} == {
        "adapter_config.json",
        "adapter_model.safetensors",
    }
    assert adapter_fingerprint(bound.path) == bound.adapter_sha256
    assert bound == stage_adapter(
        root=shared, job_id=1, attempt=1, model_id=_SNAPSHOT, archive=archive
    )
    with pytest.raises(ConflictException):
        stage_adapter(
            root=shared, job_id=1, attempt=1, model_id="/models/other", archive=archive
        )
    _archive(archive, duplicate=True)
    with pytest.raises(ConflictException):
        stage_adapter(
            root=shared, job_id=1, attempt=1, model_id=_SNAPSHOT, archive=archive
        )


def test_held_out_rows_reject_train_leakage_and_repetition():
    evaluation = [_row(f"Held-out {i}") for i in range(MINIMUM_CASES)]
    dataset = SimpleNamespace(
        evaluation_rows=evaluation, rows=[_row("Train")], validation_rows=[]
    )
    assert len(held_out_cases(dataset)) == MINIMUM_CASES
    dataset.rows.append(_row("Held-out 0"))
    with pytest.raises(InvalidException) as error:
        held_out_cases(dataset)
    assert 'repeats a prompt' in error.value.message
    dataset.rows.pop()
    evaluation[-1] = _row(" Held-out 0 ")
    with pytest.raises(InvalidException) as error:
        held_out_cases(dataset)
    assert 'repeats a prompt' in error.value.message
    evaluation.pop()
    with pytest.raises(InvalidException) as error:
        held_out_cases(dataset)
    assert 'held-out evaluation rows' in error.value.message


def test_exact_and_json_scoring():
    assert matches_reference(
        ' { "answer": "2", "category": "math" } ', '{"category":"math","answer":"2"}'
    )
    assert not matches_reference('{"answer":"1","answer":"2"}', '{"answer":"2"}')
    assert not matches_reference('The answer is 2.', '2')
    assert matches_reference(' 2\n', '2')


@pytest_asyncio.fixture
async def workflow(tmp_path, monkeypatch):
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'candidate.db'}")
    tables = (
        Principal,
        Cluster,
        PostTrainingDataset,
        PostTrainingJob,
        Model,
        ModelRevision,
        ModelRoute,
        ModelRouteTarget,
        ModelProvider,
        PostTrainingCandidate,
        PostTrainingCandidateComparison,
    )
    async with engine.begin() as conn:
        for table in tables:
            await conn.run_sync(table.__table__.create)
    actor = Principal(id=7, name="reviewer", is_admin=True)
    org = Principal(id=1, name="platform", kind=PrincipalType.ORG)
    ctx = TenantContext(
        user=actor, is_platform_admin=True, current_principal_id=1, org_role=None
    )
    train = [_row("Train prompt")]
    evaluation = [_row(f"Held-out prompt {index}") for index in range(_HELD_OUT)]
    archive = tmp_path / "artifact.zip"
    _archive(archive)
    monkeypatch.setenv(
        "GPUSTACK_POST_TRAINING_CANDIDATE_ROOT", str(tmp_path / "shared")
    )
    monkeypatch.setattr(outputs, "artifact_archive_path", lambda job: archive)
    # The comparison service uses the Worker proxy. Simulate deterministic model outputs
    # here while exercising the deployment and route transaction against real SQL tables.
    runtime = AsyncMock(
        side_effect=lambda session, cluster, model, **_: SimpleNamespace(
            generation=f"running-{model.id}"
        )
    )
    monkeypatch.setattr(comparisons, "_runtime", runtime)
    monkeypatch.setattr(routes, "_runtime", runtime)
    monkeypatch.setattr(
        comparisons,
        "async_session",
        lambda: AsyncSession(engine, expire_on_commit=False),
    )
    monkeypatch.setattr(envs, "POST_TRAINING_COMPARE_CONCURRENCY", _HELD_OUT)
    monkeypatch.setattr(routes.model_routes, "_notify_ai_proxy_models", AsyncMock())
    monkeypatch.setattr(routes.model_routes, "_refresh_route_lb_mode", AsyncMock())
    async with AsyncSession(engine, expire_on_commit=False) as session:
        session.add_all(
            [
                org,
                actor,
                Cluster(id=2, name="test", owner_principal_id=1),
                PostTrainingDataset(
                    id=3,
                    name="dataset",
                    owner_principal_id=1,
                    row_count=len(train),
                    validation_row_count=0,
                    evaluation_row_count=len(evaluation),
                    rows=train,
                    validation_rows=[],
                    evaluation_rows=evaluation,
                ),
                PostTrainingJob(
                    id=4,
                    owner_principal_id=1,
                    cluster_id=2,
                    dataset_id=3,
                    name="job",
                    recipe="sft-lora",
                    model_id=_SNAPSHOT,
                    max_steps=3,
                    state="succeeded",
                    attempt=1,
                    artifact="adapter",
                ),
                Model(
                    id=10,
                    name="baseline",
                    owner_principal_id=1,
                    cluster_id=2,
                    source=SourceEnum.LOCAL_PATH,
                    local_path=_SNAPSHOT,
                    backend=BackendEnum.VLLM,
                ),
                ModelRoute(id=20, name="production", owner_principal_id=1, targets=1),
                ModelRouteTarget(
                    id=30,
                    name="production-target",
                    route_id=20,
                    route_name="production",
                    model_id=10,
                    weight=100,
                ),
            ]
        )
        await session.commit()
        session.expunge(actor)
        yield session, ctx
    await engine.dispose()


def _change(view):
    return CandidateRouteChange(version=view.version, route_version=view.route_version)


async def _claim(run_id, *, runner="test-runner", seconds=0):
    async with comparisons.async_session() as session:
        run = await session.get(PostTrainingCandidateComparison, run_id)
        now = datetime.now(timezone.utc) + timedelta(seconds=seconds)
        claim = await claim_lease(
            session,
            ClaimableWork(
                PostTrainingCandidateComparison, run_id, run.state, run.run_token
            ),
            runner,
            now,
            120,
        )
        await session.commit()
        return claim


async def _score_comparison(session, ctx, stage, version):
    queued = await routes.compare_candidate(
        4, CandidateCompare(stage=stage, version=version), session, ctx
    )
    run, lease = await _claim(queued.comparison_run.id)
    await comparisons.CandidateComparisonExecutor(AsyncMock()).execute(run, lease)
    return await routes.get_candidate(4, session, ctx)


@pytest.mark.asyncio
async def test_compare_enqueues_over_http(workflow, monkeypatch):
    session, ctx = workflow
    view = await routes.bind_candidate(
        4, CandidateBind(baseline_model_id=10, route_target_id=30), session, ctx
    )
    app = FastAPI()
    register_handlers(app)
    app.include_router(routes.router, prefix="/post-training")
    app.dependency_overrides.update(
        {
            get_session: lambda: session,
            get_tenant_context: lambda: ctx,
            routes._require_enabled: lambda: None,
            routes._require_user: lambda: None,
        }
    )
    score = AsyncMock(return_value=[])
    monkeypatch.setattr(comparisons, "score_cases", score)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        path = "/post-training/jobs/4/candidate"
        response = await client.post(
            path + "/compare", json={"stage": "baseline", "version": view.version}
        )
        assert response.status_code == 202
        queued = response.json()
        run = queued["comparison_run"]
        assert queued["version"] == view.version
        assert not queued["baseline_evaluated"]
        assert not queued["can_publish"] and not queued["can_rollback"]
        assert (run["stage"], run["state"]) == ("baseline", "queued")
        assert (run["completed_cases"], run["case_count"]) == (0, _HELD_OUT)
        score.assert_not_called()
        assert (await client.get(path)).json()["comparison_run"] == run
        duplicate = await client.post(
            path + "/compare", json={"stage": "baseline", "version": view.version}
        )
        assert duplicate.status_code == 409
        cancelled = await client.post(
            path + "/compare/cancel", json={"version": view.version}
        )
        assert cancelled.status_code == 200
        assert cancelled.json()["comparison_run"]["state"] == "cancelled"
        assert cancelled.json()["version"] == view.version
        inactive = await client.post(
            path + "/compare/cancel", json={"version": view.version}
        )
        assert inactive.status_code == 409


@pytest.mark.asyncio
async def test_simultaneous_comparison_submissions_queue_only_one_run(workflow):
    session, ctx = workflow
    view = await routes.bind_candidate(
        4, CandidateBind(baseline_model_id=10, route_target_id=30), session, ctx
    )

    async def queue():
        async with comparisons.async_session() as other_session:
            return await routes.compare_candidate(
                4,
                CandidateCompare(stage="baseline", version=view.version),
                other_session,
                ctx,
            )

    results = await asyncio.gather(queue(), queue(), return_exceptions=True)
    accepted = [item for item in results if not isinstance(item, Exception)]
    conflicts = [item for item in results if isinstance(item, ConflictException)]
    assert len(accepted) == len(conflicts) == 1
    assert accepted[0].comparison_run.state == "queued"


@pytest.mark.parametrize("action", ["publish", "rollback"])
@pytest.mark.parametrize("version_offset", [0, 1])
@pytest.mark.asyncio
async def test_active_comparison_blocks_route_changes(workflow, action, version_offset):
    session, ctx = workflow
    view = await routes.bind_candidate(
        4, CandidateBind(baseline_model_id=10, route_target_id=30), session, ctx
    )
    view = await routes.compare_candidate(
        4, CandidateCompare(stage="baseline", version=view.version), session, ctx
    )
    assert not view.can_publish and not view.can_rollback
    assert view.blocker == "候选对比正在运行"
    route_change = getattr(routes, f"{action}_candidate")
    payload = _change(view)
    payload.version += version_offset
    with pytest.raises(ConflictException) as error:
        await route_change(4, payload, session, ctx)
    assert error.value.message == view.blocker
    assert error.value.details["blocker"] == view.blocker


@pytest.mark.asyncio
async def test_active_comparison_cancellation_fences_the_runner(workflow):
    session, ctx = workflow
    bind = CandidateBind(baseline_model_id=10, route_target_id=30)
    bound = await routes.bind_candidate(4, bind, session, ctx)
    queued = await routes.compare_candidate(
        4, CandidateCompare(stage="baseline", version=bound.version), session, ctx
    )
    run, lease = await _claim(queued.comparison_run.id)
    view = await routes.cancel_candidate_comparison(
        4, CandidateComparisonCancel(version=bound.version), session, ctx
    )
    assert view.version == bound.version
    assert view.comparison_run.state == "cancelled"
    assert view.comparison_run.id == run.id
    with pytest.raises(EvaluationInterrupted):
        await comparisons.CandidateComparisonExecutor(AsyncMock()).execute(run, lease)
    async with comparisons.async_session() as inspection:
        stored = await inspection.get(PostTrainingCandidateComparison, run.id)
        assert stored.run_token is None and stored.lease_expires_at is None
        assert stored.results == [] and stored.generation is None


@pytest.mark.parametrize("state", ["queued", "running"])
@pytest.mark.asyncio
async def test_duplicate_bind_preserves_an_active_comparison(workflow, state):
    session, ctx = workflow
    payload = CandidateBind(baseline_model_id=10, route_target_id=30)
    bound = await routes.bind_candidate(4, payload, session, ctx)
    queued = await routes.compare_candidate(
        4, CandidateCompare(stage="baseline", version=bound.version), session, ctx
    )
    run_id = queued.comparison_run.id
    run_token = None
    if state == "running":
        _, lease = await _claim(run_id)
        run_token = lease.run_token

    with pytest.raises(ConflictException) as error:
        await routes.bind_candidate(4, payload, session, ctx)
    assert error.value.message == "This training job already has a candidate"
    await session.rollback()

    view = await routes.get_candidate(4, session, ctx)
    assert (view.id, view.model_id, view.version) == (
        bound.id,
        bound.model_id,
        bound.version,
    )
    assert (view.comparison_run.id, view.comparison_run.state) == (run_id, state)
    run = await session.get(PostTrainingCandidateComparison, run_id)
    assert run.run_token == run_token


@pytest.mark.asyncio
async def test_run_checkpoints_resume_and_store_the_same_evidence(
    workflow, monkeypatch
):
    session, ctx = workflow
    first_row = _row("Held-out prompt 0") | {"critical": True}
    dataset = await session.get(PostTrainingDataset, 3)
    dataset.evaluation_rows = [first_row, *dataset.evaluation_rows[1:]]
    await session.commit()
    bound = await routes.bind_candidate(
        4, CandidateBind(baseline_model_id=10, route_target_id=30), session, ctx
    )
    queued = await routes.compare_candidate(
        4, CandidateCompare(stage="baseline", version=bound.version), session, ctx
    )
    run, lease = await _claim(queued.comparison_run.id)
    comparison = comparisons.CandidateComparisonExecutor(AsyncMock())
    monkeypatch.setattr(envs, "POST_TRAINING_COMPARE_CONCURRENCY", 5)
    second_batch = asyncio.Event()
    resume_stale = asyncio.Event()
    completed_prompts = []

    async def score(runtime, cases, sandbox):
        return [dict(output=case.messages[-1]["content"], valid=True) for case in cases]

    async def score_with_pause(runtime, cases, sandbox):
        if completed_prompts:
            second_batch.set()
            await resume_stale.wait()
        reports = await score(runtime, cases, sandbox)
        completed_prompts.extend(item["output"] for item in reports)
        return reports

    monkeypatch.setattr(comparisons, "score_cases", score_with_pause)
    old_runner = asyncio.create_task(comparison.execute(run, lease))
    try:
        await asyncio.wait_for(second_batch.wait(), timeout=5)
        view = await routes.get_candidate(4, session, ctx)
        assert view.comparison_run.completed_cases == len(completed_prompts) == 5
        assert view.version == queued.version
        assert not view.baseline_evaluated
        recovered, new_lease = await _claim(run.id, runner="takeover", seconds=121)
    finally:
        resume_stale.set()
    with pytest.raises(EvaluationInterrupted):
        await old_runner
    monkeypatch.setattr(comparisons, "score_cases", score)
    await comparison.execute(recovered, new_lease)
    view = await routes.get_candidate(4, session, ctx)
    assert view.comparison_run.state == "succeeded"
    assert view.comparison_run.completed_cases == _HELD_OUT
    assert view.version == bound.version + 1
    baseline = await session.get(Model, bound.baseline_model_id)
    candidate = await session.get(PostTrainingCandidate, bound.id)
    updated = await session.get(
        PostTrainingCandidateComparison, run.id, populate_existing=True
    )
    expected_results = [
        {"output": f"Held-out prompt {index}", "valid": True}
        for index in range(_HELD_OUT)
    ]
    assert candidate.baseline_evidence == {
        "case_digest": run.case_digest,
        "model_version": comparisons._model_version(baseline),
        "generation": f"running-{baseline.id}",
        "results": expected_results,
        "critical_cases": [1],
    }
    assert candidate.compared_by == ctx.user.id
    assert updated.results == expected_results


@pytest.mark.parametrize(
    "change",
    [
        "generation",
        "case_digest",
        "candidate_version",
        "served_model",
        "job_attempt",
        "job_state",
        "candidate_state",
        "runtime_unready",
    ],
)
@pytest.mark.asyncio
async def test_comparison_fails_when_inputs_change_during_scoring(
    workflow, monkeypatch, change
):
    session, ctx = workflow
    bound = await routes.bind_candidate(
        4, CandidateBind(baseline_model_id=10, route_target_id=30), session, ctx
    )
    queued = await routes.compare_candidate(
        4, CandidateCompare(stage="baseline", version=bound.version), session, ctx
    )
    run, lease = await _claim(queued.comparison_run.id)
    monkeypatch.setattr(envs, "POST_TRAINING_COMPARE_CONCURRENCY", 5)

    async def change_during_batch(runtime, cases, sandbox):
        if change == "served_model":
            raise service.ServedModelMismatch()
        if change == "generation":
            comparisons._runtime.side_effect = None
            comparisons._runtime.return_value = SimpleNamespace(generation="restarted")
        elif change == "runtime_unready":
            comparisons._runtime.side_effect = None
            comparisons._runtime.return_value = None
        elif change == "case_digest":
            dataset = await session.get(PostTrainingDataset, 3)
            dataset.evaluation_rows = [
                _row("Replaced prompt"),
                *dataset.evaluation_rows[1:],
            ]
            await session.commit()
        elif change == "candidate_version":
            candidate = await session.get(PostTrainingCandidate, bound.id)
            candidate.version += 1
            await session.commit()
        elif change == "candidate_state":
            candidate = await session.get(PostTrainingCandidate, bound.id)
            candidate.state = "rolled_back"
            await session.commit()
        else:
            job = await session.get(PostTrainingJob, 4)
            if change == "job_state":
                job.state = "running"
            else:
                job.attempt += 1
            await session.commit()
        return [dict(output="2", valid=True) for _ in cases]

    score = AsyncMock(side_effect=change_during_batch)
    monkeypatch.setattr(comparisons, "score_cases", score)
    await comparisons.CandidateComparisonExecutor(AsyncMock()).execute(run, lease)
    view = await routes.get_candidate(4, session, ctx)
    assert view.comparison_run.state == "failed"
    expected = {
        "generation": "changed during scoring",
        "case_digest": "changed during scoring",
        "candidate_version": "Candidate changed",
        "served_model": "unexpected served model",
        "job_attempt": "The candidate is no longer bound to the completed attempt",
        "job_state": "The candidate is no longer bound to the completed attempt",
        "candidate_state": "This candidate can no longer be scored",
        "runtime_unready": "Wait for the baseline inference deployment to be ready",
    }
    assert expected[change] in view.comparison_run.error
    assert view.comparison_run.completed_cases == (0 if change == "served_model" else 5)
    assert not view.baseline_evaluated
    score.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("candidate_passes", [True, False])
async def test_bind_compare_promote_and_restore_route(
    workflow, monkeypatch, candidate_passes
):
    session, ctx = workflow
    bind = CandidateBind(baseline_model_id=10, route_target_id=30)
    view = await routes.bind_candidate(4, bind, session, ctx)
    assert view.model_id != 10 and view.version == 1 and view.state == "bound"
    assert view.route_name == "production" and not view.can_publish
    assert (await session.get(ModelRouteTarget, 30)).model_id == 10
    # Startup reconciliation must preserve isolation even with a mounted LoRA.
    deployed = await session.get(Model, view.model_id)
    await create_lora_model_routes(
        session, deployed, access_policy=deployed.access_policy, generic_proxy=False
    )
    assert not (
        await session.exec(
            select(ModelRouteTarget.id).where(
                ModelRouteTarget.model_id == view.model_id,
                col(ModelRouteTarget.deleted_at).is_(None),
            )
        )
    ).all()
    with pytest.raises(ConflictException) as error:
        await routes.bind_candidate(4, bind, session, ctx)
    assert 'already has a candidate' in error.value.message

    # The baseline answers half the cases; a passing candidate fixes the rest
    # without breaking any, a failing one ties the baseline exactly.
    report = [
        {"correct": index % 2 == 0, "output": "2" if index % 2 == 0 else "1"}
        for index in range(_HELD_OUT)
    ]
    candidate_report = (
        [{"correct": True, "output": "2"}] * _HELD_OUT
        if candidate_passes
        else list(report)
    )
    monkeypatch.setattr(
        comparisons, "score_cases", AsyncMock(side_effect=[report, candidate_report])
    )
    with pytest.raises(ConflictException) as error:
        await routes.compare_candidate(
            4, CandidateCompare(stage="candidate", version=1), session, ctx
        )
    assert 'Score the current baseline' in error.value.message
    await session.rollback()
    view = await _score_comparison(session, ctx, "baseline", 1)
    assert view.baseline_evaluated and view.version == 2 and view.comparison is None
    view = await _score_comparison(session, ctx, "candidate", 2)
    assert view.state == "evaluated" and view.comparison.evaluated == _HELD_OUT
    assert view.comparison.paired == _HELD_OUT
    if not candidate_passes:
        assert (view.comparison.b, view.comparison.c) == (0, 0)
        assert [reason.code for reason in view.comparison.reasons] == ["not_better"]
        assert not view.can_publish and not view.comparison.passed
        assert 'release gate' in view.blocker
        with pytest.raises(ConflictException) as error:
            await routes.publish_candidate(4, _change(view), session, ctx)
        assert 'release gate' in error.value.message
        assert (await session.get(ModelRouteTarget, 30)).model_id == 10
        return

    assert (view.comparison.b, view.comparison.c) == (0, _HELD_OUT // 2)
    assert view.comparison.p_value < envs.POST_TRAINING_GATE_ALPHA
    assert view.can_publish and view.comparison.passed
    stale = _change(view)
    original = await session.get(ModelRouteTarget, 30)
    await original.update(session, {"weight": 75})
    with pytest.raises(ConflictException) as error:
        await routes.publish_candidate(4, stale, session, ctx)
    assert 'Model route changed' in error.value.message
    await session.rollback()
    view = await routes.get_candidate(4, session, ctx)
    publish = _change(view)
    view = await routes.publish_candidate(4, publish, session, ctx)
    target = await session.get(ModelRouteTarget, 30)
    assert view.can_rollback and view.state == "published" and view.version == 4
    assert (
        target.model_id == view.model_id
        and target.overridden_model_name == f"{view.model_name}:trained"
    )
    assert target.weight == 75
    with pytest.raises(ConflictException) as error:
        await routes.publish_candidate(4, publish, session, ctx)
    assert 'Candidate changed' in error.value.message
    await session.rollback()
    view = await routes.rollback_candidate(4, _change(view), session, ctx)
    target = await session.get(ModelRouteTarget, 30)
    assert view.state == "rolled_back" and view.version == 5 and not view.can_rollback
    assert (target.model_id, target.overridden_model_name, target.weight) == (
        10,
        None,
        75,
    )


@pytest.mark.asyncio
async def test_candidate_does_not_cross_tenant_scope(workflow):
    session, ctx = workflow
    ctx.current_principal_id = 2
    with pytest.raises(NotFoundException):
        await routes.bind_candidate(
            4, CandidateBind(baseline_model_id=10, route_target_id=30), session, ctx
        )


@pytest.mark.asyncio
async def test_comparison_run_is_visible_only_with_its_job(workflow):
    session, ctx = workflow
    view = await routes.bind_candidate(
        4, CandidateBind(baseline_model_id=10, route_target_id=30), session, ctx
    )
    payload = CandidateCompare(stage="baseline", version=view.version)
    view = await routes.compare_candidate(4, payload, session, ctx)
    ctx.current_principal_id = 2
    with pytest.raises(NotFoundException):
        await routes.compare_candidate(4, payload, session, ctx)
    with pytest.raises(NotFoundException):
        await routes.cancel_candidate_comparison(
            4, CandidateComparisonCancel(version=view.version), session, ctx
        )
    with pytest.raises(NotFoundException):
        await routes.get_candidate(4, session, ctx)
    ctx.current_principal_id = 1
    assert (
        await routes.get_candidate(4, session, ctx)
    ).comparison_run.state == "queued"


@pytest.mark.asyncio
async def test_worker_scoring_sends_only_the_prompt_and_rejects_wrong_model(
    monkeypatch,
):
    endpoint = httpx.URL("http://worker.local:10150/v1/chat/completions")
    runtime = service.ScoringInstance(
        endpoint, "model-1-2.dns", "test-token", "candidate:trained", "generation"
    )
    case = service.HeldOutCase(_row("Question")["messages"], "2")
    served = [runtime.served_name, "baseline"]

    def request_handler(request: httpx.Request):
        assert request.url == endpoint
        assert request.headers[router_header_key] == runtime.registry_name
        assert request.headers["Authorization"] == "Bearer test-token"
        body = json.loads(request.content)
        assert body["model"] == runtime.served_name
        assert body["messages"] == case.messages and "expected" not in body
        assert body["temperature"] == 0 and body["stream"] is False
        return httpx.Response(
            200,
            json={"model": served.pop(0), "choices": [{"message": {"content": "2"}}]},
        )

    client = httpx.AsyncClient
    monkeypatch.setattr(
        service.httpx,
        "AsyncClient",
        lambda **kwargs: client(
            transport=httpx.MockTransport(request_handler), **kwargs
        ),
    )
    [report] = await service.score_cases(runtime, [case], AsyncMock())
    assert (report["output"], report["correct"], report["method"]) == (
        "2",
        True,
        "text",
    )
    assert report["latency_ms"] >= 0
    with pytest.raises(service.ServedModelMismatch):
        await service.score_cases(runtime, [case], AsyncMock())


def _paired(*, both=0, neither=0, b=0, c=0, invalid=0):
    """Aligned baseline and candidate results with the given pair counts.

    ``b`` cases are correct only for the baseline and ``c`` only for the
    candidate; ``invalid`` cases have an unscored candidate result.
    """
    first, second = [], []
    for count, base_ok, cand_ok in (
        (b, True, False),
        (c, False, True),
        (both, True, True),
        (neither, False, False),
    ):
        first += [{"correct": base_ok, "output": ""} for _ in range(count)]
        second += [{"correct": cand_ok, "output": ""} for _ in range(count)]
    first += [{"correct": True, "output": "2", "valid": True}] * invalid
    second += [{"correct": False, "output": "", "valid": False}] * invalid
    return first, second


_THRESHOLDS = dict(minimum_pairs=30, alpha=0.05, max_invalid_ratio=0.1)


@pytest.mark.parametrize(
    ("pairs", "critical", "codes"),
    [
        pytest.param(dict(both=30, b=5, c=5), [], ["not_better"], id="tie"),
        pytest.param(dict(both=35), [], ["not_better"], id="identical"),
        pytest.param(dict(both=20, b=8, c=4), [], ["not_better"], id="worse"),
        pytest.param(dict(both=27, b=1, c=12), [], [], id="significant"),
        pytest.param(
            dict(both=31, b=3, c=6), [], ["not_significant"], id="not-significant"
        ),
        pytest.param(
            dict(both=27, b=1, c=12), [1], ["critical_regression"], id="critical"
        ),
        pytest.param(
            dict(both=20, c=15, invalid=5),
            [],
            ["invalid_ratio"],
            id="too-many-unscored",
        ),
        pytest.param(dict(both=21, c=15, invalid=4), [], [], id="unscored-at-limit"),
        pytest.param(
            dict(both=20, c=15, invalid=1),
            [36],
            ["critical_incomplete"],
            id="protected-unscored",
        ),
        pytest.param(
            dict(both=14, c=15), [], ["insufficient_pairs"], id="too-few-pairs"
        ),
    ],
)
def test_release_gate_requires_a_significant_paired_improvement(pairs, critical, codes):
    baseline, candidate = _paired(**pairs)
    gate = service.release_gate(baseline, candidate, critical, **_THRESHOLDS)
    assert [reason["code"] for reason in gate["reasons"]] == codes
    assert gate["passed"] is (not codes)
    assert gate["paired"] == len(baseline) - pairs.get("invalid", 0)
    assert (gate["b"], gate["c"]) == (pairs.get("b", 0), pairs.get("c", 0))
    assert gate["invalid"] == pairs.get("invalid", 0)
    assert all(reason["message"] for reason in gate["reasons"])
    if gate["paired"]:
        low, high = gate["ci95"]
        assert low <= gate["diff"] <= high


def test_release_gate_reports_statistics_and_thresholds():
    baseline, candidate = _paired(both=27, b=1, c=12)
    gate = service.release_gate(baseline, candidate, [], **_THRESHOLDS)
    # One-sided exact McNemar: P(X >= 12 | X ~ Binomial(13, 0.5)) = 14 / 8192.
    assert gate["p_value"] == pytest.approx(14 / 8192)
    assert gate["diff"] == pytest.approx(11 / 40)
    assert (gate["baseline_correct"], gate["candidate_correct"]) == (28, 39)
    assert gate["policy"] == "mcnemar_exact_v1"
    assert (gate["minimum_cases"], gate["alpha"], gate["max_invalid_ratio"]) == (
        30,
        0.05,
        0.1,
    )
    not_significant = service.release_gate(
        *_paired(both=31, b=3, c=6), [], **_THRESHOLDS
    )
    reason = not_significant["reasons"][0]
    assert reason["params"] == {"p_value": not_significant["p_value"], "alpha": 0.05}
    assert "McNemar" in reason["message"]


def test_stored_legacy_comparison_is_judged_by_the_current_gate(monkeypatch):
    # Results stored before per-case validity existed count as scored.
    baseline = [{"correct": False, "output": "1"}] * 5 + [
        {"correct": True, "output": "2"}
    ] * (MINIMUM_CASES - 5)
    candidate = [{"correct": True, "output": "2"}] * MINIMUM_CASES
    evidence = dict(case_digest="same", results=baseline, critical_cases=[])
    state = SimpleNamespace(
        baseline_evidence=evidence,
        candidate_evidence=dict(evidence, results=candidate),
    )
    comparison = routes._comparison(state)
    assert comparison["paired"] == MINIMUM_CASES and comparison["invalid"] == 0
    assert (comparison["b"], comparison["c"]) == (0, 5)
    assert comparison["p_value"] == pytest.approx(1 / 32)
    assert [reason["code"] for reason in comparison["reasons"]] == [
        "insufficient_pairs"
    ]
    assert CandidateComparisonPublic.model_validate(comparison).reasons

    monkeypatch.setattr(envs, "POST_TRAINING_GATE_MIN_PAIRS", MINIMUM_CASES)
    assert routes._comparison(state)["passed"]
    monkeypatch.setattr(envs, "POST_TRAINING_GATE_ALPHA", 0.01)
    assert [r["code"] for r in routes._comparison(state)["reasons"]] == [
        "not_significant"
    ]


@pytest.mark.asyncio
async def test_capabilities_publish_the_gate_thresholds(monkeypatch):
    monkeypatch.setattr(envs, "POST_TRAINING_GATE_MIN_PAIRS", 50)
    monkeypatch.setattr(envs, "POST_TRAINING_COMPARE_MAX_CASES", 120)
    capabilities = await routes.get_candidate_capabilities()
    assert capabilities["minimum_cases"] == 50
    assert capabilities["maximum_cases"] == 120
    assert capabilities["gate"] == dict(
        policy="mcnemar_exact_v1",
        minimum_pairs=50,
        alpha=envs.POST_TRAINING_GATE_ALPHA,
        max_invalid_ratio=envs.POST_TRAINING_GATE_MAX_INVALID_RATIO,
    )


@pytest.mark.asyncio
async def test_bind_requires_enough_held_out_rows_to_pass_the_gate(
    workflow, monkeypatch
):
    session, ctx = workflow
    monkeypatch.setattr(envs, "POST_TRAINING_GATE_MIN_PAIRS", _HELD_OUT + 1)
    with pytest.raises(InvalidException) as error:
        await routes.bind_candidate(
            4, CandidateBind(baseline_model_id=10, route_target_id=30), session, ctx
        )
    assert f"Provide {_HELD_OUT + 1} to" in error.value.message


@pytest.mark.asyncio
async def test_publish_requires_the_latest_comparison_to_pass(workflow, monkeypatch):
    session, ctx = workflow
    view = await routes.bind_candidate(
        4, CandidateBind(baseline_model_id=10, route_target_id=30), session, ctx
    )
    baseline, improved = _paired(both=_HELD_OUT - 12, c=12)
    _, tied = _paired(both=_HELD_OUT - 12, neither=12)
    monkeypatch.setattr(
        comparisons, "score_cases", AsyncMock(side_effect=[baseline, improved, tied])
    )
    view = await _score_comparison(session, ctx, "baseline", view.version)
    view = await _score_comparison(session, ctx, "candidate", view.version)
    assert view.comparison.passed and view.can_publish
    view = await _score_comparison(session, ctx, "candidate", view.version)
    assert not view.comparison.passed and not view.can_publish
    with pytest.raises(ConflictException) as error:
        await routes.publish_candidate(4, _change(view), session, ctx)
    assert 'release gate' in error.value.message
    await session.rollback()
    with pytest.raises(ConflictException) as error:
        await routes.rollback_candidate(4, _change(view), session, ctx)
    assert 'published state' in error.value.message
    assert (await session.get(ModelRouteTarget, 30)).model_id == 10


def _scoring_runtime():
    return service.ScoringInstance(
        httpx.URL("http://worker.local:10150/v1/chat/completions"),
        "model-1-2.dns",
        "test-token",
        "candidate:trained",
        "generation",
    )


def _transport(monkeypatch, handler):
    client = httpx.AsyncClient
    monkeypatch.setattr(
        service.httpx,
        "AsyncClient",
        lambda **kwargs: client(transport=httpx.MockTransport(handler), **kwargs),
    )


@pytest.mark.asyncio
async def test_one_failed_case_is_unscored_without_voiding_the_comparison(
    monkeypatch,
):
    runtime = _scoring_runtime()
    cases = [
        service.HeldOutCase(_row(f"Question {index}")["messages"], "2")
        for index in range(4)
    ]
    sent = []

    def handler(request: httpx.Request):
        body = json.loads(request.content)
        prompt = body["messages"][-1]["content"]
        sent.append(body)
        if prompt == "Question 1":
            return httpx.Response(500, json={"error": "overloaded"})
        if prompt == "Question 2":
            raise httpx.ReadTimeout("slow", request=request)
        if prompt == "Question 3":
            return httpx.Response(200, json={"model": runtime.served_name})
        return httpx.Response(
            200,
            json={
                "model": runtime.served_name,
                "choices": [{"message": {"content": "2"}}],
            },
        )

    _transport(monkeypatch, handler)
    reports = await service.score_cases(runtime, cases, AsyncMock())
    assert [report["valid"] for report in reports] == [True, False, False, False]
    assert [report.get("error") for report in reports] == [
        None,
        "request_failed",
        "timeout",
        "invalid_response",
    ]
    assert reports[0]["correct"] and not any(r["correct"] for r in reports[1:])
    assert all(body["max_tokens"] == 512 for body in sent)


@pytest.mark.asyncio
async def test_comparison_uses_request_timeouts_without_a_total_budget(monkeypatch):
    runtime = _scoring_runtime()
    cases = [service.HeldOutCase(_row("Slow question")["messages"], "2")]

    async def handler(request: httpx.Request):
        await asyncio.sleep(0.02)
        timeouts = request.extensions["timeout"]
        assert timeouts["connect"] == 30.0
        assert timeouts["read"] == 513.0
        return httpx.Response(
            200,
            json={
                "model": runtime.served_name,
                "choices": [{"message": {"content": "2"}}],
            },
        )

    monkeypatch.setenv("GPUSTACK_POST_TRAINING_COMPARE_TIMEOUT_SECONDS", "1")
    monkeypatch.setattr(
        envs, "POST_TRAINING_COMPARE_TIMEOUT_SECONDS", 0.001, raising=False
    )
    monkeypatch.setattr(envs, "POST_TRAINING_COMPARE_REQUEST_TIMEOUT_SECONDS", 45)
    monkeypatch.setattr(envs, "POST_TRAINING_EVAL_TIMEOUT_BASE", 1.0)
    monkeypatch.setattr(envs, "POST_TRAINING_EVAL_TIMEOUT_PER_TOKEN", 1.0)
    monkeypatch.setattr(envs, "POST_TRAINING_EVAL_TIMEOUT_MAX", 600.0)
    _transport(monkeypatch, handler)
    [report] = await service.score_cases(runtime, cases, AsyncMock())
    assert report["valid"] and report["correct"]


def test_held_out_set_over_the_comparison_limit_is_rejected(monkeypatch):
    monkeypatch.setattr(envs, "POST_TRAINING_COMPARE_MAX_CASES", MINIMUM_CASES)
    dataset = SimpleNamespace(
        evaluation_rows=[_row(f"Held-out {i}") for i in range(MINIMUM_CASES + 1)],
        rows=[],
        validation_rows=[],
    )
    with pytest.raises(InvalidException) as error:
        held_out_cases(dataset)
    assert "GPUSTACK_POST_TRAINING_COMPARE_MAX_CASES" in error.value.message
    # A stored comparison over the same rows remains readable.
    assert len(held_out_cases(dataset, maximum=10_000)) == MINIMUM_CASES + 1
