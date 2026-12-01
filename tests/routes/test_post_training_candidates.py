import json
from types import SimpleNamespace
from unittest.mock import AsyncMock
from zipfile import ZipFile

import httpx
import pytest
import pytest_asyncio
from sqlalchemy.ext.asyncio import create_async_engine
from sqlmodel import col, select
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.api.exceptions import (
    ConflictException,
    InvalidException,
    NotFoundException,
)
from gpustack.api.tenant import TenantContext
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
    CandidateRouteChange,
    PostTrainingCandidate,
)
from gpustack.schemas.principals import Principal, PrincipalType
from gpustack.server import post_training_candidates as service
from gpustack.server.lora_model_routes import create_lora_model_routes
from gpustack.server.post_training_candidates import (
    MINIMUM_CASES,
    adapter_fingerprint,
    held_out_cases,
    matches_reference,
    stage_adapter,
)

_SNAPSHOT = "/models/fixture"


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
    engine = create_async_engine("sqlite+aiosqlite://")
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
    evaluation = [_row(f"Held-out prompt {index}") for index in range(MINIMUM_CASES)]
    archive = tmp_path / "artifact.zip"
    _archive(archive)
    monkeypatch.setenv(
        "GPUSTACK_POST_TRAINING_CANDIDATE_ROOT", str(tmp_path / "shared")
    )
    monkeypatch.setattr(routes, "_archive_path", lambda job: archive)
    # The comparison service uses the Worker proxy. Simulate deterministic model outputs
    # here while exercising the deployment and route transaction against real SQL tables.
    monkeypatch.setattr(
        routes,
        "_runtime",
        AsyncMock(
            side_effect=lambda session, cluster, model, **_: SimpleNamespace(
                generation=f"running-{model.id}"
            )
        ),
    )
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

    report = [{"correct": True, "output": "2"}] * MINIMUM_CASES
    candidate_report = [
        {"correct": candidate_passes, "output": "2" if candidate_passes else "1"}
    ] * MINIMUM_CASES
    monkeypatch.setattr(
        routes, "score_cases", AsyncMock(side_effect=[report, candidate_report])
    )
    with pytest.raises(ConflictException) as error:
        await routes.compare_candidate(
            4, CandidateCompare(stage="candidate", version=1), session, ctx
        )
    assert 'Score the current baseline' in error.value.message
    await session.rollback()
    view = await routes.compare_candidate(
        4, CandidateCompare(stage="baseline", version=1), session, ctx
    )
    assert view.baseline_evaluated and view.version == 2 and view.comparison is None
    view = await routes.compare_candidate(
        4, CandidateCompare(stage="candidate", version=2), session, ctx
    )
    assert view.state == "evaluated" and view.comparison.evaluated == MINIMUM_CASES
    if not candidate_passes:
        assert not view.can_publish and not view.comparison.passed
        with pytest.raises(ConflictException) as error:
            await routes.publish_candidate(4, _change(view), session, ctx)
        assert 'non-regression gate' in error.value.message
        assert (await session.get(ModelRouteTarget, 30)).model_id == 10
        return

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
    [report] = await service.score_cases(runtime, [case])
    assert (report["output"], report["correct"], report["method"]) == (
        "2",
        True,
        "text",
    )
    assert report["latency_ms"] >= 0
    with pytest.raises(ConflictException):
        await service.score_cases(runtime, [case])
