import json
from zipfile import ZipFile

import httpx
import pytest
import pytest_asyncio
from fastapi import FastAPI
from sqlalchemy.ext.asyncio import create_async_engine
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.api.auth import get_current_user
from gpustack.api.exceptions import ConflictException, register_handlers
from gpustack.api.tenant import TenantContext, get_tenant_context
from gpustack.routes.plugins.capability_policy import CapabilityPolicy
from gpustack.routes.routes import management_router
from gpustack.schemas.clusters import Cluster
from gpustack.schemas.links import ModelRoutePrincipalLink
from gpustack.schemas.model_provider import ModelProvider
from gpustack.schemas.model_revisions import ModelRevision
from gpustack.schemas.model_routes import AccessPolicyEnum, ModelRoute, ModelRouteTarget
from gpustack.schemas.models import BackendEnum, Model, SourceEnum
from gpustack.schemas.post_training import PostTrainingDataset, PostTrainingJob
from gpustack.schemas.post_training_candidates import PostTrainingCandidate
from gpustack.schemas.principals import Principal, PrincipalType
from gpustack.schemas.workers import Worker, WorkerStateEnum
from gpustack.routes import model_routes
from gpustack.schemas.model_routes import ModelRouteTargetUpdateItem
from gpustack.server.db import get_session
from gpustack.server.lora_model_routes import create_lora_model_routes
from gpustack.server.post_training_candidates import (
    CANDIDATE_WORKER_LABEL,
    case_digest,
    file_sha256,
    held_out_cases,
    stage_adapter,
)

_PATH = "/v2/post-training/jobs/4/deployment"
_BASE = "/models/snapshots/trained-base"
_LABELS = {CANDIDATE_WORKER_LABEL: "enabled"}


def _archive(path, model_id=_BASE, *, revision=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(path, "w") as archive:
        archive.writestr("adapter_model.safetensors", "tensor test fixture")
        archive.writestr(
            "adapter_config.json",
            json.dumps(
                dict(
                    peft_type="LORA",
                    base_model_name_or_path=model_id,
                    r=8,
                    revision=revision,
                )
            ),
        )
        archive.writestr("training-notes.txt", "training metadata")


@pytest_asyncio.fixture
async def deployment(tmp_path, config, monkeypatch, request):
    engine = create_async_engine("sqlite+aiosqlite://")
    tables = (
        Principal,
        Cluster,
        Worker,
        PostTrainingDataset,
        PostTrainingJob,
        PostTrainingCandidate,
        Model,
        ModelRevision,
        ModelRoute,
        ModelRouteTarget,
        ModelRoutePrincipalLink,
        ModelProvider,
        CapabilityPolicy,
    )
    async with engine.begin() as conn:
        for schema in tables:
            await conn.run_sync(schema.__table__.create)
    archive = tmp_path / "post-training-artifacts" / "4" / "2.zip"
    _archive(archive)
    mount = tmp_path / "shared"
    mount.mkdir()
    monkeypatch.setattr(config, "data_dir", str(tmp_path))
    monkeypatch.setenv("GPUSTACK_POST_TRAINING_ENABLED", "true")
    monkeypatch.setenv("GPUSTACK_POST_TRAINING_CANDIDATE_ROOT", str(mount))
    actor = Principal(id=7, name="admin", kind=PrincipalType.USER, is_admin=True)
    ctx = TenantContext(
        user=actor, is_platform_admin=True, current_principal_id=9, org_role=None
    )
    legacy = getattr(request, "param", False)
    job = PostTrainingJob(
        id=4,
        owner_principal_id=None if legacy else 9,
        cluster_id=2,
        dataset_id=3,
        name="job",
        recipe="dpo",
        model_id=_BASE,
        model_source=None if legacy else "local_path",
        max_steps=3,
        state="succeeded",
        attempt=2,
        artifact="adapter",
    )
    worker = Worker(
        id=5,
        cluster_id=2,
        owner_principal_id=9,
        name="worker",
        hostname="worker",
        ip="192.0.2.1",
        ifname="eth0",
        port=10150,
        worker_uuid="worker",
        status=None,
        state=WorkerStateEnum.READY,
        labels=_LABELS,
    )
    async with AsyncSession(engine, expire_on_commit=False) as session:
        session.add_all(
            [
                Principal(id=1, name="platform", kind=PrincipalType.ORG),
                Principal(id=9, name="training", kind=PrincipalType.ORG),
                Cluster(id=2, name="training-cluster", owner_principal_id=9),
                PostTrainingDataset(
                    id=3,
                    name="dataset",
                    owner_principal_id=9,
                    row_count=1,
                    rows=[{}],
                    validation_row_count=0,
                    evaluation_row_count=0,
                    validation_rows=[],
                    evaluation_rows=[],
                ),
                actor,
                job,
                worker,
            ]
        )
        await session.commit()

        async def get_test_session():
            yield session

        app = FastAPI()
        register_handlers(app)
        app.include_router(management_router)
        app.dependency_overrides[get_session] = get_test_session
        app.dependency_overrides[get_current_user] = lambda: actor
        app.dependency_overrides[get_tenant_context] = lambda: ctx
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            yield client, session, ctx, job, worker, mount, archive
    await engine.dispose()


_HELD_OUT = 40


async def _bind_candidate(
    session, mount, archive, *, improved=12, regressed=0, attempt=2, state="evaluated"
):
    """Store a candidate for job 4 whose latest comparison has the given pairs."""
    dataset = await session.get(PostTrainingDataset, 3)
    dataset.rows = [{"messages": [{"role": "user", "content": "Train"}]}]
    dataset.evaluation_rows = [
        {"messages": [{"role": "user", "content": f"Held-out {i}"}], "answer": "2"}
        for i in range(_HELD_OUT)
    ]
    dataset.evaluation_row_count = _HELD_OUT
    session.add(dataset)
    digest = case_digest(held_out_cases(dataset, recipe="dpo"))
    staged = stage_adapter(
        root=mount, job_id=4, attempt=2, model_id=_BASE, archive=archive, publish=False
    )
    unchanged = _HELD_OUT - improved - regressed
    baseline = [True] * regressed + [False] * improved + [True] * unchanged
    contender = [False] * regressed + [True] * improved + [True] * unchanged

    def evidence(outcomes):
        return dict(
            case_digest=digest,
            results=[{"correct": ok, "output": ""} for ok in outcomes],
            critical_cases=[],
        )

    candidate = PostTrainingCandidate(
        job_id=4,
        attempt=attempt,
        owner_principal_id=9,
        model_id=90,
        model_name="post-training-4-2",
        baseline_model_id=91,
        route_id=92,
        route_target_id=93,
        artifact_sha256=staged.artifact_sha256,
        adapter_path=str(staged.path),
        adapter_sha256=staged.adapter_sha256,
        model_version="0" * 64,
        version=3,
        state=state,
        created_by=7,
        baseline_evidence=evidence(baseline),
        candidate_evidence=evidence(contender),
    )
    session.add(candidate)
    await session.commit()
    return candidate


async def _artifact_routes(session, model_id):
    return (
        await session.exec(
            select(ModelRoute).where(ModelRoute.created_model_id == model_id)
        )
    ).all()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "backend_version,memory_budget", [(None, None), ("0.19.0", 0.15)]
)
async def test_deploys_current_adapter_in_isolation_without_candidate(
    deployment, backend_version, memory_budget
):
    client, session, _, job, _, mount, archive = deployment
    session.add(ModelRoute(name="fine-tuned:trained", owner_principal_id=1))
    await session.commit()

    response = await client.get(_PATH)
    assert response.status_code == 200, response.text
    readiness = response.json()
    route_gate = readiness.pop("route_gate")
    assert readiness == dict(
        deployable=True,
        reason=None,
        default_name="post-training-4-2-trained",
        cluster_id=2,
        cluster_name="training-cluster",
        base_model=_BASE,
        backend="vLLM",
        attempt=2,
        worker_selector=_LABELS,
    )
    assert route_gate["passed"] is False and route_gate["comparison"] is None
    assert "release gate" in route_gate["reason"]
    assert not list(mount.iterdir())

    payload = {"name": "fine-tuned"}
    if backend_version is not None:
        payload["backend_version"] = backend_version
    if memory_budget is not None:
        payload["gpu_memory_utilization"] = memory_budget
    response = await client.post(_PATH, json=payload)
    assert response.status_code == 201, response.text
    (model,) = (await session.exec(select(Model))).all()
    assert response.json() == dict(
        model_id=model.id, model_name="fine-tuned", route_name=None
    )
    assert model.cluster_id == job.cluster_id
    assert model.owner_principal_id == job.owner_principal_id
    assert model.local_path == job.model_id
    assert model.source == SourceEnum.LOCAL_PATH
    assert model.backend == BackendEnum.VLLM
    assert model.backend_version == backend_version
    expected_parameters = ["--load-format=safetensors"]
    if memory_budget is not None:
        expected_parameters.append(f"--gpu-memory-utilization={memory_budget}")
    assert model.backend_parameters == expected_parameters
    assert model.worker_selector == _LABELS
    assert model.distributed_inference_across_workers is False
    assert model.access_policy == AccessPolicyEnum.ALLOWED_PRINCIPALS
    digest = file_sha256(archive)
    assert model.meta["post_training_artifact"] == dict(
        job_id=4, attempt=2, sha256=digest, isolated=True
    )
    adapter = mount / "4" / f"2-{digest}"
    assert {p.name for p in adapter.iterdir()} == {
        "adapter_model.safetensors",
        "adapter_config.json",
    }
    assert model.lora_list[0].local_path == str(adapter)
    # No primary or LoRA route exists, and reconciliation never adds one.
    assert not await _artifact_routes(session, model.id)
    await create_lora_model_routes(
        session, model, access_policy=model.access_policy, generic_proxy=False
    )
    assert not await _artifact_routes(session, model.id)
    # Nor can an existing route be pointed at the isolated deployment.
    with pytest.raises(ConflictException) as error:
        await model_routes.validate_targets(
            session,
            [ModelRouteTargetUpdateItem(model_id=model.id, weight=100)],
            route_owner_principal_id=9,
        )
    assert "release gate" in error.value.message

    duplicate = await client.post(_PATH, json=payload)
    assert duplicate.status_code == 409, duplicate.text
    assert len((await session.exec(select(Model))).all()) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "setup,reason",
    [
        ("none", "Bind this training attempt"),
        ("tie", "a tie or a net regression never passes"),
        ("not-significant", "not significant"),
        ("stale-attempt", "different artifact"),
        ("rolled-back", "rolled back"),
        ("changed-held-out", "held-out dataset changed"),
    ],
)
async def test_model_route_requires_a_passed_release_gate(deployment, setup, reason):
    client, session, _, _, _, mount, archive = deployment
    if setup == "tie":
        await _bind_candidate(session, mount, archive, improved=4, regressed=4)
    elif setup == "not-significant":
        await _bind_candidate(session, mount, archive, improved=6, regressed=3)
    elif setup == "stale-attempt":
        await _bind_candidate(session, mount, archive, attempt=1)
    elif setup == "rolled-back":
        await _bind_candidate(session, mount, archive, state="rolled_back")
    elif setup == "changed-held-out":
        await _bind_candidate(session, mount, archive)
        dataset = await session.get(PostTrainingDataset, 3)
        dataset.evaluation_rows = [
            *dataset.evaluation_rows[1:],
            {"messages": [{"role": "user", "content": "A new prompt"}], "answer": "2"},
        ]
        session.add(dataset)
        await session.commit()

    readiness = (await client.get(_PATH)).json()
    assert readiness["deployable"] is True
    assert readiness["route_gate"]["passed"] is False
    assert reason in readiness["route_gate"]["reason"]

    for payload in (
        {"name": "fine-tuned", "enable_model_route": True},
        {"attempt": 2, "deployment": _deployment_form(enable_model_route=True)},
    ):
        response = await client.post(_PATH, json=payload)
        assert response.status_code == 409, response.text
        assert "release gate" in response.json()["message"]
        assert reason in response.json()["message"]
    assert not (await session.exec(select(Model))).all()
    assert not (await session.exec(select(ModelRoute))).all()
    assert not list(mount.iterdir())

    # The isolated deployment stays available whatever the gate says.
    response = await client.post(_PATH, json={"name": "isolated"})
    assert response.status_code == 201, response.text
    assert response.json()["route_name"] is None


@pytest.mark.asyncio
async def test_model_route_after_release_gate_references_the_comparison(deployment):
    client, session, _, _, _, mount, archive = deployment
    session.add(ModelRoute(name="fine-tuned:trained", owner_principal_id=1))
    candidate = await _bind_candidate(session, mount, archive)

    readiness = (await client.get(_PATH)).json()
    gate = readiness["route_gate"]
    assert gate["passed"] is True and gate["reason"] is None
    assert (gate["candidate_id"], gate["candidate_version"]) == (candidate.id, 3)
    assert (gate["comparison"]["b"], gate["comparison"]["c"]) == (0, 12)

    response = await client.post(
        _PATH, json={"name": "fine-tuned", "enable_model_route": True}
    )
    assert response.status_code == 201, response.text
    (model,) = (await session.exec(select(Model))).all()
    assert response.json() == dict(
        model_id=model.id,
        model_name="fine-tuned",
        route_name="training/fine-tuned:trained",
    )
    record = model.meta["post_training_artifact"]
    assert record["isolated"] is False
    assert record["sha256"] == candidate.artifact_sha256
    assert record["release_gate"]["candidate_id"] == candidate.id
    assert record["release_gate"]["candidate_version"] == 3
    assert record["release_gate"]["policy"] == "mcnemar_exact_v1"
    assert (record["release_gate"]["b"], record["release_gate"]["c"]) == (0, 12)
    assert record["release_gate"]["p_value"] == pytest.approx(2**-12)

    routes = (await session.exec(select(ModelRoute))).all()
    child = next(
        r
        for r in routes
        if r.name == "fine-tuned:trained" and r.owner_principal_id == 9
    )
    assert child.created_model_id == model.id
    assert child.access_policy == AccessPolicyEnum.ALLOWED_PRINCIPALS
    (target,) = await ModelRouteTarget.all_by_field(session, "route_id", child.id)
    assert target.model_id == model.id
    assert target.overridden_model_name == child.name
    (grant,) = await ModelRoutePrincipalLink.all_by_field(session, "route_id", child.id)
    assert grant.principal_id == 9
    original = next(r for r in routes if r.owner_principal_id == 1)
    assert original.created_model_id is None


def _deployment_form(**overrides):
    return {
        "name": "from-local-file",
        "cluster_id": 2,
        "source": "local_path",
        "local_path": _BASE,
        "backend": "vLLM",
        "enable_model_route": False,
        "distributed_inference_across_workers": False,
        **overrides,
    }


@pytest.mark.asyncio
async def test_deployment_accepts_standard_local_file_options(deployment):
    client, session, _, _, worker, mount, archive = deployment
    worker.labels = {**_LABELS, "rack": "lab"}
    await session.commit()
    response = await client.post(
        _PATH,
        json={
            "attempt": 2,
            "deployment": _deployment_form(
                description="Serving a trained model from the deployment form",
                replicas=2,
                backend_version="0.33.0",
                backend_parameters=["--gpu-memory-utilization", "0.25"],
                distributed_inference_across_workers=None,
                worker_selector={"rack": "lab"},
                gpu_selector={"gpu_ids": ["worker:cuda:0"], "gpus_per_replica": 1},
                lora_list=[
                    {
                        "lora_name": "extra",
                        "source": "local_path",
                        "local_path": "/models/extra",
                    }
                ],
            ),
        },
    )
    assert response.status_code == 201, response.text
    assert response.json()["route_name"] is None
    model = await Model.one_by_id(session, response.json()["model_id"])
    assert model.description == "Serving a trained model from the deployment form"
    assert model.replicas == 2
    assert model.backend_version == "0.33.0"
    assert model.backend_parameters == [
        "--load-format=safetensors",
        "--gpu-memory-utilization",
        "0.25",
    ]
    assert model.worker_selector == {**_LABELS, "rack": "lab"}
    assert model.gpu_selector.gpu_ids == ["worker:cuda:0"]
    assert model.distributed_inference_across_workers is False
    assert model.access_policy == AccessPolicyEnum.ALLOWED_PRINCIPALS
    digest = file_sha256(archive)
    assert model.meta["post_training_artifact"] == dict(
        job_id=4, attempt=2, sha256=digest, isolated=True
    )
    assert [(item.lora_name, item.local_path) for item in model.lora_list] == [
        ("from-local-file:trained", str(mount / "4" / f"2-{digest}")),
        ("from-local-file:extra", "/models/extra"),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "overrides,message",
    [
        ({"cluster_id": 11}, "training cluster"),
        ({"local_path": "/models/unrelated"}, "training base"),
        ({"backend": "SGLang"}, "vLLM"),
        ({"distributed_inference_across_workers": True}, "single-worker"),
        ({"worker_selector": {CANDIDATE_WORKER_LABEL: "disabled"}}, "shared"),
        ({"image_name": "other:vllm"}, "standard vLLM runtime"),
        ({"run_command": "vllm serve"}, "standard vLLM runtime"),
        (
            {"backend_parameters": ["--gpu-memory-utilization=0.25 --lora_modules=[]"]},
            "lora-modules",
        ),
        ({"backend_parameters": ["--load-format", "pt"]}, "Safetensors"),
        ({"lora_list": [{"lora_name": "trained"}]}, "reserved"),
        ({"lora_list": [{"lora_name": "from-local-file:trained"}]}, "reserved"),
    ],
)
async def test_deployment_form_keeps_trained_identity(deployment, overrides, message):
    client, session, _, _, _, mount, _ = deployment
    response = await client.post(
        _PATH, json={"attempt": 2, "deployment": _deployment_form(**overrides)}
    )
    assert response.status_code == 400, response.text
    assert message in response.json()["message"]
    assert not (await session.exec(select(Model))).all()
    assert not list(mount.iterdir())


@pytest.mark.asyncio
async def test_deployment_form_rejects_stale_attempt(deployment):
    client, session, _, _, _, mount, _ = deployment
    response = await client.post(
        _PATH, json={"attempt": 1, "deployment": _deployment_form()}
    )
    assert response.status_code == 409, response.text
    assert "attempt has changed" in response.json()["message"]
    assert not (await session.exec(select(Model))).all()
    assert not list(mount.iterdir())


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "condition,reason",
    [
        ("running", "succeeded"),
        ("missing-archive", "archive is missing"),
        ("invalid-archive", "ZIP archive is invalid"),
        ("wrong-base", "base does not match"),
        ("missing-mount", "shared adapter mount"),
        ("unavailable-worker", "ready Worker"),
        ("cross-tenant-cluster", "training cluster"),
        ("huggingface", "Hugging Face revision"),
        ("modelscope", "ModelScope snapshot"),
    ],
)
async def test_deployment_reports_blocker_and_rechecks_on_create(
    deployment, condition, reason
):
    client, session, _, job, worker, mount, archive = deployment
    assert (await client.get(_PATH)).json()["deployable"] is True
    if condition == "running":
        job.state = "running"
    elif condition == "missing-archive":
        job.attempt += 1
    elif condition == "invalid-archive":
        archive.write_bytes(b"invalid archive")
    elif condition == "wrong-base":
        _archive(archive, "/models/different")
    elif condition == "missing-mount":
        mount.rmdir()
    elif condition == "unavailable-worker":
        worker.unreachable = True
    elif condition == "cross-tenant-cluster":
        session.add(Cluster(id=6, name="other-cluster", owner_principal_id=1))
        job.cluster_id = 6
    else:
        job.model_source = condition
        job.model_id = "namespace/model"
        _archive(archive, job.model_id, revision="a" * 40)
    await session.commit()

    response = await client.get(_PATH)
    assert response.status_code == 200, response.text
    assert response.json()["deployable"] is False
    assert reason in response.json()["reason"]
    if condition == "cross-tenant-cluster":
        assert response.json()["cluster_name"] is None

    rejected = await client.post(_PATH, json={"name": "fine-tuned"})
    assert rejected.status_code == 409, rejected.text
    assert reason in rejected.json()["message"]
    assert not (await session.exec(select(Model))).all()


@pytest.mark.asyncio
async def test_deployment_rejects_changes_to_published_adapter(deployment):
    client, session, _, _, _, mount, archive = deployment
    assert (await client.post(_PATH, json={"name": "first"})).status_code == 201
    adapter = mount / "4" / f"2-{file_sha256(archive)}"
    (adapter / "adapter_model.bin").write_text("unexpected file")

    response = await client.get(_PATH)
    assert response.status_code == 200, response.text
    assert response.json()["deployable"] is False
    assert "staged adapter was modified" in response.json()["reason"]
    assert (await client.post(_PATH, json={"name": "second"})).status_code == 409
    assert len((await session.exec(select(Model))).all()) == 1


@pytest.mark.asyncio
async def test_deployment_rolls_back_create_if_child_route_is_taken(deployment):
    client, session, _, _, _, mount, archive = deployment
    await _bind_candidate(session, mount, archive)
    session.add(ModelRoute(name="fine-tuned:trained", owner_principal_id=9))
    await session.commit()

    response = await client.post(
        _PATH, json={"name": "fine-tuned", "enable_model_route": True}
    )
    assert response.status_code == 400, response.text
    assert not (await session.exec(select(Model))).all()
    (route,) = (await session.exec(select(ModelRoute))).all()
    assert route.name == "fine-tuned:trained"
    assert route.created_model_id is None
    assert not (await session.exec(select(ModelRouteTarget))).all()
    assert not (await session.exec(select(ModelRevision))).all()


@pytest.mark.asyncio
@pytest.mark.parametrize("deployment", [True], indirect=True)
async def test_legacy_job_inherits_its_visible_clusters_owner(deployment):
    client, session, ctx, *_ = deployment
    ctx.current_principal_id = 1
    assert (await client.get(_PATH)).status_code == 404
    assert (await client.post(_PATH, json={"name": "fine-tuned"})).status_code == 404

    ctx.current_principal_id = 9
    readiness = await client.get(_PATH)
    assert readiness.status_code == 200, readiness.text
    assert readiness.json()["deployable"] is True
    response = await client.post(_PATH, json={"name": "fine-tuned"})
    assert response.status_code == 201, response.text
    model = await Model.one_by_id(session, response.json()["model_id"])
    assert model.owner_principal_id == 9


@pytest.mark.asyncio
async def test_deployment_requires_admin_and_job_visibility(deployment):
    client, _, ctx, *_ = deployment
    actor = ctx.user
    actor.is_admin = False
    assert (await client.get(_PATH)).status_code == 403
    actor.is_admin = True
    ctx.current_principal_id = 1
    assert (await client.get(_PATH)).status_code == 404
    assert (await client.post(_PATH, json={"name": "fine-tuned"})).status_code == 404


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "fields",
    [
        {"local_path": "override"},
        {"backend_parameters": ["--trust-remote-code"]},
        {"cluster_id": 1},
        {"gpu_memory_utilization": 0.01},
        {"gpu_memory_utilization": 1.0},
        {"gpu_memory_utilization": "NaN"},
    ],
)
async def test_deployment_rejects_unsupported_inputs(deployment, fields):
    client, *_ = deployment
    response = await client.post(_PATH, json={"name": "fine-tuned", **fields})
    assert response.status_code == 422, response.text
