from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from gpustack.api.exceptions import ConflictException
from gpustack.schemas.models import ModelCreate, PDCommitContext, PDPlanCommit
from gpustack.schemas.pd_mode_resolution import (
    PDDeploymentPlan,
    PDDeploymentResolution,
    PDResolutionReason,
)
from gpustack.server import pd_plan_commit
from gpustack.server import pd_mode_resolver


@pytest.fixture
def draft():
    return ModelCreate(
        name="qa-model",
        source="local_path",
        local_path="/models/qa",
        cluster_id=2,
        backend="vLLM",
        roles=[{"name": "prefill"}, {"name": "decode"}, {"name": "router"}],
        disaggregation={"mode": "vllm-nixl"},
    )


@pytest.fixture
def preview(monkeypatch, draft):
    monkeypatch.setattr(
        pd_mode_resolver,
        "get_global_config",
        lambda: SimpleNamespace(jwt_secret_key="fixture"),
    )
    context = PDCommitContext(expected_saved_revision=13, expected_running_revision=12)
    plan = PDDeploymentPlan(
        mode="vllm-nixl",
        topology="pd",
        recipe_revision=1,
        router="vLLM Router",
        mode_spec={"name": "vllm-nixl"},
        catalog_digest="fixture",
        roles={
            "prefill": {
                "command_source": "image_entrypoint",
                "artifact": {"image_name": "example/runner:release"},
            }
        },
    )
    resolution = AsyncMock(
        return_value=PDDeploymentResolution(status="satisfied", plan=plan)
    )
    monkeypatch.setattr(pd_plan_commit, "load_pd_deployment_resolution", resolution)
    token = pd_mode_resolver.prepare_pd_preview_token(
        draft,
        plan,
        owner_principal_id=5,
        cluster_id=2,
        model_id=7,
        context=context,
        resolution=resolution.return_value,
    )
    return SimpleNamespace(
        context=context,
        plan=plan,
        resolution=resolution,
        commit=PDPlanCommit(preview_token=token, **context.model_dump()),
    )


@pytest.mark.asyncio
async def test_commit_recomputes_plan_and_excludes_write_credentials(draft, preview):
    draft.pd_plan_commit = preview.commit
    result = await pd_plan_commit.confirm_pd_plan(
        None, draft, preview.context, owner_principal_id=5, cluster_id=2, model_id=7
    )
    assert result == preview.plan
    preview.resolution.assert_awaited_once()
    assert "pd_plan_commit" not in draft.model_dump()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "changed", ["saved", "running", "target", "draft", "facts", "eligibility"]
)
async def test_commit_rejects_changed_context_or_inputs(draft, preview, changed):
    draft.pd_plan_commit = preview.commit
    context = preview.context
    if changed in ("saved", "running", "target"):
        context = context.model_copy(update={f"expected_{changed}_revision": 14})
    elif changed == "draft":
        draft.local_path = "/models/changed"
    elif changed == "facts":
        preview.resolution.return_value.plan.catalog_digest = "changed"
    else:
        preview.resolution.return_value.status = "needs_confirmation"
    with pytest.raises(ConflictException):
        await pd_plan_commit.confirm_pd_plan(
            None, draft, context, owner_principal_id=5, cluster_id=2, model_id=7
        )


@pytest.mark.asyncio
async def test_commit_accepts_only_admitted_image_warnings(draft, preview):
    draft.pd_plan_commit = preview.commit
    result = preview.resolution.return_value
    result.status = "needs_confirmation"
    result.reasons = [
        PDResolutionReason(code=code, role="prefill", message="verification needed")
        for code in ("connector_dependency_unconfirmed", "image_identity_unconfirmed")
    ]
    # A token signed before the warnings appeared must be rejected.
    with pytest.raises(ConflictException):
        await pd_plan_commit.confirm_pd_plan(
            None, draft, preview.context, owner_principal_id=5, cluster_id=2, model_id=7
        )

    assert pd_mode_resolver.resolution_can_commit(result)
    refreshed = pd_mode_resolver.prepare_pd_preview_token(
        draft,
        preview.plan,
        owner_principal_id=5,
        cluster_id=2,
        model_id=7,
        context=preview.context,
        resolution=result,
    )
    draft.pd_plan_commit = PDPlanCommit(
        preview_token=refreshed, **preview.context.model_dump()
    )
    assert (
        await pd_plan_commit.confirm_pd_plan(
            None, draft, preview.context, owner_principal_id=5, cluster_id=2, model_id=7
        )
        == preview.plan
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "blocker",
    [
        "connector_dependency_missing",
        "worker_unconfirmed",
        "router_bundle_unconfirmed",
        "feature_capability_unavailable",
        "image_unresolved",
        "version_unconfirmed",
    ],
)
async def test_commit_never_accepts_image_warning_with_a_blocker(
    draft, preview, blocker
):
    draft.pd_plan_commit = preview.commit
    result = preview.resolution.return_value
    result.status = "needs_confirmation"
    result.reasons = [
        PDResolutionReason(code=code, role="prefill", message="verification needed")
        for code in ("image_identity_unconfirmed", blocker)
    ]
    with pytest.raises(ConflictException):
        await pd_plan_commit.confirm_pd_plan(
            None, draft, preview.context, owner_principal_id=5, cluster_id=2, model_id=7
        )


@pytest.mark.asyncio
async def test_confirm_pd_plan_uses_pre_probed_epd_image_input_without_remote_probe(
    monkeypatch,
):
    from gpustack.scheduler import calculator
    from gpustack.schemas.models import ModelCreate
    from gpustack.schemas.workers import GPUDeviceStatus, Worker, WorkerStatus
    from tests.pd_role_catalog import role_catalog

    monkeypatch.setattr(
        pd_mode_resolver,
        "get_global_config",
        lambda: SimpleNamespace(jwt_secret_key="fixture"),
    )
    epd_draft = ModelCreate(
        name="epd-qa",
        source="huggingface",
        huggingface_repo_id="org/text-only",
        cluster_id=2,
        backend="vLLM",
        backend_version="0.33.0",
        roles=[
            {"name": "encoder", "replicas": 1},
            {"name": "prefill", "replicas": 1},
            {"name": "decode", "replicas": 1},
            {"name": "router", "replicas": 1},
        ],
        disaggregation={"mode": "vllm-nixl", "topology": "epd"},
        meta={},
    )
    worker = Worker(
        id=1,
        name="w1",
        cluster_id=2,
        worker_version=pd_mode_resolver.__version__,
        status=WorkerStatus(
            kernel={"name": "Linux", "architecture": "x86_64"},
            pd_execution_versions=[pd_mode_resolver.PD_EXECUTION_SCHEMA_VERSION],
            gpu_devices=[
                GPUDeviceStatus(
                    index=0,
                    name="H100",
                    vendor="nvidia",
                    type="cuda",
                    runtime_version="12.4",
                )
            ],
        ),
    )
    runner = SimpleNamespace(
        service="vllm",
        backend="cuda",
        backend_variant=None,
        backend_version="12.4",
        service_version="0.33.0",
        platform="linux/amd64",
        docker_image="example/vllm:0.33.0",
        deprecated=False,
        image_manifest_digest="sha256:" + "a" * 64,
        dependencies={"nixl": "0.1.0", "mooncake-transfer-engine": "0.3.9"},
        bundles=None,
    )
    monkeypatch.setattr(
        pd_mode_resolver.Worker, "all_by_fields", AsyncMock(return_value=[worker])
    )
    monkeypatch.setattr(
        pd_mode_resolver, "_visible_pd_backends", AsyncMock(return_value={})
    )
    monkeypatch.setattr(
        pd_mode_resolver.RunnerOverrideEntry,
        "all_by_fields",
        AsyncMock(return_value=[]),
    )
    monkeypatch.setattr(
        pd_mode_resolver, "_worker_runners", lambda *args: {"vLLM": [runner]}
    )
    monkeypatch.setattr(
        pd_mode_resolver,
        "active_role_images",
        AsyncMock(return_value=role_catalog()),
    )

    remote_probe = AsyncMock(return_value={"architectures": ["LlamaForCausalLM"]})
    monkeypatch.setattr(calculator, "get_pretrained_config_with_workers", remote_probe)

    context = PDCommitContext(expected_saved_revision=1)
    preview_res = await pd_mode_resolver.load_pd_deployment_resolution(
        None, epd_draft, owner_principal_id=5, cluster_id=2
    )
    assert preview_res.plan is not None
    assert any(r.code == "image_input_unsupported" for r in preview_res.reasons)
    assert remote_probe.await_count == 1
    token = pd_mode_resolver.prepare_pd_preview_token(
        epd_draft,
        preview_res.plan,
        owner_principal_id=5,
        cluster_id=2,
        model_id=7,
        context=context,
        resolution=preview_res,
    )
    epd_draft.pd_plan_commit = PDPlanCommit(
        preview_token=token, **context.model_dump()
    )

    remote_probe.reset_mock()
    # Probe outside the lock, then forbid remote probing during confirm_pd_plan.
    probe = await pd_plan_commit.prepare_pd_plan_probe(
        None, epd_draft, owner_principal_id=5, cluster_id=2
    )
    assert probe.image_input_checked is True
    assert probe.image_input_supported is False
    assert remote_probe.await_count == 1

    forbidden_probe = AsyncMock(
        side_effect=AssertionError("remote probe must not run inside confirm_pd_plan")
    )
    monkeypatch.setattr(
        calculator, "get_pretrained_config_with_workers", forbidden_probe
    )

    committed = await pd_plan_commit.confirm_pd_plan(
        None,
        epd_draft,
        context,
        owner_principal_id=5,
        cluster_id=2,
        model_id=7,
        probe=probe,
    )
    assert committed == preview_res.plan
    forbidden_probe.assert_not_awaited()


@pytest.mark.asyncio
async def test_confirm_pd_plan_uses_pre_probed_layout_config_without_remote_probe(
    monkeypatch,
):
    from gpustack.scheduler import scheduler
    from gpustack.schemas.models import ModelCreate
    from gpustack.schemas.workers import GPUDeviceStatus, Worker, WorkerStatus
    from tests.pd_role_catalog import role_catalog

    monkeypatch.setattr(
        pd_mode_resolver,
        "get_global_config",
        lambda: SimpleNamespace(jwt_secret_key="fixture"),
    )
    ascend_draft = ModelCreate(
        name="ascend-qa",
        source="local_path",
        local_path="/model",
        cluster_id=2,
        backend="vLLM",
        backend_version="0.30.0",
        roles=[
            {"name": "prefill", "replicas": 1},
            {"name": "decode", "replicas": 1},
            {"name": "router", "replicas": 1, "backend": "MindIE-Motor"},
        ],
        disaggregation={"mode": "vllm-ascend-mooncake", "topology": "pd"},
    )
    worker = Worker(
        id=1,
        name="npu-1",
        cluster_id=2,
        worker_version=pd_mode_resolver.__version__,
        status=WorkerStatus(
            kernel={"name": "Linux", "architecture": "aarch64"},
            pd_execution_versions=[pd_mode_resolver.PD_EXECUTION_SCHEMA_VERSION],
            gpu_devices=[
                GPUDeviceStatus(
                    index=0,
                    name="Ascend 910B",
                    vendor="ascend",
                    type="cann",
                    arch_family="910b",
                    runtime_version="8.0",
                )
            ],
        ),
    )
    ascend_runner = SimpleNamespace(
        service="vllm",
        backend="cann",
        backend_variant="910b",
        backend_version="8.0",
        service_version="0.30.0",
        platform="linux/arm64",
        docker_image="example/runner:cann-vllm0.30.0",
        deprecated=False,
        image_manifest_digest="sha256:" + "d" * 64,
        dependencies={"mooncake-transfer-engine": "0.3.11.post1"},
        bundles=None,
    )
    monkeypatch.setattr(
        pd_mode_resolver.Worker, "all_by_fields", AsyncMock(return_value=[worker])
    )
    monkeypatch.setattr(
        pd_mode_resolver, "_visible_pd_backends", AsyncMock(return_value={})
    )
    monkeypatch.setattr(
        pd_mode_resolver.RunnerOverrideEntry,
        "all_by_fields",
        AsyncMock(return_value=[]),
    )
    monkeypatch.setattr(
        pd_mode_resolver, "_worker_runners", lambda *args: {"vLLM": [ascend_runner]}
    )
    monkeypatch.setattr(
        pd_mode_resolver, "active_role_images", AsyncMock(return_value=role_catalog())
    )
    layout_loader = AsyncMock(return_value=SimpleNamespace(model_type="deepseek_v4"))
    monkeypatch.setattr(scheduler, "get_pretrained_config_with_workers", layout_loader)

    context = PDCommitContext(expected_saved_revision=1)
    preview_res = await pd_mode_resolver.load_pd_deployment_resolution(
        None, ascend_draft, owner_principal_id=5, cluster_id=2
    )
    assert preview_res.status == "satisfied", preview_res.reasons
    assert layout_loader.await_count == 1
    token = pd_mode_resolver.prepare_pd_preview_token(
        ascend_draft,
        preview_res.plan,
        owner_principal_id=5,
        cluster_id=2,
        model_id=7,
        context=context,
        resolution=preview_res,
    )
    ascend_draft.pd_plan_commit = PDPlanCommit(
        preview_token=token, **context.model_dump()
    )

    layout_loader.reset_mock()
    probe = await pd_plan_commit.prepare_pd_plan_probe(
        None, ascend_draft, owner_principal_id=5, cluster_id=2
    )
    assert probe.layout_config_checked is True
    assert layout_loader.await_count == 1

    forbidden_layout = AsyncMock(
        side_effect=AssertionError("layout probe must not run inside confirm_pd_plan")
    )
    monkeypatch.setattr(
        scheduler, "get_pretrained_config_with_workers", forbidden_layout
    )

    committed = await pd_plan_commit.confirm_pd_plan(
        None,
        ascend_draft,
        context,
        owner_principal_id=5,
        cluster_id=2,
        model_id=7,
        probe=probe,
    )
    assert committed == preview_res.plan
    forbidden_layout.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "status,reason_code",
    [
        ("needs_confirmation", "version_unconfirmed"),
        ("needs_confirmation", "version_unverified_range"),
        ("mismatch", "version_mismatch"),
    ],
)
async def test_commit_permits_signed_warnings_and_runnable_conflicts(
    draft, preview, status, reason_code
):
    result = preview.resolution.return_value
    result.status = status
    result.reasons = [
        PDResolutionReason(code=reason_code, role="prefill", message="review needed")
    ]
    assert pd_mode_resolver.resolution_can_commit(result)
    refreshed = pd_mode_resolver.prepare_pd_preview_token(
        draft,
        preview.plan,
        owner_principal_id=5,
        cluster_id=2,
        model_id=7,
        context=preview.context,
        resolution=result,
    )
    draft.pd_plan_commit = PDPlanCommit(
        preview_token=refreshed, **preview.context.model_dump()
    )
    committed = await pd_plan_commit.confirm_pd_plan(
        None, draft, preview.context, owner_principal_id=5, cluster_id=2, model_id=7
    )
    assert committed == preview.plan


@pytest.mark.asyncio
async def test_commit_rejects_resolution_without_plan(draft, preview):
    result = preview.resolution.return_value
    result.status = "mismatch"
    result.plan = None
    assert not pd_mode_resolver.resolution_can_commit(result)
    draft.pd_plan_commit = preview.commit
    with pytest.raises(ConflictException):
        await pd_plan_commit.confirm_pd_plan(
            None, draft, preview.context, owner_principal_id=5, cluster_id=2, model_id=7
        )


@pytest.mark.asyncio
async def test_unrelated_edit_preserves_baseline_recipe_revision_on_preview_and_commit(
    monkeypatch,
):
    from gpustack.api.tenant import TenantContext
    from gpustack.routes import pd_modes
    from gpustack.schemas.model_revisions import ModelRevision
    from gpustack.schemas.models import Model, ModelUpdate
    from gpustack.schemas.pd_mode_resolution import PDDeploymentResolveRequest
    from gpustack.schemas.principals import OrgRole, Principal, PrincipalType
    from gpustack.server.model_revisions import deployment_spec

    monkeypatch.setattr(
        pd_mode_resolver,
        "get_global_config",
        lambda: SimpleNamespace(jwt_secret_key="fixture"),
    )

    base = {
        "name": "vllm-pd",
        "source": "local_path",
        "local_path": "/model",
        "replicas": 1,
        "backend": "vLLM",
        "backend_version": "0.33.0",
        "disaggregation": {"mode": "vllm-nixl", "topology": "pd"},
        "roles": [
            {"name": "prefill", "replicas": 1},
            {"name": "decode", "replicas": 1},
            {"name": "router", "replicas": 1},
        ],
    }
    stored = Model.model_validate(
        {
            **base,
            "id": 42,
            "cluster_id": 3,
            "owner_principal_id": 12,
            "distributed_inference_across_workers": True,
        }
    )
    runner = SimpleNamespace(
        service_version="0.33.0",
        docker_image="example/vllm:0.33.0",
        platform="linux/amd64",
        image_manifest_digest="sha256:" + "1" * 64,
        dependencies={"nixl-cu12": "1", "vllm-router": "0.1.17"},
        bundles=[
            {
                "name": "vllm-router",
                "version": "0.1.17",
                "entrypoint": "/usr/local/bin/vllm-router",
                "args": [],
                "launch_mode": "native_binary",
                "cli_flags": ["--enable-igw"],
            }
        ],
    )
    # Existing saved revision is on recipe_revision=1 (even though 0.33.0 qualifies for Rev 2).
    rev1_draft = ModelCreate.model_validate(
        {
            **base,
            "cluster_id": 3,
            "disaggregation": {
                "mode": "vllm-nixl",
                "topology": "pd",
                "recipe_revision": 1,
            },
        }
    )
    rev1_plan = pd_mode_resolver.resolve_pd_deployment(
        rev1_draft, {"nvidia"}, {}, {"vLLM": [runner]}
    ).plan
    assert rev1_plan.recipe_revision == 1
    saved_revision = ModelRevision(
        id=10,
        model_id=42,
        revision=1,
        spec=deployment_spec(stored),
        plan=rev1_plan.model_dump(mode="json"),
    )

    fake_session = SimpleNamespace(exec=AsyncMock())
    monkeypatch.setattr(
        pd_plan_commit, "latest_revision", AsyncMock(return_value=saved_revision)
    )
    monkeypatch.setattr(Model, "one_by_id", AsyncMock(return_value=stored))
    monkeypatch.setattr(
        pd_modes.Cluster,
        "one_by_id",
        AsyncMock(return_value=SimpleNamespace(id=3, owner_principal_id=12, deleted_at=None)),
    )
    context = PDCommitContext(expected_saved_revision=1)
    monkeypatch.setattr(pd_modes, "pd_commit_context", AsyncMock(return_value=context))

    async def fake_resolve(_session, spec, *, owner_principal_id, cluster_id):
        return pd_mode_resolver.resolve_pd_deployment(
            spec, {"nvidia"}, {}, {"vLLM": [runner]}
        )

    monkeypatch.setattr(pd_modes, "load_pd_deployment_resolution", fake_resolve)
    monkeypatch.setattr(pd_plan_commit, "load_pd_deployment_resolution", fake_resolve)

    ctx = TenantContext(
        user=Principal(id=22, kind=PrincipalType.USER),
        is_platform_admin=False,
        current_principal_id=12,
        org_role=OrgRole.OWNER,
    )

    # 1. Unrelated edit (replicas + env) preserves recipe_revision=1 on preview AND commit.
    unrelated = {
        **base,
        "env": {"VLLM_LOGGING_LEVEL": "INFO"},
        "roles": [
            {"name": "prefill", "replicas": 2},
            {"name": "decode", "replicas": 1},
            {"name": "router", "replicas": 1},
        ],
    }
    preview_res = await pd_modes.resolve_pd_deployment(
        fake_session,
        ctx,
        PDDeploymentResolveRequest.model_validate(
            {"model_id": 42, "deployment": unrelated}
        ),
    )
    assert preview_res.status == "satisfied", preview_res.reasons
    assert preview_res.plan.recipe_revision == 1
    assert preview_res.can_commit
    assert preview_res.preview_token

    update = ModelUpdate.model_validate(
        {
            **unrelated,
            "pd_plan_commit": {
                **preview_res.commit_context.model_dump(),
                "preview_token": preview_res.preview_token,
            },
        }
    )
    committed = await pd_plan_commit.confirm_pd_plan(
        fake_session,
        update,
        context,
        owner_principal_id=12,
        cluster_id=3,
        model_id=42,
    )
    assert committed.recipe_revision == 1

    # 2. Explicit catalog update bypass (preserve_baseline_recipe_revision=False) upgrades to Rev 2.
    upgrade_res = pd_mode_resolver.resolve_pd_deployment(
        ModelUpdate.model_validate(base), {"nvidia"}, {}, {"vLLM": [runner]}
    )
    assert upgrade_res.plan.recipe_revision == 2
    upgrade_token = pd_mode_resolver.prepare_pd_preview_token(
        ModelUpdate.model_validate(base),
        upgrade_res.plan,
        owner_principal_id=12,
        cluster_id=3,
        model_id=42,
        context=context,
        resolution=upgrade_res,
    )
    upgrade_update = ModelUpdate.model_validate(
        {
            **base,
            "pd_plan_commit": {
                **context.model_dump(),
                "preview_token": upgrade_token,
            },
        }
    )
    upgraded = await pd_plan_commit.confirm_pd_plan(
        fake_session,
        upgrade_update,
        context,
        owner_principal_id=12,
        cluster_id=3,
        model_id=42,
        preserve_baseline_recipe_revision=False,
    )
    assert upgraded.recipe_revision == 2

    # 3. Changing a recipe-matching input (backend_version) allows resolving the latest active revision (Rev 2).
    runner_34 = SimpleNamespace(**{**vars(runner), "service_version": "0.34.0"})

    async def fake_resolve_34(_session, spec, *, owner_principal_id, cluster_id):
        return pd_mode_resolver.resolve_pd_deployment(
            spec, {"nvidia"}, {}, {"vLLM": [runner_34]}
        )

    monkeypatch.setattr(pd_modes, "load_pd_deployment_resolution", fake_resolve_34)
    version_changed = {**base, "backend_version": "0.34.0"}
    changed_preview = await pd_modes.resolve_pd_deployment(
        fake_session,
        ctx,
        PDDeploymentResolveRequest.model_validate(
            {"model_id": 42, "deployment": version_changed}
        ),
    )
    assert changed_preview.status == "satisfied", changed_preview.reasons
    assert changed_preview.plan.recipe_revision == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("for_update", [False, True])
async def test_pd_commit_context_and_baseline_respect_for_update(
    monkeypatch, for_update
):
    from sqlalchemy.dialects import mysql, postgresql
    from gpustack.schemas.models import Model, PDRevisionState
    from gpustack.server.model_revisions import pd_revision_status

    model = Model(
        id=9,
        name="lock-check",
        source="local_path",
        local_path="/model",
        cluster_id=2,
        owner_principal_id=5,
        backend="vLLM",
        disaggregation={"mode": "vllm-nixl"},
        pd_revision_state=PDRevisionState(running_revision_id=10),
    )
    session = SimpleNamespace(
        exec=AsyncMock(return_value=SimpleNamespace(all=lambda: [(10, 3)]))
    )
    ctx = await pd_plan_commit.pd_commit_context(session, model, for_update=for_update)
    assert ctx.expected_saved_revision == 3
    assert ctx.expected_running_revision == 3
    statement = session.exec.await_args.args[0]
    for dialect in (mysql.dialect(), postgresql.dialect()):
        assert ("FOR UPDATE" in str(statement.compile(dialect=dialect))) == for_update

    # Also verify pd_revision_status directly accepts for_update.
    session.exec.reset_mock()
    status = await pd_revision_status(session, model, for_update=for_update)
    assert status.saved_revision == 3
    direct_stmt = session.exec.await_args.args[0]
    for dialect in (mysql.dialect(), postgresql.dialect()):
        assert (
            "FOR UPDATE" in str(direct_stmt.compile(dialect=dialect))
        ) == for_update


@pytest.mark.asyncio
async def test_confirm_pd_plan_locks_latest_revision_when_preserving_baseline(
    draft, preview, monkeypatch
):
    fake_session = SimpleNamespace(exec=AsyncMock())
    latest_mock = AsyncMock(return_value=None)
    monkeypatch.setattr(pd_plan_commit, "latest_revision", latest_mock)

    # Read-only preview keeps for_update=False.
    await pd_plan_commit.preserved_baseline_recipe_revision(fake_session, draft, 7)
    latest_mock.assert_awaited_once_with(fake_session, 7, for_update=False)

    # Commit path locks latest_revision with for_update=True.
    latest_mock.reset_mock()
    draft.pd_plan_commit = preview.commit
    await pd_plan_commit.confirm_pd_plan(
        fake_session, draft, preview.context, owner_principal_id=5, cluster_id=2, model_id=7
    )
    latest_mock.assert_awaited_once_with(fake_session, 7, for_update=True)
