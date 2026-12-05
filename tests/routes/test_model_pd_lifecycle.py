"""Saved PD lifecycle transitions: turning PD off, starting a stopping
deployment, Worker reports without an execution, rollback and import."""

from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from gpustack.api.exceptions import ConflictException, ForbiddenException
from gpustack.routes import model_revisions as revision_routes
from gpustack.routes import models as routes
from gpustack.schemas.model_revisions import ModelRevision, ModelRollbackRequest
from gpustack.schemas.models import (
    DisaggregationSpec,
    Model,
    ModelCreate,
    ModelInstance,
    ModelUpdate,
    PDRevisionState,
    RoleSpec,
)
from gpustack.schemas.principals import PrincipalType
from gpustack.server.model_revisions import deployment_spec

PLAN = {"schema_version": 1, "recipe_revision": 1}


def _pd_model(replicas=1, state=None) -> Model:
    return Model(
        id=1,
        name="pd",
        source="huggingface",
        huggingface_repo_id="org/model",
        owner_principal_id=5,
        cluster_id=7,
        replicas=replicas,
        distributed_inference_across_workers=True,
        disaggregation=DisaggregationSpec(mode="vllm-nixl"),
        roles=[
            RoleSpec(name="prefill", replicas=1),
            RoleSpec(name="decode", replicas=1),
        ],
        pd_revision_state=state
        or PDRevisionState(
            running_revision_id=2, last_successful_revision_id=2, execution_id="first"
        ),
    )


def _plain_update(model: Model, **changes) -> ModelUpdate:
    return ModelUpdate.model_validate(
        {**model.model_dump(), "disaggregation": None, "roles": None, **changes}
    )


@pytest.fixture
def save(monkeypatch):
    """Run ``save_model_update`` with storage replaced by recorders."""
    session = SimpleNamespace(commit=AsyncMock(), rollback=AsyncMock())
    updates = []

    async def update(model, source, **kwargs):
        updates.append(source)
        for key, value in source.items():
            setattr(model, key, value)

    async def apply(session, ctx, model, model_in, **kwargs):
        for field in ("disaggregation", "roles", "replicas", "cluster_id"):
            if field in model_in.model_fields_set:
                setattr(model, field, getattr(model_in, field))
        return model

    service = SimpleNamespace(update=AsyncMock(side_effect=update))
    monkeypatch.setattr(routes, "ModelService", lambda _: service)
    monkeypatch.setattr(routes, "_apply_model_update", AsyncMock(side_effect=apply))
    monkeypatch.setattr(routes, "revoke_model_access_cache", AsyncMock())
    monkeypatch.setattr(routes, "_restart_after_save", AsyncMock())
    monkeypatch.setattr(routes, "_live_instances", AsyncMock(return_value=[]))
    ctx = SimpleNamespace(user=SimpleNamespace(id=99, kind=PrincipalType.USER))
    return SimpleNamespace(session=session, ctx=ctx, updates=updates)


def _history(monkeypatch, model: Model, plan, saved_plan):
    latest = ModelRevision(
        id=3, model_id=model.id, revision=3, spec=deployment_spec(model), plan=plan
    )
    saved = ModelRevision(
        id=4,
        model_id=model.id,
        revision=4,
        spec=deployment_spec(model),
        plan=saved_plan,
    )
    record = AsyncMock(return_value=saved)
    monkeypatch.setattr(routes, "ensure_baseline", AsyncMock(return_value=latest))
    monkeypatch.setattr(routes, "record_update", record)
    return latest, saved, record


@pytest.mark.asyncio
@pytest.mark.parametrize("replicas", [0, 1])
async def test_turning_pd_off_saves_a_plain_revision_without_an_execution(
    save, monkeypatch, replicas
):
    model = _pd_model(replicas=replicas)
    _, _, record = _history(monkeypatch, model, PLAN, None)

    await routes.save_model_update(save.session, save.ctx, model, _plain_update(model))

    assert record.await_args.kwargs == {"plan": None}
    assert routes._apply_model_update.await_args.kwargs == {}
    assert model.pd_revision_state is None
    assert save.updates == [{"pd_revision_state": None}]
    save.session.commit.assert_awaited_once()
    save.session.rollback.assert_not_awaited()


@pytest.mark.asyncio
async def test_turning_off_a_legacy_pd_deployment_lets_it_start(save, monkeypatch):
    model = _pd_model(replicas=0, state=PDRevisionState(legacy_review_required=True))
    _, _, record = _history(monkeypatch, model, None, None)

    await routes.save_model_update(
        save.session, save.ctx, model, _plain_update(model, replicas=1)
    )

    assert model.replicas == 1
    assert model.pd_revision_state is None
    save.session.commit.assert_awaited_once()


def test_a_kept_pd_deployment_still_needs_a_preview_for_changed_settings():
    model = _pd_model()
    before = deployment_spec(model)
    latest = ModelRevision(id=3, model_id=1, revision=3, spec=before, plan=PLAN)
    model.roles[0].replicas = 1
    model.env = {"CHANGED": "1"}
    with pytest.raises(ConflictException):
        routes._updated_plan_options(model, before, latest, None, None)
    model.disaggregation = None
    model.roles = None
    assert routes._updated_plan_options(model, before, latest, None, None) == {
        "plan": None
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("turns_pd_off", [False, True])
async def test_a_stopped_pd_deployment_moves_clusters_only_with_a_plan_or_without_pd(
    turns_pd_off,
):
    model = _pd_model(replicas=0)
    changes = {"cluster_id": 8}
    model_in = (
        _plain_update(model, **changes)
        if turns_pd_off
        else ModelUpdate.model_validate({**model.model_dump(), **changes})
    )
    if turns_pd_off:
        assert (
            await routes._confirm_pd_model_update(None, None, model, model_in) is None
        )
    else:
        with pytest.raises(ConflictException) as conflict:
            await routes._confirm_pd_model_update(None, None, model, model_in)
        assert "Preview the PD deployment" in conflict.value.message


@pytest.mark.asyncio
@pytest.mark.parametrize("leftovers", [False, True])
async def test_starting_a_stopping_pd_deployment_retires_the_old_execution_first(
    save, monkeypatch, leftovers
):
    model = _pd_model(
        replicas=0,
        state=PDRevisionState(
            running_revision_id=2, last_successful_revision_id=2, execution_id="first"
        ),
    )
    _, saved, _ = _history(monkeypatch, model, PLAN, PLAN)
    old = SimpleNamespace(id=11, deleted_at=None)
    routes._live_instances.return_value = [old] if leftovers else []

    await routes.save_model_update(
        save.session,
        save.ctx,
        model,
        ModelUpdate.model_validate({**model.model_dump(), "replicas": 1}),
    )

    state = model.pd_revision_state
    assert state.target_revision_id == saved.id
    assert state.execution_id != "first"
    if leftovers:
        routes._restart_after_save.assert_awaited_once_with(save.session, model, saved)
        save.session.commit.assert_not_awaited()
    else:
        routes._restart_after_save.assert_not_awaited()
        save.session.commit.assert_awaited_once()


@pytest.mark.asyncio
async def test_restart_after_a_plain_save_retires_plain_instances(save, monkeypatch):
    model = _pd_model()
    model.disaggregation = None
    model.roles = None
    model.pd_revision_state = None
    _, saved, _ = _history(monkeypatch, model, None, None)

    await routes.save_model_update(
        save.session,
        save.ctx,
        model,
        ModelUpdate.model_validate(model.model_dump()),
        restart=True,
    )

    routes._restart_after_save.assert_awaited_once_with(save.session, model, saved)


@pytest.mark.asyncio
async def test_restart_after_saving_an_unplanned_legacy_pd_revision_is_refused(
    save, monkeypatch
):
    model = _pd_model(state=PDRevisionState(legacy_review_required=True))
    _history(monkeypatch, model, None, None)

    with pytest.raises(ConflictException) as conflict:
        await routes.save_model_update(
            save.session,
            save.ctx,
            model,
            ModelUpdate.model_validate(model.model_dump()),
            restart=True,
        )

    assert "Preview and save an execution plan" in conflict.value.message
    routes._restart_after_save.assert_not_awaited()
    save.session.commit.assert_not_awaited()
    save.session.rollback.assert_awaited_once()


@pytest.fixture
def worker_report(save, monkeypatch):
    save.ctx.user.kind = PrincipalType.SYSTEM
    save.ctx.user.worker = SimpleNamespace(id=5, cluster_id=7)
    members = AsyncMock(return_value=[])
    monkeypatch.setattr(ModelInstance, "all_by_fields", members)
    monkeypatch.setattr(
        routes,
        "ensure_baseline",
        AsyncMock(side_effect=AssertionError("Worker reports create no history")),
    )
    return members


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "state",
    [
        PDRevisionState(last_successful_revision_id=2),
        PDRevisionState(legacy_review_required=True),
    ],
)
async def test_worker_snapshot_cannot_rewrite_a_pd_deployment_without_execution(
    save, worker_report, state
):
    model = _pd_model(replicas=0, state=state)
    snapshot = ModelUpdate.model_validate({**model.model_dump(), "replicas": 1})

    with pytest.raises(ForbiddenException):
        await routes.save_model_update(save.session, save.ctx, model, snapshot)

    assert model.replicas == 0
    routes._apply_model_update.assert_not_awaited()
    assert save.updates == []


@pytest.mark.asyncio
async def test_unbound_legacy_members_report_only_observations(save, worker_report):
    model = _pd_model(state=PDRevisionState(legacy_review_required=True))
    model.meta = {"max_model_len": 1024}
    worker_report.return_value = [SimpleNamespace(pd_revision_id=None)]
    snapshot = ModelUpdate.model_validate(
        {
            **model.model_dump(),
            "replicas": 0,
            "backend_version": "reported",
            "meta": {"max_model_len": 2048},
        }
    )

    await routes.save_model_update(save.session, save.ctx, model, snapshot)

    assert save.updates == [{"meta": {"max_model_len": 2048}}]
    assert model.replicas == 1 and model.backend_version is None
    routes._apply_model_update.assert_not_awaited()
    save.session.commit.assert_awaited_once()


@pytest.fixture
def rollback(monkeypatch):
    model = _pd_model()
    latest = ModelRevision(
        id=3, model_id=1, revision=3, spec=deployment_spec(model), plan=PLAN
    )
    plain = deepcopy(latest.spec)
    plain.update(disaggregation=None, roles=None)
    target = ModelRevision(id=1, model_id=1, revision=1, spec=plain)
    save_update = AsyncMock(return_value=model)
    monkeypatch.setattr(revision_routes, "lock_model", AsyncMock(return_value=model))
    monkeypatch.setattr(
        revision_routes, "ensure_baseline", AsyncMock(return_value=latest)
    )
    monkeypatch.setattr(
        revision_routes, "_find_revision", AsyncMock(return_value=target)
    )
    monkeypatch.setattr(routes, "save_model_update", save_update)
    return SimpleNamespace(model=model, target=target, save=save_update)


@pytest.mark.asyncio
@pytest.mark.parametrize("restart", [False, True])
async def test_rollback_to_a_plain_revision_turns_pd_off(rollback, restart):
    ctx = SimpleNamespace(user=SimpleNamespace(id=99, kind=PrincipalType.USER))
    await revision_routes.rollback_model(
        None, ctx, 1, ModelRollbackRequest(target_revision=1, restart=restart)
    )

    _, _, model, model_in = rollback.save.await_args.args
    assert model_in.disaggregation is None and model_in.roles is None
    assert rollback.save.await_args.kwargs == {
        "rollback_revision": rollback.target,
        **({"restart": True} if restart else {}),
    }


@pytest.mark.asyncio
async def test_rollback_refuses_a_historical_plan_that_cannot_execute(rollback):
    rollback.target.spec["disaggregation"] = {"mode": "vllm-nixl"}
    rollback.target.spec["roles"] = deployment_spec(rollback.model)["roles"]
    rollback.target.plan = {"schema_version": 1, "recipe_revision": 1}
    ctx = SimpleNamespace(user=SimpleNamespace(id=99, kind=PrincipalType.USER))

    with pytest.raises(ConflictException) as conflict:
        await revision_routes.rollback_model(
            None, ctx, 1, ModelRollbackRequest(target_revision=1)
        )

    assert "cannot be executed" in conflict.value.message
    rollback.save.assert_not_awaited()


@pytest.mark.parametrize(
    "planned, cluster_id, pd_state, disaggregation, blocked",
    [
        (False, 8, True, True, True),
        (True, 8, True, True, False),
        (False, 7, True, True, False),
        (False, 8, False, True, False),
        (False, 8, True, False, False),
    ],
)
def test_import_moves_a_versioned_pd_deployment_only_with_a_new_plan(
    planned, cluster_id, pd_state, disaggregation, blocked
):
    existing = _pd_model(replicas=0, state=PDRevisionState() if pd_state else None)
    if not pd_state:
        existing.pd_revision_state = None
    entry = ModelCreate.model_validate(
        {
            **existing.model_dump(),
            "cluster_id": cluster_id,
            **({} if disaggregation else {"disaggregation": None, "roles": None}),
        }
    )
    blocker = routes._pd_cluster_move_blocker(existing, entry, planned)
    assert (blocker is not None) is blocked


@pytest.mark.asyncio
async def test_import_overwrite_binds_the_reused_plan_and_clears_legacy_review(
    monkeypatch,
):
    existing = _pd_model(replicas=0, state=PDRevisionState(legacy_review_required=True))
    latest = ModelRevision(
        id=3, model_id=1, revision=3, spec=deployment_spec(existing), plan=PLAN
    )
    saved = ModelRevision(id=4, model_id=1, revision=4, spec={}, plan=PLAN)
    monkeypatch.setattr(routes, "ensure_baseline", AsyncMock(return_value=latest))
    record = AsyncMock(return_value=saved)
    monkeypatch.setattr(routes, "record_update", record)

    async def update(model, source, **kwargs):
        for key, value in source.items():
            setattr(model, key, value)

    monkeypatch.setattr(
        routes,
        "ModelService",
        lambda _: SimpleNamespace(update=AsyncMock(side_effect=update)),
    )
    monkeypatch.setattr(routes, "_own_model_routes", AsyncMock(return_value=[]))
    entry = ModelCreate.model_validate({**existing.model_dump(), "replicas": 1})

    await routes._persist_model_update(
        SimpleNamespace(commit=AsyncMock()), existing, entry, 99
    )

    assert record.await_args.kwargs == {"plan": PLAN}
    state = existing.pd_revision_state
    assert not state.legacy_review_required
    assert state.target_revision_id == saved.id and state.execution_id


@pytest.mark.asyncio
@pytest.mark.parametrize("live_plain_instances", [False, True])
async def test_enabling_pd_on_running_plain_model_targets_new_revision_and_retires_instances(
    save, monkeypatch, live_plain_instances
):
    model = _pd_model(replicas=1)
    model.disaggregation = None
    model.roles = None
    model.pd_revision_state = None
    _, saved, _ = _history(monkeypatch, model, None, PLAN)
    plan_obj = SimpleNamespace(model_dump=lambda mode="json": PLAN)
    monkeypatch.setattr(
        routes, "_confirm_pd_model_update", AsyncMock(return_value=plan_obj)
    )
    plain_instance = SimpleNamespace(id=19, deleted_at=None)
    routes._live_instances.return_value = (
        [plain_instance] if live_plain_instances else []
    )
    enable_pd = ModelUpdate.model_validate(
        {
            **model.model_dump(),
            "disaggregation": {"mode": "vllm-nixl"},
            "roles": [
                {"name": "prefill", "replicas": 1},
                {"name": "decode", "replicas": 1},
            ],
        }
    )

    await routes.save_model_update(save.session, save.ctx, model, enable_pd)

    state = model.pd_revision_state
    assert state is not None
    assert state.target_revision_id == saved.id
    assert state.execution_id
    if live_plain_instances:
        routes._restart_after_save.assert_awaited_once_with(save.session, model, saved)
        save.session.commit.assert_not_awaited()
    else:
        routes._restart_after_save.assert_not_awaited()
        save.session.commit.assert_awaited_once()


@pytest.mark.asyncio
async def test_updating_running_pd_model_without_restart_keeps_active_execution(
    save, monkeypatch
):
    model = _pd_model(replicas=1)
    _, saved, _ = _history(monkeypatch, model, PLAN, PLAN)
    plan_obj = SimpleNamespace(model_dump=lambda mode="json": PLAN)
    monkeypatch.setattr(
        routes, "_confirm_pd_model_update", AsyncMock(return_value=plan_obj)
    )
    routes._live_instances.return_value = [SimpleNamespace(id=21, deleted_at=None)]

    await routes.save_model_update(
        save.session,
        save.ctx,
        model,
        ModelUpdate.model_validate(model.model_dump()),
    )

    assert model.pd_revision_state.target_revision_id is None
    assert model.pd_revision_state.execution_id == "first"
    routes._restart_after_save.assert_not_awaited()
    save.session.commit.assert_awaited_once()


@pytest.mark.asyncio
async def test_get_model_populates_pd_catalog_update_revision(monkeypatch):
    from datetime import datetime, timezone

    model = _pd_model(replicas=1)
    model.created_at = model.updated_at = datetime.now(timezone.utc)
    model.instances = []
    latest = ModelRevision(id=2, model_id=model.id, revision=2, spec={}, plan=PLAN)
    monkeypatch.setattr(routes.Model, "one_by_id", AsyncMock(return_value=model))
    monkeypatch.setattr(routes, "assert_resource_visible", lambda *_a, **_kw: None)
    monkeypatch.setattr(routes, "model_members_stale", AsyncMock(return_value=False))
    monkeypatch.setattr(routes, "is_lora_list_stale", lambda _: False)
    monkeypatch.setattr(routes, "pd_revision_status", AsyncMock(return_value=None))
    monkeypatch.setattr(routes, "model_revision_by_id", AsyncMock(return_value=latest))
    read_latest = AsyncMock(return_value=latest)
    monkeypatch.setattr(routes, "latest_revision", read_latest)
    catalog_update = AsyncMock(return_value=3)
    monkeypatch.setattr(routes, "pd_catalog_update_revision", catalog_update)
    session = object()

    public = await routes.get_model(session, SimpleNamespace(), model.id)

    assert public.pd_catalog_update_revision == 3
    read_latest.assert_awaited_once_with(session, model.id, for_update=False)
    catalog_update.assert_awaited_once_with(session, model, latest)


@pytest.mark.asyncio
async def test_get_models_include_pd_status_populates_legacy_recovery_requires_preview(
    monkeypatch,
):
    from datetime import datetime, timezone
    from gpustack.schemas.common import ListParams, Pagination

    now = datetime.now(timezone.utc)
    legacy = _pd_model(
        replicas=0, state=PDRevisionState(legacy_review_required=True)
    )
    legacy.id = 10
    legacy.created_at = legacy.updated_at = now
    legacy.instances = []
    regular = _pd_model(replicas=1)
    regular.id = 11
    regular.created_at = regular.updated_at = now
    regular.instances = []

    paginated = SimpleNamespace(
        items=[legacy, regular],
        pagination=Pagination(page=1, perPage=20, total=2, totalPage=1),
    )
    monkeypatch.setattr(
        routes.Model, "paginated_by_query", AsyncMock(return_value=paginated)
    )
    monkeypatch.setattr(
        routes, "list_pd_revision_status", AsyncMock(return_value=({}, {}))
    )
    monkeypatch.setattr(
        routes, "pd_catalog_update_revisions", AsyncMock(return_value={})
    )
    monkeypatch.setattr(routes, "tenant_list_conditions", lambda *_: [])

    class _SessionCtx:
        async def __aenter__(self):
            return object()

        async def __aexit__(self, *args):
            return False

    monkeypatch.setattr(routes, "async_session", lambda: _SessionCtx())
    ctx = SimpleNamespace(
        user=SimpleNamespace(id=1, kind=PrincipalType.USER),
        is_platform_admin=True,
        current_principal_id=None,
    )

    result = await routes.get_models(
        ctx=ctx,
        params=ListParams(page=1, perPage=20, watch=False),
        state=None,
        categories=None,
        backend=None,
        include_pd_status=True,
    )

    by_id = {item.id: item for item in result.items}
    assert by_id[10].pd_legacy_recovery_requires_preview is True
    assert by_id[11].pd_legacy_recovery_requires_preview is False


@pytest.mark.asyncio
async def test_update_model_runs_pd_probe_before_acquiring_for_update_lock(
    monkeypatch,
):
    from gpustack.schemas.models import PDPlanCommit
    from gpustack.server.pd_mode_resolver import PDModelProbe

    model = _pd_model(replicas=1)
    model_in = ModelUpdate.model_validate(
        {
            **model.model_dump(),
            "pd_plan_commit": PDPlanCommit(preview_token="tok"),
        }
    )
    events = []
    pre_probe = PDModelProbe(
        image_input_checked=True,
        image_input_supported=True,
        layout_config_checked=True,
    )

    async def fake_exec(statement):
        assert "FOR UPDATE" not in str(statement)
        events.append("unlocked_read")
        return SimpleNamespace(one_or_none=lambda: model)

    async def fake_probe(session, deployment, *, owner_principal_id, cluster_id):
        events.append("probe")
        assert (owner_principal_id, cluster_id) == (5, 7)
        return pre_probe

    async def fake_lock(session, ctx, model_id):
        events.append("lock_model")
        assert model_id == model.id
        return model

    async def fake_save(session, ctx, locked_model, incoming, **kwargs):
        events.append("save_model_update")
        assert kwargs == {"pd_probe": pre_probe}
        return locked_model

    session = SimpleNamespace(exec=AsyncMock(side_effect=fake_exec))
    ctx = SimpleNamespace(user=SimpleNamespace(id=99, kind=PrincipalType.USER))
    monkeypatch.setattr(routes, "assert_resource_visible", lambda *_a, **_kw: None)
    monkeypatch.setattr(routes, "assert_cluster_belongs_to_org", AsyncMock())
    monkeypatch.setattr(routes, "prepare_pd_plan_probe", fake_probe)
    monkeypatch.setattr(routes, "lock_model", fake_lock)
    monkeypatch.setattr(routes, "save_model_update", fake_save)

    result = await routes.update_model(session, ctx, model.id, model_in)

    assert result is model
    assert events == ["unlocked_read", "probe", "lock_model", "save_model_update"]


@pytest.mark.asyncio
async def test_import_persist_deployments_probes_before_locking_models(monkeypatch):
    from gpustack.schemas.deployment_document import (
        DeploymentActionEnum,
        DeploymentPlanEntry,
    )
    from gpustack.schemas.models import PDPlanCommit
    from gpustack.server.pd_mode_resolver import PDModelProbe

    existing = _pd_model(replicas=0)
    entry = ModelCreate.model_validate(existing.model_dump())
    pd_draft = entry.model_copy(
        deep=True, update={"pd_plan_commit": PDPlanCommit(preview_token="tok")}
    )
    item = routes._ImportItem(
        plan=DeploymentPlanEntry(
            index=0, name=existing.name, action=DeploymentActionEnum.UPDATE
        ),
        entry=entry,
        existing=existing,
        pd_draft=pd_draft,
    )
    events = []
    pre_probe = PDModelProbe(
        image_input_checked=True,
        image_input_supported=True,
        layout_config_checked=True,
    )

    async def fake_probe(session, deployment, *, owner_principal_id, cluster_id):
        events.append("probe")
        return pre_probe

    async def fake_lock(session, ctx, model_id):
        events.append("lock_model")
        return existing

    async def fake_confirm(session, deployment, context, **kwargs):
        events.append("confirm_pd_plan")
        assert kwargs["probe"] is pre_probe
        return SimpleNamespace(model_dump=lambda mode="json": PLAN)

    monkeypatch.setattr(routes, "prepare_pd_plan_probe", fake_probe)
    monkeypatch.setattr(routes, "lock_model", fake_lock)
    monkeypatch.setattr(routes, "pd_commit_context", AsyncMock(return_value=None))
    monkeypatch.setattr(routes, "confirm_pd_plan", fake_confirm)
    monkeypatch.setattr(routes, "_own_model_routes", AsyncMock(return_value=[]))
    monkeypatch.setattr(routes, "_overwrite_blockers", AsyncMock(return_value=[]))
    monkeypatch.setattr(
        routes, "_persist_model_update", AsyncMock(return_value=existing)
    )
    ctx = SimpleNamespace(user=SimpleNamespace(id=99, kind=PrincipalType.USER))

    models = await routes._persist_deployments(object(), [item], 5, ctx)

    assert models == [existing]
    assert events == ["probe", "lock_model", "confirm_pd_plan"]


@pytest.mark.asyncio
async def test_get_models_include_pd_status_uses_batch_catalog_updates_without_n_plus_1(
    monkeypatch,
):
    from datetime import datetime, timezone
    from gpustack.schemas.common import ListParams, Pagination

    now = datetime.now(timezone.utc)
    m1 = _pd_model(replicas=1)
    m1.id = 10
    m1.created_at = m1.updated_at = now
    m1.instances = []
    m2 = _pd_model(replicas=1)
    m2.id = 11
    m2.created_at = m2.updated_at = now
    m2.instances = []

    paginated = SimpleNamespace(
        items=[m1, m2],
        pagination=Pagination(page=1, perPage=20, total=2, totalPage=1),
    )
    heads = {10: SimpleNamespace(id=2), 11: SimpleNamespace(id=2)}
    monkeypatch.setattr(
        routes.Model, "paginated_by_query", AsyncMock(return_value=paginated)
    )
    monkeypatch.setattr(
        routes, "list_pd_revision_status", AsyncMock(return_value=(heads, {}))
    )
    per_model = AsyncMock(
        side_effect=AssertionError("get_models must not call per-model catalog update")
    )
    batch = AsyncMock(return_value={10: 3, 11: None})
    monkeypatch.setattr(routes, "pd_catalog_update_revision", per_model)
    monkeypatch.setattr(routes, "pd_catalog_update_revisions", batch)
    monkeypatch.setattr(routes, "tenant_list_conditions", lambda *_: [])

    class _SessionCtx:
        async def __aenter__(self):
            return object()

        async def __aexit__(self, *args):
            return False

    monkeypatch.setattr(routes, "async_session", lambda: _SessionCtx())
    ctx = SimpleNamespace(
        user=SimpleNamespace(id=1, kind=PrincipalType.USER),
        is_platform_admin=True,
        current_principal_id=None,
    )

    result = await routes.get_models(
        ctx=ctx,
        params=ListParams(page=1, perPage=20, watch=False),
        state=None,
        categories=None,
        backend=None,
        include_pd_status=True,
    )

    by_id = {item.id: item for item in result.items}
    assert by_id[10].pd_catalog_update_revision == 3
    assert by_id[11].pd_catalog_update_revision is None
    batch.assert_awaited_once()
    per_model.assert_not_awaited()
