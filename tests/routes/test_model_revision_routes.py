from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from gpustack.api.exceptions import (
    BadRequestException,
    ConflictException,
    ForbiddenException,
    InternalServerErrorException,
    NotFoundException,
    register_handlers,
)
from gpustack.routes import model_revisions as routes
from gpustack.routes import models as model_routes
from gpustack.schemas.model_revisions import ModelRevision, ModelRollbackRequest
from gpustack.schemas.models import (
    DisaggregationSpec,
    Model,
    ModelCreate,
    ModelUpdate,
    PDRevisionState,
    PDRevisionStatus,
)
from gpustack.schemas.principals import PrincipalType
from gpustack.server.model_revisions import deployment_spec
from gpustack.server.deps import get_session, get_tenant_context


@pytest.fixture
def setup(monkeypatch):
    model = Model(
        id=1,
        name="current-name",
        source="huggingface",
        huggingface_repo_id="org/current",
        owner_principal_id=5,
        cluster_id=7,
        revision_history_limit=2,
        description="current description",
        env={"EXAMPLE": "current"},
    )
    session = SimpleNamespace(
        commit=AsyncMock(),
        rollback=AsyncMock(),
        execute=AsyncMock(),
        exec=AsyncMock(return_value=SimpleNamespace(first=lambda: None)),
    )
    ctx = SimpleNamespace(user=SimpleNamespace(id=99, kind=PrincipalType.USER))
    latest = ModelRevision(id=3, model_id=1, revision=3, spec=deployment_spec(model))
    target = ModelRevision(
        id=1,
        model_id=1,
        revision=1,
        spec={**deployment_spec(model), "env": {"EXAMPLE": "historical"}},
    )
    monkeypatch.setattr(routes, "lock_model", AsyncMock(return_value=model))
    monkeypatch.setattr(routes, "prepare_history_read", AsyncMock())
    monkeypatch.setattr(routes, "ensure_baseline", AsyncMock(return_value=latest))
    monkeypatch.setattr(routes, "_find_revision", AsyncMock(return_value=target))
    return SimpleNamespace(
        model=model, session=session, ctx=ctx, latest=latest, target=target
    )


@pytest.mark.asyncio
async def test_preview_only_compares_configuration(setup, monkeypatch):
    validate = AsyncMock(
        side_effect=AssertionError("preview must not validate deployment")
    )
    monkeypatch.setattr(model_routes, "validate_model_in", validate)
    result = await routes.preview_model_rollback(
        setup.session, setup.ctx, 1, ModelRollbackRequest(target_revision=1)
    )
    assert result.changed
    assert [change.field for change in result.changes] == ["env"]
    assert result.current_revision == 3
    assert result.target_revision == 1
    validate.assert_not_awaited()
    assert "valid" not in result.model_dump()
    assert "errors" not in result.model_dump()


@pytest.mark.asyncio
async def test_rollback_compares_frozen_plans_without_exposing_them(setup):
    setup.target.spec = deepcopy(setup.latest.spec)
    setup.target.plan = {"schema_version": 1, "env": {"TOKEN": "fixture-secret"}}
    setup.latest.plan = {"schema_version": 1, "env": {"TOKEN": "replacement-secret"}}
    body = ModelRollbackRequest(target_revision=1)
    preview = await routes.preview_model_rollback(setup.session, setup.ctx, 1, body)
    detail = await routes.get_model_revision(setup.session, setup.ctx, 1, 1)

    assert preview.changed and preview.plan_changed
    assert not preview.changes
    assert "fixture-secret" not in preview.model_dump_json()
    assert "fixture-secret" not in detail.model_dump_json()


@pytest.mark.asyncio
async def test_rollback_rejects_changed_apply_state(setup, monkeypatch):
    setup.model.pd_revision_state = PDRevisionState()
    read_status = AsyncMock(
        side_effect=[
            PDRevisionStatus(saved_revision=3, running_revision=2),
            PDRevisionStatus(saved_revision=3, running_revision=2, target_revision=3),
        ]
    )
    monkeypatch.setattr(routes, "pd_revision_status", read_status)
    preview = await routes.preview_model_rollback(
        setup.session, setup.ctx, 1, ModelRollbackRequest(target_revision=1)
    )
    assert preview.running_revision == 2
    assert preview.apply_target_revision is None

    with pytest.raises(ConflictException) as changed:
        await routes.rollback_model(
            setup.session,
            setup.ctx,
            1,
            ModelRollbackRequest(
                target_revision=preview.target_revision,
                expected_saved_revision=preview.current_revision,
                expected_running_revision=preview.running_revision,
                expected_target_revision=preview.apply_target_revision,
            ),
        )
    assert "Refresh the rollback preview" in changed.value.message


@pytest.mark.asyncio
async def test_versioned_pd_rollback_requires_a_historical_plan(setup):
    setup.latest.plan = {}
    setup.target.spec["disaggregation"] = {"mode": "vllm-nixl"}
    with pytest.raises(ConflictException) as missing:
        await routes.rollback_model(
            setup.session, setup.ctx, 1, ModelRollbackRequest(target_revision=1)
        )
    assert "no recorded execution plan" in missing.value.message


@pytest.mark.asyncio
async def test_display_omits_nulls_but_rollback_clears_from_stored_snapshot(
    setup, monkeypatch
):
    setup.target.spec["env"] = None
    original = deepcopy(setup.target.spec)
    detail = await routes.get_model_revision(setup.session, setup.ctx, 1, 1)
    assert "env" not in detail.spec
    assert "image_name" not in detail.spec
    preview = await routes.preview_model_rollback(
        setup.session, setup.ctx, 1, ModelRollbackRequest(target_revision=1)
    )
    assert preview.current["env"] == {"EXAMPLE": "current"}
    assert "env" not in preview.desired
    assert [(change.field, change.desired) for change in preview.changes] == [
        ("env", None)
    ]
    assert preview.changed
    assert setup.target.spec == original

    save = AsyncMock(return_value=setup.model)
    monkeypatch.setattr(model_routes, "save_model_update", save)
    await routes.rollback_model(
        setup.session, setup.ctx, 1, ModelRollbackRequest(target_revision=1)
    )
    assert save.await_args.args[3].env is None
    assert setup.target.spec == original


@pytest.mark.asyncio
async def test_rollback_uses_stored_spec_preserving_live_identity(setup, monkeypatch):
    save = AsyncMock(return_value=setup.model)
    monkeypatch.setattr(model_routes, "save_model_update", save)
    await routes.rollback_model(
        setup.session, setup.ctx, 1, ModelRollbackRequest(target_revision=1)
    )
    update = save.await_args.args[3]
    assert update.env == {"EXAMPLE": "historical"}
    assert update.name == "current-name"
    assert update.owner_principal_id == 5
    assert update.cluster_id == 7
    assert update.description == "current description"
    assert update.revision_history_limit == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("missing", ["generic_proxy", "env", "replicas"])
async def test_missing_snapshot_field_preserves_live_value_in_preview_and_rollback(
    setup, monkeypatch, missing
):
    setup.model.generic_proxy = True
    setup.model.replicas = 3
    setup.target.spec = deployment_spec(setup.model)
    setup.target.spec.pop(missing)
    original = deepcopy(setup.target.spec)
    preview = await routes.preview_model_rollback(
        setup.session, setup.ctx, 1, ModelRollbackRequest(target_revision=1)
    )
    assert not preview.changed
    assert preview.current == preview.desired
    save = AsyncMock(return_value=setup.model)
    monkeypatch.setattr(model_routes, "save_model_update", save)
    await routes.rollback_model(
        setup.session, setup.ctx, 1, ModelRollbackRequest(target_revision=1)
    )
    assert getattr(save.await_args.args[3], missing) == getattr(setup.model, missing)
    assert setup.target.spec == original


@pytest.mark.asyncio
async def test_generic_proxy_is_previewed_and_restored(setup, monkeypatch):
    setup.target.spec["generic_proxy"] = True
    preview = await routes.preview_model_rollback(
        setup.session, setup.ctx, 1, ModelRollbackRequest(target_revision=1)
    )
    assert preview.desired["generic_proxy"] is True
    assert "generic_proxy" in {change.field for change in preview.changes}
    save = AsyncMock(return_value=setup.model)
    monkeypatch.setattr(model_routes, "save_model_update", save)
    await routes.rollback_model(
        setup.session, setup.ctx, 1, ModelRollbackRequest(target_revision=1)
    )
    assert save.await_args.args[3].generic_proxy is True


@pytest.mark.asyncio
async def test_direct_rollback_initializes_baseline_before_target_lookup(
    setup, monkeypatch
):
    setup.latest.revision = 1
    calls = []

    async def baseline(*args):
        calls.append("baseline")
        return setup.latest

    async def find(*args, **kwargs):
        assert calls == ["baseline"]
        assert kwargs == {"for_update": True}
        return setup.latest

    monkeypatch.setattr(routes, "ensure_baseline", baseline)
    monkeypatch.setattr(routes, "_find_revision", find)
    save = AsyncMock(return_value=setup.model)
    monkeypatch.setattr(model_routes, "save_model_update", save)
    await routes.rollback_model(
        setup.session, setup.ctx, 1, ModelRollbackRequest(target_revision=1)
    )
    save.assert_awaited_once()


@pytest.fixture
def history_app(setup):
    app = FastAPI()
    app.include_router(routes.router, prefix="/models")
    register_handlers(app)
    app.dependency_overrides[get_tenant_context] = lambda: setup.ctx
    app.dependency_overrides[get_session] = lambda: setup.session
    return app


@pytest.mark.asyncio
@pytest.mark.parametrize("scoped_cluster_id", [None, 7])
@pytest.mark.parametrize(
    "method,path",
    [
        ("GET", "/models/1/revisions"),
        ("GET", "/models/1/revisions/1"),
        ("POST", "/models/1/rollback-preview"),
        ("POST", "/models/1/rollback"),
        ("DELETE", "/models/1/revisions/1"),
    ],
)
async def test_system_principals_cannot_access_history(
    setup, history_app, method, path, scoped_cluster_id
):
    setup.ctx.user.kind = PrincipalType.SYSTEM
    setup.ctx.scoped_cluster_id = scoped_cluster_id
    async with AsyncClient(
        transport=ASGITransport(app=history_app), base_url="http://test"
    ) as client:
        response = await client.request(method, path, json={"target_revision": 1})
    assert response.status_code == 403
    routes.prepare_history_read.assert_not_awaited()
    routes.lock_model.assert_not_awaited()
    routes._find_revision.assert_not_awaited()
    setup.session.commit.assert_not_awaited()


@pytest.mark.asyncio
async def test_authorized_user_can_read_saved_configuration(setup, history_app):
    setup.target.created_by = 99
    setup.session.exec = AsyncMock()
    async with AsyncClient(
        transport=ASGITransport(app=history_app), base_url="http://test"
    ) as client:
        response = await client.get("/models/1/revisions/1")
    assert response.status_code == 200
    assert response.json()["spec"]["env"] == {"EXAMPLE": "historical"}
    assert response.json()["created_by"] == 99
    assert response.json()["plan"] is None
    assert set(response.json()) == {
        "id",
        "model_id",
        "revision",
        "created_at",
        "created_by",
        "spec",
        "plan",
    }
    setup.session.exec.assert_not_awaited()
    routes.prepare_history_read.assert_awaited_once_with(setup.session, setup.ctx, 1)
    routes.lock_model.assert_not_awaited()
    routes.ensure_baseline.assert_not_awaited()
    routes._find_revision.assert_awaited_once_with(setup.session, 1, 1)
    setup.session.commit.assert_not_awaited()


@pytest.mark.asyncio
async def test_reading_pruned_revision_returns_not_found(setup, monkeypatch):
    monkeypatch.setattr(
        routes, "_find_revision", AsyncMock(side_effect=NotFoundException())
    )
    with pytest.raises(NotFoundException):
        await routes.get_model_revision(setup.session, setup.ctx, 1, 1)
    routes.lock_model.assert_not_awaited()
    routes.ensure_baseline.assert_not_awaited()
    setup.session.commit.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("for_update", [False, True])
async def test_revision_lookup_locks_only_when_requested(for_update):
    from sqlalchemy.dialects import mysql, postgresql

    item = ModelRevision(model_id=1, revision=2, spec={})
    session = SimpleNamespace(
        exec=AsyncMock(return_value=SimpleNamespace(one_or_none=lambda: item))
    )
    assert await routes._find_revision(session, 1, 2, for_update=for_update) is item
    statement = session.exec.await_args.args[0]
    for dialect in (mysql.dialect(), postgresql.dialect()):
        assert ("FOR UPDATE" in str(statement.compile(dialect=dialect))) == for_update


def test_history_is_mounted_only_in_user_management_routes():
    from gpustack.routes.routes import model_routers, tenant_routers

    assert all(item["router"] is not routes.router for item in model_routers)
    assert any(item["router"] is routes.router for item in tenant_routers)
    assert all(
        getattr(route, "endpoint", None)
        not in {item.endpoint for item in routes.router.routes}
        for route in model_routes.router.routes
    )


@pytest.mark.asyncio
async def test_noop_rollback_still_uses_update_validation(setup, monkeypatch):
    setup.target.spec = deployment_spec(setup.model)
    save = AsyncMock(return_value=setup.model)
    monkeypatch.setattr(model_routes, "save_model_update", save)
    await routes.rollback_model(
        setup.session, setup.ctx, 1, ModelRollbackRequest(target_revision=1)
    )
    save.assert_awaited_once()


@pytest.mark.asyncio
async def test_missing_target_does_not_update(setup, monkeypatch):
    monkeypatch.setattr(
        routes, "_find_revision", AsyncMock(side_effect=NotFoundException())
    )
    save = AsyncMock()
    monkeypatch.setattr(model_routes, "save_model_update", save)
    with pytest.raises(NotFoundException):
        await routes.rollback_model(
            setup.session, setup.ctx, 1, ModelRollbackRequest(target_revision=1)
        )
    save.assert_not_awaited()
    setup.session.commit.assert_not_awaited()


@pytest.mark.asyncio
async def test_malformed_snapshot_error_does_not_include_input(setup, monkeypatch):
    setup.target.spec["env"] = ["fixture-sensitive-input"]
    with pytest.raises(BadRequestException) as error:
        await routes.rollback_model(
            setup.session, setup.ctx, 1, ModelRollbackRequest(target_revision=1)
        )
    assert "fixture-sensitive-input" not in error.value.message


@pytest.mark.asyncio
async def test_latest_cannot_be_deleted(setup, monkeypatch):
    monkeypatch.setattr(routes, "_find_revision", AsyncMock(return_value=setup.latest))
    with pytest.raises(ConflictException):
        await routes.delete_model_revision(setup.session, setup.ctx, 1, 3)
    setup.session.execute.assert_not_awaited()
    setup.session.commit.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "field",
    ["running_revision_id", "target_revision_id", "last_successful_revision_id"],
)
async def test_referenced_revision_cannot_be_deleted(setup, field):
    setup.model.pd_revision_state = PDRevisionState(**{field: setup.target.id})
    with pytest.raises(ConflictException):
        await routes.delete_model_revision(setup.session, setup.ctx, 1, 1)
    setup.session.execute.assert_not_awaited()
    setup.session.commit.assert_not_awaited()


@pytest.mark.asyncio
async def test_old_revision_is_deleted_and_committed(setup):
    result = await routes.delete_model_revision(setup.session, setup.ctx, 1, 1)
    assert result.status_code == 204
    assert setup.session.execute.await_args.args[0].compile().params == {"id_1": 1}
    setup.session.commit.assert_awaited_once()


@pytest.mark.asyncio
async def test_revision_bound_to_a_live_instance_cannot_be_deleted(setup):
    setup.session.exec.return_value = SimpleNamespace(first=lambda: setup.target.id)

    with pytest.raises(ConflictException) as conflict:
        await routes.delete_model_revision(setup.session, setup.ctx, 1, 1)

    assert "model instance" in conflict.value.message
    query = setup.session.exec.await_args.args[0]
    assert "model_instances.deleted_at IS NULL" in str(query)
    assert query.compile().params["model_id_1"] == setup.model.id
    assert query.compile().params["pd_revision_id_1"] == setup.target.id
    setup.session.execute.assert_not_awaited()
    setup.session.commit.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "handler,args",
    [
        (routes.list_model_revisions, {"page": 1, "perPage": 10}),
        (routes.get_model_revision, {"revision": 1}),
        (
            routes.preview_model_rollback,
            {"body": ModelRollbackRequest(target_revision=1)},
        ),
        (routes.rollback_model, {"body": ModelRollbackRequest(target_revision=1)}),
        (routes.delete_model_revision, {"revision": 1}),
    ],
)
async def test_every_history_endpoint_checks_parent_before_reading_history(
    setup, monkeypatch, handler, args
):
    monkeypatch.setattr(
        routes, "lock_model", AsyncMock(side_effect=NotFoundException())
    )
    monkeypatch.setattr(
        routes, "prepare_history_read", AsyncMock(side_effect=NotFoundException())
    )
    with pytest.raises(NotFoundException):
        await handler(setup.session, setup.ctx, 1, **args)
    routes.ensure_baseline.assert_not_awaited()
    routes._find_revision.assert_not_awaited()


@pytest.mark.asyncio
async def test_list_uses_standard_pagination_without_spec_or_extra_metadata(
    setup, monkeypatch
):
    record = setup.latest.model_dump(exclude={"spec"})
    record["created_by"] = 99
    results = [
        SimpleNamespace(one=lambda: 1),
        SimpleNamespace(all=lambda: [SimpleNamespace(_mapping=record)]),
    ]
    setup.session.exec = AsyncMock(side_effect=results)
    result = await routes.list_model_revisions(
        setup.session, setup.ctx, 1, page=1, perPage=10
    )
    assert set(result.model_dump()) == {"items", "pagination"}
    assert set(result.items[0].model_dump()) == {
        "id",
        "model_id",
        "revision",
        "created_at",
        "created_by",
    }
    assert result.pagination.total == 1
    assert result.items[0].created_by == 99
    assert "model_revisions.spec" not in str(setup.session.exec.await_args.args[0])
    assert "principals" not in str(setup.session.exec.await_args.args[0])
    routes.prepare_history_read.assert_awaited_once_with(setup.session, setup.ctx, 1)
    routes.lock_model.assert_not_awaited()
    routes.ensure_baseline.assert_not_awaited()
    setup.session.commit.assert_not_awaited()
    for call in setup.session.exec.await_args_list:
        assert "FOR UPDATE" not in str(call.args[0])


@pytest.fixture
def save_boundary(setup, monkeypatch):
    monkeypatch.setattr(
        model_routes, "ensure_baseline", AsyncMock(return_value=setup.latest)
    )
    monkeypatch.setattr(
        model_routes, "_apply_model_update", AsyncMock(return_value=setup.model)
    )
    monkeypatch.setattr(
        model_routes, "record_update", AsyncMock(return_value=setup.latest)
    )
    monkeypatch.setattr(model_routes, "revoke_model_access_cache", AsyncMock())
    return ModelUpdate.model_validate(setup.model.model_dump())


@pytest.mark.asyncio
async def test_save_records_history_before_commit(setup, save_boundary, monkeypatch):
    calls = []

    async def record(*args):
        calls.append("history")

    async def commit():
        calls.append("commit")

    monkeypatch.setattr(model_routes, "record_update", record)
    setup.session.commit.side_effect = commit
    await model_routes.save_model_update(
        setup.session, setup.ctx, setup.model, save_boundary
    )
    assert calls == ["history", "commit"]
    setup.session.rollback.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("replicas", [0, 1])
async def test_bound_pd_cannot_change_clusters_without_new_preview(
    setup,
    save_boundary,
    replicas,
):
    setup.model.replicas = replicas
    setup.model.disaggregation = DisaggregationSpec(mode="vllm-nixl")
    setup.model.pd_revision_state = PDRevisionState(last_successful_revision_id=2)
    save_boundary.disaggregation = setup.model.disaggregation
    save_boundary.cluster_id = setup.model.cluster_id + 1

    with pytest.raises(ConflictException) as conflict:
        await model_routes.save_model_update(
            setup.session, setup.ctx, setup.model, save_boundary
        )

    assert "before changing its cluster" in conflict.value.message
    model_routes._apply_model_update.assert_not_awaited()
    setup.session.rollback.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("failing_stage", ["validation", "history", "commit"])
async def test_failed_update_rolls_back_without_logging_payload(
    setup, save_boundary, monkeypatch, failing_stage, caplog
):
    failure = ValueError("fixture-sensitive-input")
    if failing_stage == "validation":
        model_routes._apply_model_update.side_effect = BadRequestException(
            message="Invalid configuration"
        )
        expected = BadRequestException
    elif failing_stage == "history":
        model_routes.record_update.side_effect = failure
        expected = InternalServerErrorException
    else:
        setup.session.commit.side_effect = failure
        expected = InternalServerErrorException
    with pytest.raises(expected) as error:
        await model_routes.save_model_update(
            setup.session, setup.ctx, setup.model, save_boundary
        )
    setup.session.rollback.assert_awaited_once()
    model_routes.revoke_model_access_cache.assert_not_awaited()
    assert "fixture-sensitive-input" not in error.value.message
    assert "fixture-sensitive-input" not in caplog.text
    if failing_stage == "validation":
        model_routes.record_update.assert_not_awaited()
    else:
        assert "in save_model_update" in caplog.text
        assert "ValueError" in caplog.text


@pytest.mark.asyncio
async def test_create_failure_logs_stack_without_payload(setup, monkeypatch, caplog):
    monkeypatch.setattr(
        model_routes, "_resolve_target_org", AsyncMock(return_value=(5, None))
    )
    monkeypatch.setattr(model_routes, "_check_model_create", AsyncMock())
    monkeypatch.setattr(
        model_routes,
        "_persist_model_create",
        AsyncMock(side_effect=ValueError("fixture-sensitive-input")),
    )
    with pytest.raises(InternalServerErrorException) as error:
        await model_routes.create_model(
            setup.session,
            setup.ctx,
            ModelCreate.model_validate(setup.model.model_dump()),
        )
    setup.session.rollback.assert_awaited_once()
    assert "fixture-sensitive-input" not in caplog.text
    assert "fixture-sensitive-input" not in error.value.message
    assert "in create_model" in caplog.text
    assert "ValueError" in caplog.text


@pytest.mark.asyncio
async def test_rollback_passes_the_stored_plan_to_transactional_write(
    setup, save_boundary, monkeypatch
):
    setup.target.spec = deepcopy(setup.latest.spec)
    setup.target.spec["disaggregation"] = {"mode": "vllm-nixl"}
    setup.target.plan = {"schema_version": 1, "recipe_revision": 1}
    from gpustack.schemas.models import PDRevisionState

    setup.latest.plan = {"schema_version": 1, "recipe_revision": 2}
    setup.model.disaggregation = DisaggregationSpec(mode="vllm-nixl")
    setup.model.pd_revision_state = PDRevisionState()
    monkeypatch.setattr(routes, "_assert_rollback_plan_executable", lambda *_: None)
    await routes.rollback_model(
        setup.session, setup.ctx, 1, ModelRollbackRequest(target_revision=1)
    )
    commit_plan = model_routes.record_update.await_args.kwargs
    assert commit_plan["plan"] == setup.target.plan
    setup.session.commit.assert_awaited_once()


@pytest.mark.asyncio
async def test_worker_runtime_write_does_not_create_history(
    setup, save_boundary, monkeypatch
):
    setup.ctx.user.kind = PrincipalType.SYSTEM
    projection = AsyncMock(
        side_effect=AssertionError("runtime writes need no snapshot")
    )
    monkeypatch.setattr(model_routes, "deployment_spec", projection)
    await model_routes.save_model_update(
        setup.session, setup.ctx, setup.model, save_boundary
    )
    model_routes.ensure_baseline.assert_not_awaited()
    model_routes.record_update.assert_not_awaited()
    projection.assert_not_called()
    setup.session.commit.assert_awaited_once()


@pytest.mark.asyncio
async def test_import_update_records_before_route_side_effects(setup, monkeypatch):
    monkeypatch.setattr(
        model_routes, "ensure_baseline", AsyncMock(return_value=setup.latest)
    )
    record = AsyncMock()
    monkeypatch.setattr(model_routes, "record_update", record)

    async def update(model, source, **kwargs):
        for key, value in source.items():
            setattr(model, key, value)

    service = SimpleNamespace(update=AsyncMock(side_effect=update))
    monkeypatch.setattr(model_routes, "ModelService", lambda _: service)
    monkeypatch.setattr(model_routes, "_own_model_routes", AsyncMock(return_value=[]))
    from gpustack.schemas.models import ModelCreate

    request = ModelCreate.model_validate(
        {**setup.model.model_dump(), "env": {"EXAMPLE": "new"}}
    )
    before = deepcopy(deployment_spec(setup.model))
    await model_routes._persist_model_update(setup.session, setup.model, request, 99)
    assert record.await_args.args[2] == before
    assert record.await_args.args[4] == 99
    assert setup.model.env == {"EXAMPLE": "new"}
    setup.session.commit.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("member_revision", [2, 3, 1, None])
async def test_worker_report_on_bound_plan_only_updates_metadata(
    setup, monkeypatch, member_revision
):
    from gpustack.schemas.models import (
        DECISION_IMAGE_INPUT_META_KEY,
        ModelInstance,
        PDRevisionState,
    )

    setup.model.pd_revision_state = PDRevisionState(
        running_revision_id=2, target_revision_id=3, execution_id="qa"
    )
    setup.model.meta = {
        'user_note': 'saved after the worker read the model',
        DECISION_IMAGE_INPUT_META_KEY: 'images',
        'max_model_len': 1024,
    }
    setup.ctx.user.kind = PrincipalType.SYSTEM
    setup.ctx.user.worker = SimpleNamespace(id=5, cluster_id=setup.model.cluster_id)
    member = SimpleNamespace(pd_revision_id=member_revision)
    members = AsyncMock(return_value=[member])
    monkeypatch.setattr(ModelInstance, "all_by_fields", members)
    service = SimpleNamespace(update=AsyncMock())
    monkeypatch.setattr(model_routes, "ModelService", lambda session: service)
    payload = ModelUpdate.model_validate(
        {
            **setup.model.model_dump(),
            "backend_version": "reported",
            "meta": {"max_model_len": 2048, DECISION_IMAGE_INPUT_META_KEY: "assets"},
        }
    )

    if member_revision in (2, 3):
        await model_routes.save_model_update(
            setup.session, setup.ctx, setup.model, payload
        )
        service.update.assert_awaited_once_with(
            setup.model,
            {"meta": {**setup.model.meta, "max_model_len": 2048}},
            auto_commit=False,
        )
        setup.session.commit.assert_awaited_once()
    else:
        with pytest.raises(ForbiddenException) as forbidden:
            await model_routes.save_model_update(
                setup.session, setup.ctx, setup.model, payload
            )
        assert "no member" in forbidden.value.message
        service.update.assert_not_awaited()
        setup.session.commit.assert_not_awaited()
        setup.session.rollback.assert_awaited_once()
    members.assert_awaited_once_with(
        setup.session,
        fields={"model_id": setup.model.id, "worker_id": 5, "deleted_at": None},
    )


@pytest.mark.asyncio
async def test_preview_catalog_update_reads_model_without_for_update_lock(
    setup, monkeypatch
):
    from gpustack.schemas.pd_mode_resolution import (
        PDDeploymentPlan,
        PDDeploymentResolution,
    )

    plan = PDDeploymentPlan.model_validate(
        {
            "mode": "vllm-nixl",
            "topology": "pd",
            "recipe_revision": 2,
            "router": "vLLM Router",
            "catalog_digest": "fixture",
            "mode_spec": {"name": "vllm-nixl"},
            "roles": {},
        }
    )
    resolution = PDDeploymentResolution(status="satisfied", plan=plan)
    draft = ModelUpdate.model_validate(setup.model.model_dump())
    resolve_draft = draft.model_copy(deep=True)
    resolve = AsyncMock(return_value=(setup.latest, draft, resolve_draft, resolution))
    monkeypatch.setattr(routes, "resolve_catalog_update", resolve)
    monkeypatch.setattr(routes, "assert_resource_visible", lambda *_a, **_kw: None)
    monkeypatch.setattr(
        routes, "pd_commit_context", AsyncMock(return_value=None)
    )
    token_calls = []

    def fake_prepare_token(*args, **kwargs):
        token_calls.append((args, kwargs))
        return "preview-token"

    monkeypatch.setattr(routes, "prepare_pd_preview_token", fake_prepare_token)
    setup.session.exec = AsyncMock(
        return_value=SimpleNamespace(one_or_none=lambda: setup.model)
    )

    preview = await routes.preview_catalog_update(setup.session, setup.ctx, 1)

    assert preview.current_revision == setup.latest.revision
    assert preview.target_recipe_revision == 2
    assert preview.resolution.preview_token == "preview-token"
    assert len(token_calls) == 1
    assert token_calls[0][0][0] is draft
    assert token_calls[0][1]["resolution"] is resolution
    routes.lock_model.assert_not_awaited()
    resolve.assert_awaited_once_with(setup.session, setup.model)
    query = setup.session.exec.await_args.args[0]
    assert "FOR UPDATE" not in str(query)
    setup.session.commit.assert_not_awaited()


@pytest.mark.asyncio
async def test_apply_catalog_update_probes_before_acquiring_for_update_lock(
    setup, monkeypatch
):
    from gpustack.schemas.model_revisions import PDCatalogUpdateRequest
    from gpustack.schemas.models import PDPlanCommit
    from gpustack.server.pd_mode_resolver import PDModelProbe

    events = []
    pre_probe = PDModelProbe(
        image_input_checked=True,
        image_input_supported=True,
        layout_config_checked=True,
    )
    draft = ModelUpdate.model_validate(setup.model.model_dump())
    resolve_draft = draft.model_copy(deep=True)

    async def fake_read(session, ctx, model_id):
        events.append("read_unlocked")
        return setup.model

    async def fake_probe(session, model):
        events.append("probe")
        return pre_probe

    async def fake_rollback():
        events.append("rollback")

    async def fake_lock(session, ctx, model_id):
        events.append("lock_model")
        return setup.model

    async def fake_resolve(session, model, *, for_update=False, probe=None):
        events.append("resolve_catalog_update")
        assert for_update is True
        assert probe is pre_probe
        return setup.latest, draft, resolve_draft, None

    async def fake_save(
        session,
        ctx,
        model,
        incoming,
        *,
        restart=False,
        pd_probe=None,
        preserve_baseline_recipe_revision=True,
        pd_resolve_deployment=None,
    ):
        events.append("save_model_update")
        assert incoming is draft
        assert pd_resolve_deployment is resolve_draft
        assert pd_probe is pre_probe
        assert restart is True
        assert preserve_baseline_recipe_revision is False
        return model

    setup.session.rollback = AsyncMock(side_effect=fake_rollback)
    monkeypatch.setattr(routes, "_read_model", fake_read)
    monkeypatch.setattr(routes, "prepare_catalog_update_probe", fake_probe)
    monkeypatch.setattr(routes, "lock_model", fake_lock)
    monkeypatch.setattr(routes, "resolve_catalog_update", fake_resolve)
    monkeypatch.setattr(model_routes, "save_model_update", fake_save)

    body = PDCatalogUpdateRequest(
        pd_plan_commit=PDPlanCommit(preview_token="tok"), restart=True
    )
    result = await routes.apply_catalog_update(setup.session, setup.ctx, 1, body)

    assert result is setup.model
    assert events == [
        "read_unlocked",
        "probe",
        "rollback",
        "lock_model",
        "resolve_catalog_update",
        "save_model_update",
    ]


@pytest.mark.asyncio
async def test_update_model_rolls_back_pre_lock_probe_snapshot_before_locking(
    setup, monkeypatch
):
    from gpustack.schemas.models import PDPlanCommit
    from gpustack.server.pd_mode_resolver import PDModelProbe

    events = []
    pre_probe = PDModelProbe(
        image_input_checked=True,
        image_input_supported=True,
        layout_config_checked=True,
    )

    async def fake_probe(session, ctx, model_id, incoming):
        events.append("probe")
        return pre_probe if incoming.pd_plan_commit is not None else None

    async def fake_rollback():
        events.append("rollback")

    async def fake_lock(session, ctx, model_id):
        events.append("lock_model")
        return setup.model

    async def fake_save(session, ctx, model, incoming, **kwargs):
        events.append("save_model_update")
        return model

    setup.session.rollback = AsyncMock(side_effect=fake_rollback)
    monkeypatch.setattr(model_routes, "_prepare_model_update_pd_probe", fake_probe)
    monkeypatch.setattr(model_routes, "lock_model", fake_lock)
    monkeypatch.setattr(model_routes, "save_model_update", fake_save)

    # With pd_plan_commit: rolls back pre-lock read transaction before lock_model.
    with_commit = ModelUpdate.model_validate(
        {
            **setup.model.model_dump(),
            "pd_plan_commit": PDPlanCommit(preview_token="tok"),
        }
    )
    await model_routes.update_model(setup.session, setup.ctx, 1, with_commit)
    assert events == ["probe", "rollback", "lock_model", "save_model_update"]

    # Without pd_plan_commit: no pre-lock read ran, so rollback is not called.
    events.clear()
    without_commit = ModelUpdate.model_validate(setup.model.model_dump())
    await model_routes.update_model(setup.session, setup.ctx, 1, without_commit)
    assert events == ["probe", "lock_model", "save_model_update"]


@pytest.mark.asyncio
async def test_catalog_update_preview_and_apply_preserves_unpinned_auto_roles(
    setup, monkeypatch
):
    from gpustack.schemas.model_revisions import PDCatalogUpdateRequest
    from gpustack.schemas.models import PDCommitContext, PDPlanCommit, RoleSpec
    from gpustack.schemas.pd_mode_resolution import (
        PDDeploymentPlan,
        PDDeploymentResolution,
    )
    from gpustack.server import pd_catalog_updates, pd_mode_resolver, pd_plan_commit

    monkeypatch.setattr(
        pd_mode_resolver,
        "get_global_config",
        lambda: SimpleNamespace(jwt_secret_key="fixture"),
    )

    # User deployed with Auto roles (unpinned backend_version and omitted router).
    pd_model = Model(
        id=1,
        name="auto-pd",
        source="local_path",
        local_path="/model",
        owner_principal_id=5,
        cluster_id=7,
        backend="vLLM",
        distributed_inference_across_workers=True,
        disaggregation=DisaggregationSpec(mode="vllm-nixl", topology="pd"),
        roles=[
            RoleSpec(name="prefill", replicas=1),
            RoleSpec(name="decode", replicas=1),
        ],
        pd_revision_state=PDRevisionState(running_revision_id=10),
    )
    plan_v1 = PDDeploymentPlan.model_validate(
        {
            "mode": "vllm-nixl",
            "topology": "pd",
            "recipe_revision": 1,
            "router": "vLLM Router",
            "catalog_digest": "fixture",
            "mode_spec": {"name": "vllm-nixl"},
            "roles": {
                "prefill": {
                    "backend": "vLLM",
                    "backend_version": "0.17.0",
                    "command_source": "recipe",
                },
                "decode": {
                    "backend": "vLLM",
                    "backend_version": "0.17.0",
                    "command_source": "recipe",
                },
                "router": {
                    "backend": "vLLM Router",
                    "backend_version": "0.1.17",
                    "command_source": "recipe",
                },
            },
        }
    )
    plan_v2_pinned = plan_v1.model_copy(update={"recipe_revision": 2})
    plan_v2_unpinned = plan_v2_pinned.model_copy(
        deep=True,
        update={
            "roles": {
                **plan_v2_pinned.roles,
                "decode": plan_v2_pinned.roles["decode"].model_copy(
                    update={"backend_version": "0.18.0"}
                ),
            }
        },
    )
    latest = ModelRevision(
        id=10,
        model_id=1,
        revision=1,
        spec=deployment_spec(pd_model),
        plan=plan_v1.model_dump(mode="json"),
    )
    target_rev = SimpleNamespace(
        revision=2,
        status="active",
        auto_select=True,
        requires={"prefill": ">=0.16.0", "decode": ">=0.16.0", "router": ">=0.1.17"},
        mode_spec=SimpleNamespace(backend_versions=">=0.16.0"),
    )
    monkeypatch.setattr(
        pd_catalog_updates,
        "load_pd_mode_catalog",
        lambda: SimpleNamespace(
            recipes={
                "vllm-nixl": [
                    SimpleNamespace(
                        topology="pd",
                        router="vLLM Router",
                        revisions=[target_rev],
                    )
                ]
            }
        ),
    )
    monkeypatch.setattr(
        pd_catalog_updates, "latest_revision", AsyncMock(return_value=latest)
    )

    # Resolver returns pinned 0.17.0 plan ONLY when the resolution input pins decode=0.17.0
    # and router=0.1.17; if an unpinned draft were passed, it would jump to 0.18.0.
    async def fake_load_resolution(_session, spec, **_kwargs):
        by_name = {role.name: role for role in (spec.roles or [])}
        if (
            by_name.get("decode")
            and by_name["decode"].backend_version == "0.17.0"
            and by_name.get("router")
            and by_name["router"].backend_version == "0.1.17"
        ):
            return PDDeploymentResolution(status="satisfied", plan=plan_v2_pinned)
        return PDDeploymentResolution(status="satisfied", plan=plan_v2_unpinned)

    monkeypatch.setattr(
        pd_catalog_updates, "load_pd_deployment_resolution", fake_load_resolution
    )
    monkeypatch.setattr(
        pd_plan_commit, "load_pd_deployment_resolution", fake_load_resolution
    )

    context = PDCommitContext(expected_saved_revision=1, expected_running_revision=1)
    monkeypatch.setattr(routes, "_read_model", AsyncMock(return_value=pd_model))
    monkeypatch.setattr(routes, "lock_model", AsyncMock(return_value=pd_model))
    monkeypatch.setattr(routes, "pd_commit_context", AsyncMock(return_value=context))
    monkeypatch.setattr(
        routes, "prepare_catalog_update_probe", AsyncMock(return_value=None)
    )
    monkeypatch.setattr(
        model_routes, "pd_commit_context", AsyncMock(return_value=context)
    )
    monkeypatch.setattr(model_routes, "assert_cluster_belongs_to_org", AsyncMock())
    monkeypatch.setattr(
        model_routes, "ensure_baseline", AsyncMock(return_value=latest)
    )
    monkeypatch.setattr(model_routes, "revoke_model_access_cache", AsyncMock())

    # 1. Preview signs against unpinned draft while resolving with pinned constraints.
    preview = await routes.preview_catalog_update(setup.session, setup.ctx, 1)
    assert preview.target_recipe_revision == 2
    assert preview.resolution.plan.roles["decode"].backend_version == "0.17.0"
    assert preview.resolution.preview_token

    # 2. Apply confirms the token + pinned plan and saves unpinned Auto roles!
    saved_updates = []

    async def fake_apply_update(session, ctx, model, incoming, **_kwargs):
        saved_updates.append(incoming)
        model.roles = incoming.roles
        return model

    recorded = {}

    async def fake_record_update(session, model, before, prev, created_by, **kwargs):
        recorded["spec"] = deployment_spec(model)
        recorded["plan"] = kwargs.get("plan")
        return ModelRevision(
            id=11,
            model_id=model.id,
            revision=2,
            spec=recorded["spec"],
            plan=recorded["plan"],
        )

    monkeypatch.setattr(model_routes, "_apply_model_update", fake_apply_update)
    monkeypatch.setattr(model_routes, "record_update", fake_record_update)
    monkeypatch.setattr(model_routes, "_settle_pd_revision_state", AsyncMock())

    body = PDCatalogUpdateRequest(
        pd_plan_commit=PDPlanCommit(
            preview_token=preview.resolution.preview_token, **context.model_dump()
        ),
        restart=False,
    )
    await routes.apply_catalog_update(setup.session, setup.ctx, 1, body)

    assert len(saved_updates) == 1
    # Saved Model.roles and ModelRevision.spec keep user's original unpinned Auto roles!
    assert [role.name for role in pd_model.roles] == ["prefill", "decode"]
    assert all(role.backend_version is None for role in pd_model.roles)
    assert [role["name"] for role in recorded["spec"]["roles"]] == [
        "prefill",
        "decode",
    ]
    assert all(role["backend_version"] is None for role in recorded["spec"]["roles"])
    # Recorded plan is the upgraded recipe revision 2 with pinned compatible versions!
    assert recorded["plan"]["recipe_revision"] == 2
    assert recorded["plan"]["roles"]["decode"]["backend_version"] == "0.17.0"
    assert recorded["plan"]["roles"]["router"]["backend_version"] == "0.1.17"
