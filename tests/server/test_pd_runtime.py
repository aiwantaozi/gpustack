from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from gpustack.api.exceptions import ConflictException
from gpustack.schemas.model_revisions import ModelRevision
from gpustack.schemas.models import (
    Model,
    ModelInstanceStateEnum,
    ModelStateEnum,
    PDLegacyStatus,
    PDRevisionState,
    RoleSpec,
)
from gpustack.server import pd_runtime


def test_execution_revision_uses_current_generation_before_new_target():
    model = SimpleNamespace(
        pd_revision_state=PDRevisionState(running_revision_id=10, target_revision_id=11)
    )
    assert pd_runtime.execution_revision_id(model, []) == 11
    assert (
        pd_runtime.execution_revision_id(
            model, [SimpleNamespace(pd_revision_id=10)] * 2
        )
        == 10
    )
    assert (
        pd_runtime.execution_revision_id(model, [SimpleNamespace(pd_revision_id=None)])
        is None
    )
    with pytest.raises(ConflictException):
        pd_runtime.execution_revision_id(
            model,
            [SimpleNamespace(pd_revision_id=10), SimpleNamespace(pd_revision_id=11)],
        )


@pytest.mark.asyncio
async def test_runtime_projects_saved_role_and_source(monkeypatch):
    model = Model(
        id=1,
        name="qa",
        source="local_path",
        local_path="/new",
        cluster_id=2,
        owner_principal_id=5,
        created_at=datetime.now(timezone.utc),
        updated_at=datetime.now(timezone.utc),
    )
    revision = ModelRevision(
        id=10,
        revision=3,
        model_id=1,
        spec={
            "source": "local_path",
            "local_path": "/old",
            "disaggregation": {"mode": "vllm-nixl"},
            "roles": [{"name": "prefill", "replicas": 1}],
        },
        plan={
            "mode": "vllm-nixl",
            "topology": "pd",
            "recipe_revision": 1,
            "router": "vLLM Router",
            "catalog_digest": "fixture",
            "mode_spec": {"name": "vllm-nixl", "roles": {"prefill": {}}},
            "roles": {
                "prefill": {
                    "backend": "vLLM",
                    "backend_version": "0.33.0",
                    "command_source": "image_entrypoint",
                    "image_name": "example/engine:v1",
                }
            },
        },
    )
    reader = AsyncMock(return_value=revision)
    monkeypatch.setattr(pd_runtime, "model_revision_by_id", reader)
    runtime = await pd_runtime.load_pd_execution_model(None, model, 10)
    reader.assert_awaited_once_with(None, 1, 10)
    assert runtime.id == 1
    assert runtime.cluster_id == 2
    assert runtime.local_path == "/old"
    assert runtime.roles[0].image_name == "example/engine:v1"
    assert model.local_path == "/new"


def test_old_execution_cannot_launch_after_explicit_restart():
    model = SimpleNamespace(
        id=1,
        replicas=1,
        pd_revision_state=PDRevisionState(
            running_revision_id=10,
            target_revision_id=10,
            execution_id="retry",
            legacy_review_required=True,
        ),
    )
    old = SimpleNamespace(pd_revision_id=10, group_id="1-old", draining_since=None)
    candidate = SimpleNamespace(
        pd_revision_id=10, group_id="1-retry", draining_since=None
    )
    assert not pd_runtime.bound_member_may_launch(model, old)
    assert pd_runtime.bound_member_may_launch(model, candidate)
    old_in_flight = pd_runtime.pd_state_after_reconcile(
        model, [old], ModelStateEnum.RUNNING
    )
    assert old_in_flight == model.pd_revision_state
    restarting = pd_runtime.pd_state_after_reconcile(
        model, [candidate], ModelStateEnum.ERROR
    )
    assert restarting.running_revision_id is None
    assert restarting.target_revision_id == 10
    assert restarting.legacy_review_required
    current = pd_runtime.pd_state_after_reconcile(
        model, [candidate], ModelStateEnum.RUNNING
    )
    assert current.running_revision_id == 10
    assert current.target_revision_id is None
    assert current.last_successful_revision_id == 10
    assert current.execution_id == "retry"
    assert not current.legacy_review_required


def _legacy_model(*, replicas=1, registration=None):
    return SimpleNamespace(
        id=1,
        replicas=replicas,
        disaggregation=SimpleNamespace(),
        roles=[
            RoleSpec(name="prefill", replicas=2),
            RoleSpec(name="decode"),
            RoleSpec(name="router", backend_version="0.1.17"),
        ],
        pd_revision_state=PDRevisionState(
            legacy_review_required=True, legacy_registration=registration
        ),
    )


def _legacy_members():
    return [
        SimpleNamespace(
            name=f"old-{role}-{index}",
            role=role,
            group_id="1-legacy",
            state=ModelInstanceStateEnum.RUNNING,
            draining_since=None,
            image_name="example/engine@sha256:" + "a" * 64,
            backend_version=version,
        )
        for index, (role, version) in enumerate(
            [
                ("prefill", "0.33.0"),
                ("prefill", "0.33.0"),
                ("decode", "0.33.0"),
                ("router", "0.1.17"),
            ]
        )
    ]


@pytest.mark.parametrize(
    "member_fields",
    [
        {"state": ModelInstanceStateEnum.ERROR},
        {"draining_since": datetime(2026, 11, 30, tzinfo=timezone.utc)},
        {"group_id": None},
    ],
)
def test_legacy_status_counts_only_live_pd_members(member_fields):
    model = _legacy_model()
    members = _legacy_members()
    member = members[0]
    vars(member).update(member_fields)

    status = pd_runtime.observe_legacy_pd_status(model, members)

    assert status.status == "incomplete"
    assert "prefill: running instance" in status.missing
    assert all(member.name not in fact for fact in status.known)
    assert pd_runtime.legacy_pd_recovery_requires_preview(model)


def test_legacy_status_requires_a_single_consistent_running_group():
    model = _legacy_model()
    members = _legacy_members()
    members[0].group_id = "1-replacement"

    observed = pd_runtime.observe_legacy_pd_status(model, members)
    assert observed.status == "incomplete"
    assert "A consistent running PD group" in observed.missing


def test_healthy_legacy_members_with_pinned_images_do_not_prove_an_execution_plan():
    model = _legacy_model()
    members = _legacy_members()

    ready = pd_runtime.pd_state_after_reconcile(model, members, ModelStateEnum.RUNNING)
    observed = pd_runtime.observe_legacy_pd_status(model, members)

    assert ready.legacy_registration is None
    assert observed.status == "incomplete"
    assert len(observed.known) == 2 * len(members)
    assert observed.missing == ["Original frozen execution plan"]
    assert pd_runtime.legacy_pd_recovery_requires_preview(model)


def test_old_registration_stays_acknowledged_and_cannot_authorize_recovery():
    registration = PDLegacyStatus(status="registered", known=["Running image"])
    model = _legacy_model(registration=registration)

    observed = pd_runtime.observe_legacy_pd_status(model, _legacy_members())

    assert observed.status == "registered"
    assert observed.known == registration.known
    assert observed.missing == ["Original frozen execution plan"]
    assert model.pd_revision_state.legacy_registration == registration
    assert pd_runtime.legacy_pd_recovery_requires_preview(model)


@pytest.mark.parametrize("prior_missing", [[], ["old-P: immutable image identity"]])
def test_stopped_legacy_group_preserves_registration_and_requires_preview(
    prior_missing,
):
    registration = PDLegacyStatus(
        status="registered",
        known=["old-P: example/engine:mutable"],
        missing=prior_missing,
    )
    model = _legacy_model(replicas=0, registration=registration)

    stopped = pd_runtime.observe_legacy_pd_status(model, [])

    assert stopped.status == "stopped"
    assert stopped.known == registration.known
    assert stopped.missing == [
        "Running launch record",
        "Original frozen execution plan",
        *prior_missing,
    ]
    assert model.pd_revision_state.legacy_registration == registration
    assert pd_runtime.legacy_pd_recovery_requires_preview(model)

    model.pd_revision_state.legacy_review_required = False
    assert not pd_runtime.legacy_pd_recovery_requires_preview(model)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'condition',
    [
        'active',
        'wrong_worker',
        'old_round',
        'old_revision',
        'draining',
        'stopping',
        'running',
        'extra_fields',
    ],
)
async def test_conductor_startup_failure_is_bound_to_active_worker_and_revision(
    monkeypatch, condition
):
    from gpustack.api.exceptions import BadRequestException, ForbiddenException
    from gpustack.routes.model_instances import report_model_instance_workloads
    from gpustack.schemas.models import (
        DistributedServers,
        ModelInstance,
        ModelInstanceMemberReport,
    )
    from gpustack.schemas.principals import PrincipalType
    from gpustack.schemas.workers import Worker

    instance = ModelInstance(
        id=9,
        name='router-conductor',
        model_id=1,
        model_name='model',
        cluster_id=2,
        worker_id=3,
        group_id='1-current',
        role='kv-conductor',
        pd_revision_id=12,
        restart_count=4,
        state=ModelInstanceStateEnum.STARTING,
    )
    model = Model(
        id=instance.model_id,
        name='model',
        replicas=1,
        pd_revision_state=PDRevisionState(
            target_revision_id=13 if condition == 'old_revision' else 12,
            execution_id='current',
        ),
    )
    worker = SimpleNamespace(
        id=6 if condition == 'wrong_worker' else 3,
        system_principal_id=15,
        cluster_id=2,
        deleted_at=None,
    )
    principal = SimpleNamespace(kind=PrincipalType.SYSTEM, id=15, worker=worker)
    ctx = SimpleNamespace(user=principal)
    session = AsyncMock()
    monkeypatch.setattr(Worker, 'one_by_id', AsyncMock(return_value=worker))
    monkeypatch.setattr(Model, 'one_by_id', AsyncMock(return_value=model))
    lookup = AsyncMock(return_value=instance)
    monkeypatch.setattr(ModelInstance, 'one_by_id', lookup)
    monkeypatch.setattr(
        'gpustack.routes.model_instances.assert_resource_visible', lambda *a, **kw: None
    )
    persist = AsyncMock()
    monkeypatch.setattr(
        'gpustack.routes.model_instances._persist_instance_update', persist
    )

    if condition == 'draining':
        instance.draining_since = datetime.now(timezone.utc)
    if condition == 'stopping':
        instance.distributed_servers = DistributedServers(stop_requested=True)
    if condition == 'running':
        instance.state = ModelInstanceStateEnum.RUNNING
    report = ModelInstanceMemberReport(
        restart_count=3 if condition == 'old_round' else 4,
        state=ModelInstanceStateEnum.ERROR,
        state_message='CPU runtime failed',
        **({'backend_version': '1.0'} if condition == 'extra_fields' else {}),
    )
    if condition == 'active':
        assert (
            await report_model_instance_workloads(session, ctx, instance.id, report)
            is instance
        )
        persist.assert_awaited_once()
        service_arg, instance_arg, fields_arg = persist.await_args.args
        assert service_arg.session is session
        assert instance_arg is instance
        assert fields_arg == {
            'state': ModelInstanceStateEnum.ERROR,
            'state_message': 'CPU runtime failed',
        }
    else:
        exception = {
            'wrong_worker': ForbiddenException,
            'extra_fields': BadRequestException,
        }.get(condition, ConflictException)
        with pytest.raises(exception):
            await report_model_instance_workloads(session, ctx, instance.id, report)
        persist.assert_not_called()

    lookup.assert_awaited_once_with(session, instance.id, for_update=True, refresh=True)
