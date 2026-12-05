from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from gpustack.api.exceptions import ConflictException, NotFoundException
from gpustack.schemas.model_revisions import ModelRevision
from gpustack.schemas.models import (
    DisaggregationSpec,
    Model,
    PDLegacyStatus,
    PDRevisionState,
)
from gpustack.schemas.pd_mode_resolution import PDDeploymentPlan, PDDeploymentResolution
from gpustack.server import pd_catalog_updates
from gpustack.server.pd_catalog_updates import check_catalog_update_allowed


def test_catalog_update_waits_for_pending_saved_revision():
    model = SimpleNamespace(
        pd_revision_state=PDRevisionState(running_revision_id=12),
        disaggregation=DisaggregationSpec(mode="vllm-nixl"),
    )
    with pytest.raises(ConflictException) as err:
        check_catalog_update_allowed(
            model, SimpleNamespace(id=13, plan={"fixture": True})
        )
    assert "saved" in err.value.message


def test_catalog_update_keeps_pinned_recipes():
    model = SimpleNamespace(
        pd_revision_state=PDRevisionState(running_revision_id=12),
        disaggregation=DisaggregationSpec(mode="vllm-nixl", recipe_revision=1),
    )
    with pytest.raises(ConflictException) as err:
        check_catalog_update_allowed(
            model, SimpleNamespace(id=12, plan={"fixture": True})
        )
    assert "pinned" in err.value.message


def test_catalog_update_accepts_the_active_automatic_revision():
    model = SimpleNamespace(
        pd_revision_state=PDRevisionState(running_revision_id=12),
        disaggregation=DisaggregationSpec(mode="vllm-nixl"),
    )
    check_catalog_update_allowed(model, SimpleNamespace(id=12, plan={"fixture": True}))


def test_catalog_update_needs_a_frozen_plan_even_after_legacy_acknowledgment():
    model = SimpleNamespace(
        pd_revision_state=PDRevisionState(
            legacy_review_required=True,
            legacy_registration=PDLegacyStatus(
                status="registered", known=["Observed legacy metadata"]
            ),
        ),
        disaggregation=DisaggregationSpec(mode="vllm-nixl"),
    )

    with pytest.raises(NotFoundException) as absent:
        check_catalog_update_allowed(model, SimpleNamespace(id=12, plan=None))
    assert "no verified PD baseline" in absent.value.message
    with pytest.raises(ConflictException) as pending:
        check_catalog_update_allowed(
            model, SimpleNamespace(id=13, plan={"pending": True})
        )
    assert "Apply or discard" in pending.value.message


@pytest.mark.asyncio
async def test_catalog_suggestion_skips_an_invalid_saved_plan():
    model = SimpleNamespace(
        pd_revision_state=PDRevisionState(running_revision_id=12),
        disaggregation=DisaggregationSpec(mode="vllm-nixl"),
    )
    latest = SimpleNamespace(id=12, plan={"invalid": True})

    assert (
        await pd_catalog_updates.pd_catalog_update_revision(object(), model, latest)
        is None
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("selectable", [False, True])
async def test_catalog_suggestion_reuses_the_head_and_checks_only_selectable_recipes(
    monkeypatch, selectable
):
    model = Model(
        id=1,
        name="qwen",
        source="huggingface",
        huggingface_repo_id="org/qwen",
        owner_principal_id=5,
        cluster_id=7,
        disaggregation=DisaggregationSpec(mode="vllm-nixl"),
        pd_revision_state=PDRevisionState(running_revision_id=12),
    )
    plan = PDDeploymentPlan.model_validate(
        {
            "mode": "vllm-nixl",
            "topology": "pd",
            "recipe_revision": 1,
            "router": "vLLM Router",
            "catalog_digest": "fixture",
            "mode_spec": {"name": "vllm-nixl"},
            "roles": {},
        }
    )
    head = ModelRevision(id=12, model_id=1, revision=4, spec={}, plan=plan.model_dump())
    recipes = [
        SimpleNamespace(
            topology="pd",
            router="vLLM Router",
            revisions=[
                SimpleNamespace(revision=2, status="active", auto_select=selectable),
                SimpleNamespace(revision=3, status="deprecated", auto_select=True),
            ],
        ),
        SimpleNamespace(
            topology="pd",
            router="Other Router",
            revisions=[SimpleNamespace(revision=4, status="active", auto_select=True)],
        ),
    ]
    monkeypatch.setattr(
        pd_catalog_updates,
        "load_pd_mode_catalog",
        lambda: SimpleNamespace(recipes={plan.mode: recipes}),
    )
    latest = AsyncMock(side_effect=AssertionError("catalog list already has a head"))
    monkeypatch.setattr(pd_catalog_updates, "latest_revision", latest)
    resolve = AsyncMock(
        return_value=PDDeploymentResolution(
            status="satisfied", plan=plan.model_copy(update={"recipe_revision": 2})
        )
    )
    monkeypatch.setattr(pd_catalog_updates, "load_pd_deployment_resolution", resolve)
    session = object()

    assert await pd_catalog_updates.pd_catalog_update_revision(
        session, model, head
    ) == (2 if selectable else None)
    latest.assert_not_awaited()
    if selectable:
        resolve.assert_awaited_once()
        assert resolve.await_args.kwargs == {
            "owner_principal_id": 5,
            "cluster_id": 7,
            "skip_remote_probes": True,
        }
    else:
        resolve.assert_not_awaited()


@pytest.mark.asyncio
async def test_catalog_suggestion_skips_a_saved_deployment_that_no_longer_validates(
    monkeypatch,
):
    from pydantic import BaseModel, ValidationError

    model = SimpleNamespace(
        pd_revision_state=PDRevisionState(running_revision_id=12),
        disaggregation=DisaggregationSpec(mode="vllm-nixl"),
    )
    plan = PDDeploymentPlan.model_validate(
        {
            "mode": "vllm-nixl",
            "topology": "pd",
            "recipe_revision": 1,
            "router": "vLLM Router",
            "catalog_digest": "fixture",
            "mode_spec": {"name": "vllm-nixl"},
            "roles": {},
        }
    )
    latest = SimpleNamespace(id=12, plan=plan.model_dump())
    recipes = [
        SimpleNamespace(
            topology="pd",
            router="vLLM Router",
            revisions=[SimpleNamespace(revision=2, status="active", auto_select=True)],
        )
    ]
    monkeypatch.setattr(
        pd_catalog_updates,
        "load_pd_mode_catalog",
        lambda: SimpleNamespace(recipes={plan.mode: recipes}),
    )

    class Strict(BaseModel):
        value: int

    def reject(_model):
        Strict.model_validate({"value": "not a number"})

    monkeypatch.setattr(
        pd_catalog_updates.ModelUpdate, "model_validate", staticmethod(reject)
    )
    with pytest.raises(ValidationError):
        reject(model)
    assert (
        await pd_catalog_updates.pd_catalog_update_revision(object(), model, latest)
        is None
    )


def _resolved_role(backend: str, version: str):
    return {
        "backend": backend,
        "backend_version": version,
        "command_source": "recipe",
    }


@pytest.mark.asyncio
async def test_catalog_update_pins_unpinned_roles_unless_new_requires_rejects_them(
    monkeypatch,
):
    from gpustack.schemas.models import RoleSpec

    model = Model(
        id=1,
        name="qwen",
        source="huggingface",
        huggingface_repo_id="org/qwen",
        owner_principal_id=5,
        cluster_id=7,
        backend="vLLM",
        disaggregation=DisaggregationSpec(mode="vllm-nixl"),
        roles=[
            RoleSpec(name="prefill", replicas=1),
            RoleSpec(name="decode", replicas=1),
            RoleSpec(name="router", replicas=1),
        ],
        pd_revision_state=PDRevisionState(running_revision_id=12),
    )
    plan = PDDeploymentPlan.model_validate(
        {
            "mode": "vllm-nixl",
            "topology": "pd",
            "recipe_revision": 1,
            "router": "vLLM Router",
            "catalog_digest": "fixture",
            "mode_spec": {"name": "vllm-nixl"},
            "roles": {
                "prefill": _resolved_role("vLLM", "0.17.0"),
                "decode": _resolved_role("vLLM", "0.17.0"),
                "router": _resolved_role("vLLM Router", "0.1.17"),
            },
        }
    )
    head = ModelRevision(id=12, model_id=1, revision=4, spec={}, plan=plan.model_dump())
    target_rev = SimpleNamespace(
        revision=2,
        status="active",
        auto_select=True,
        requires={"prefill": ">=0.18.0", "decode": ">=0.16.0", "router": ">=0.1.17"},
        mode_spec=SimpleNamespace(backend_versions=">=0.16.0"),
    )
    monkeypatch.setattr(
        pd_catalog_updates,
        "load_pd_mode_catalog",
        lambda: SimpleNamespace(
            recipes={
                plan.mode: [
                    SimpleNamespace(
                        topology="pd",
                        router="vLLM Router",
                        revisions=[target_rev],
                    )
                ]
            }
        ),
    )
    seen_drafts = []

    async def fake_resolve(_session, draft, **_kwargs):
        seen_drafts.append(draft)
        return PDDeploymentResolution(
            status="satisfied", plan=plan.model_copy(update={"recipe_revision": 2})
        )

    monkeypatch.setattr(
        pd_catalog_updates, "load_pd_deployment_resolution", fake_resolve
    )

    save_draft, resolve_draft, _ = await pd_catalog_updates._resolve_catalog_update(
        object(), model, head
    )

    assert len(seen_drafts) == 1
    assert seen_drafts[0] == resolve_draft
    resolve_by_name = {role.name: role for role in resolve_draft.roles}
    # prefill 0.17.0 fails >=0.18.0 so it stays unpinned; decode and router stay pinned
    # in the resolution constraint draft.
    assert resolve_by_name["prefill"].backend_version is None
    assert resolve_by_name["decode"].backend_version == "0.17.0"
    assert resolve_by_name["router"].backend_version == "0.1.17"
    # The saved draft preserves the user's original unpinned Auto roles.
    assert all(role.backend_version is None for role in save_draft.roles)
    # The stored model was not mutated in place.
    assert all(role.backend_version is None for role in model.roles)


@pytest.mark.asyncio
async def test_catalog_update_pins_implicit_router_and_sglang_family_router(
    monkeypatch,
):
    from gpustack.schemas.models import RoleSpec

    model = Model(
        id=2,
        name="sglang-pd",
        source="huggingface",
        huggingface_repo_id="org/qwen",
        owner_principal_id=5,
        cluster_id=7,
        backend="SGLang",
        disaggregation=DisaggregationSpec(mode="sglang-mooncake"),
        roles=[
            RoleSpec(name="prefill", replicas=1, backend_version="0.5.8"),
            RoleSpec(name="decode", replicas=1),
            RoleSpec(name="router", replicas=1, backend="SGLang Router"),
        ],
        pd_revision_state=PDRevisionState(running_revision_id=12),
    )
    plan = PDDeploymentPlan.model_validate(
        {
            "mode": "sglang-mooncake",
            "topology": "pd",
            "recipe_revision": 1,
            "router": "SGLang Model Gateway",
            "catalog_digest": "fixture",
            "mode_spec": {"name": "sglang-mooncake"},
            "roles": {
                "prefill": _resolved_role("SGLang", "0.5.8"),
                "decode": _resolved_role("SGLang", "0.5.7"),
                "router": _resolved_role("SGLang Model Gateway", "0.3.2"),
                "kv-conductor": _resolved_role("KV Conductor", "0.1.0"),
            },
        }
    )
    head = ModelRevision(id=12, model_id=2, revision=1, spec={}, plan=plan.model_dump())
    target_rev = SimpleNamespace(
        revision=2,
        status="active",
        auto_select=True,
        requires={"router": ">=0.3.0"},
        mode_spec=SimpleNamespace(backend_versions=">=0.5.7"),
    )
    monkeypatch.setattr(
        pd_catalog_updates,
        "load_pd_mode_catalog",
        lambda: SimpleNamespace(
            recipes={
                plan.mode: [
                    SimpleNamespace(
                        topology="pd",
                        router="SGLang Model Gateway",
                        revisions=[target_rev],
                    )
                ]
            }
        ),
    )
    monkeypatch.setattr(
        pd_catalog_updates,
        "load_pd_deployment_resolution",
        AsyncMock(
            return_value=PDDeploymentResolution(
                status="satisfied", plan=plan.model_copy(update={"recipe_revision": 2})
            )
        ),
    )

    save_draft, resolve_draft, _ = await pd_catalog_updates._resolve_catalog_update(
        object(), model, head
    )
    resolve_by_name = {role.name: role for role in resolve_draft.roles}
    assert resolve_by_name["prefill"].backend_version == "0.5.8"
    assert resolve_by_name["decode"].backend_version == "0.5.7"
    assert resolve_by_name["router"].backend == "SGLang Model Gateway"
    assert resolve_by_name["router"].backend_version == "0.3.2"
    assert "kv-conductor" not in resolve_by_name

    # Saved draft preserves user's unpinned decode and SGLang Router family intent.
    save_by_name = {role.name: role for role in save_draft.roles}
    assert save_by_name["prefill"].backend_version == "0.5.8"
    assert save_by_name["decode"].backend_version is None
    assert save_by_name["router"].backend == "SGLang Router"
    assert save_by_name["router"].backend_version is None
    assert "kv-conductor" not in save_by_name


@pytest.mark.asyncio
async def test_batch_catalog_updates_fast_path_skips_db_when_no_newer_revisions(
    monkeypatch,
):
    model_up_to_date = Model(
        id=1,
        name="current",
        source="huggingface",
        huggingface_repo_id="org/qwen",
        owner_principal_id=5,
        cluster_id=7,
        disaggregation=DisaggregationSpec(mode="vllm-nixl"),
        pd_revision_state=PDRevisionState(running_revision_id=12),
    )
    model_pinned = Model(
        id=2,
        name="pinned",
        source="huggingface",
        huggingface_repo_id="org/qwen",
        owner_principal_id=5,
        cluster_id=7,
        disaggregation=DisaggregationSpec(mode="vllm-nixl", recipe_revision=1),
        pd_revision_state=PDRevisionState(running_revision_id=13),
    )
    model_pending = Model(
        id=3,
        name="pending",
        source="huggingface",
        huggingface_repo_id="org/qwen",
        owner_principal_id=5,
        cluster_id=7,
        disaggregation=DisaggregationSpec(mode="vllm-nixl"),
        pd_revision_state=PDRevisionState(running_revision_id=14, target_revision_id=15),
    )
    plan_v2 = PDDeploymentPlan.model_validate(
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
    plan_v1 = plan_v2.model_copy(update={"recipe_revision": 1})
    heads = {
        1: ModelRevision(id=12, model_id=1, revision=1, spec={}, plan=plan_v2.model_dump()),
        2: ModelRevision(id=13, model_id=2, revision=1, spec={}, plan=plan_v1.model_dump()),
        3: ModelRevision(id=14, model_id=3, revision=1, spec={}, plan=plan_v1.model_dump()),
    }
    monkeypatch.setattr(
        pd_catalog_updates,
        "load_pd_mode_catalog",
        lambda: SimpleNamespace(
            recipes={
                "vllm-nixl": [
                    SimpleNamespace(
                        topology="pd",
                        router="vLLM Router",
                        revisions=[
                            SimpleNamespace(revision=1, status="active", auto_select=True),
                            SimpleNamespace(revision=2, status="active", auto_select=True),
                        ],
                    )
                ]
            }
        ),
    )
    preload = AsyncMock(side_effect=AssertionError("must not query DB on fast path"))
    resolve = AsyncMock(side_effect=AssertionError("must not resolve on fast path"))
    monkeypatch.setattr(pd_catalog_updates, "preload_pd_resolution_context", preload)
    monkeypatch.setattr(pd_catalog_updates, "load_pd_deployment_resolution", resolve)

    updates = await pd_catalog_updates.pd_catalog_update_revisions(
        object(), [model_up_to_date, model_pinned, model_pending], heads
    )

    assert updates == {1: None, 2: None, 3: None}
    preload.assert_not_awaited()
    resolve.assert_not_awaited()


@pytest.mark.asyncio
async def test_batch_catalog_updates_preloads_once_and_skips_remote_probes(
    monkeypatch,
):
    from gpustack.scheduler import calculator, scheduler
    from gpustack.schemas.models import RoleSpec
    from gpustack.server import pd_mode_resolver

    m1 = Model(
        id=1,
        name="epd-1",
        source="huggingface",
        huggingface_repo_id="org/vl-1",
        owner_principal_id=5,
        cluster_id=7,
        backend="vLLM",
        disaggregation=DisaggregationSpec(mode="vllm-nixl", topology="epd"),
        roles=[
            RoleSpec(name="encoder", replicas=1),
            RoleSpec(name="prefill", replicas=1),
            RoleSpec(name="decode", replicas=1),
            RoleSpec(name="router", replicas=1),
        ],
        pd_revision_state=PDRevisionState(running_revision_id=10),
    )
    m2 = Model(
        id=2,
        name="pd-2",
        source="huggingface",
        huggingface_repo_id="org/llm-2",
        owner_principal_id=5,
        cluster_id=8,
        backend="vLLM",
        disaggregation=DisaggregationSpec(mode="vllm-nixl", topology="pd"),
        roles=[
            RoleSpec(name="prefill", replicas=1),
            RoleSpec(name="decode", replicas=1),
            RoleSpec(name="router", replicas=1),
        ],
        pd_revision_state=PDRevisionState(running_revision_id=20),
    )
    m3_up_to_date = Model(
        id=3,
        name="pd-current",
        source="huggingface",
        huggingface_repo_id="org/llm-3",
        owner_principal_id=5,
        cluster_id=7,
        backend="vLLM",
        disaggregation=DisaggregationSpec(mode="vllm-nixl", topology="pd"),
        roles=[
            RoleSpec(name="prefill", replicas=1),
            RoleSpec(name="decode", replicas=1),
            RoleSpec(name="router", replicas=1),
        ],
        pd_revision_state=PDRevisionState(running_revision_id=30),
    )
    epd_plan_v1 = PDDeploymentPlan.model_validate(
        {
            "mode": "vllm-nixl",
            "topology": "epd",
            "recipe_revision": 1,
            "router": "vLLM Router",
            "catalog_digest": "fixture",
            "mode_spec": {"name": "vllm-nixl"},
            "roles": {},
        }
    )
    pd_plan_v1 = epd_plan_v1.model_copy(update={"topology": "pd"})
    pd_plan_v2 = pd_plan_v1.model_copy(update={"recipe_revision": 2})
    heads = {
        1: ModelRevision(id=10, model_id=1, revision=1, spec={}, plan=epd_plan_v1.model_dump()),
        2: ModelRevision(id=20, model_id=2, revision=1, spec={}, plan=pd_plan_v1.model_dump()),
        3: ModelRevision(id=30, model_id=3, revision=1, spec={}, plan=pd_plan_v2.model_dump()),
    }
    catalog = SimpleNamespace(
        mode=lambda _name: SimpleNamespace(
            name="vllm-nixl", gpu_filters=None, connector_variants={}
        ),
        recipes={
            "vllm-nixl": [
                SimpleNamespace(
                    topology="epd",
                    router="vLLM Router",
                    revisions=[
                        SimpleNamespace(revision=2, status="active", auto_select=True)
                    ],
                ),
                SimpleNamespace(
                    topology="pd",
                    router="vLLM Router",
                    revisions=[
                        SimpleNamespace(revision=2, status="active", auto_select=True)
                    ],
                ),
            ]
        },
    )
    monkeypatch.setattr(pd_catalog_updates, "load_pd_mode_catalog", lambda: catalog)
    monkeypatch.setattr(pd_mode_resolver, "load_pd_mode_catalog", lambda: catalog)

    worker_query = AsyncMock(return_value=[])
    backend_query = AsyncMock(return_value=[])
    override_query = AsyncMock(return_value=[])
    role_images = AsyncMock(return_value=SimpleNamespace(images=[]))
    monkeypatch.setattr(pd_mode_resolver.Worker, "all_by_fields", worker_query)
    monkeypatch.setattr(
        pd_mode_resolver.InferenceBackend, "all_by_fields", backend_query
    )
    monkeypatch.setattr(
        pd_mode_resolver.RunnerOverrideEntry, "all_by_fields", override_query
    )
    monkeypatch.setattr(pd_mode_resolver, "active_role_images", role_images)

    remote_probe = AsyncMock(
        side_effect=AssertionError("list catalog check must never call remote probes")
    )
    monkeypatch.setattr(calculator, "get_pretrained_config_with_workers", remote_probe)
    monkeypatch.setattr(scheduler, "get_pretrained_config_with_workers", remote_probe)

    def fake_resolve(deployment, *_args, **_kwargs):
        plan = (
            epd_plan_v1.model_copy(update={"recipe_revision": 2})
            if deployment.disaggregation.topology == "epd"
            else pd_plan_v2
        )
        return PDDeploymentResolution(status="satisfied", plan=plan)

    monkeypatch.setattr(pd_mode_resolver, "resolve_pd_deployment", fake_resolve)

    updates = await pd_catalog_updates.pd_catalog_update_revisions(
        object(), [m1, m2, m3_up_to_date], heads
    )

    assert updates == {1: 2, 2: 2, 3: None}
    # Preloaded ONCE across both candidates instead of N+1 queries per model.
    assert worker_query.await_count == 1
    assert backend_query.await_count == 1
    assert override_query.await_count == 1
    assert role_images.await_count == 1
    remote_probe.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("non_clean_status", ["needs_confirmation", "mismatch"])
async def test_catalog_update_only_advertises_clean_satisfied_upgrades(
    monkeypatch, non_clean_status
):
    from gpustack.schemas.pd_mode_resolution import PDResolutionReason

    model = Model(
        id=1,
        name="qwen",
        source="huggingface",
        huggingface_repo_id="org/qwen",
        owner_principal_id=5,
        cluster_id=7,
        disaggregation=DisaggregationSpec(mode="vllm-nixl"),
        pd_revision_state=PDRevisionState(running_revision_id=12),
    )
    plan_v1 = PDDeploymentPlan.model_validate(
        {
            "mode": "vllm-nixl",
            "topology": "pd",
            "recipe_revision": 1,
            "router": "vLLM Router",
            "catalog_digest": "fixture",
            "mode_spec": {"name": "vllm-nixl"},
            "roles": {},
        }
    )
    plan_v2 = plan_v1.model_copy(update={"recipe_revision": 2})
    head = ModelRevision(
        id=12, model_id=1, revision=1, spec={}, plan=plan_v1.model_dump()
    )
    catalog = SimpleNamespace(
        recipes={
            "vllm-nixl": [
                SimpleNamespace(
                    topology="pd",
                    router="vLLM Router",
                    revisions=[
                        SimpleNamespace(revision=1, status="active", auto_select=True),
                        SimpleNamespace(revision=2, status="active", auto_select=True),
                    ],
                )
            ]
        }
    )
    monkeypatch.setattr(pd_catalog_updates, "load_pd_mode_catalog", lambda: catalog)
    monkeypatch.setattr(
        pd_catalog_updates,
        "preload_pd_resolution_context",
        AsyncMock(return_value=SimpleNamespace()),
    )
    non_clean = PDDeploymentResolution(
        status=non_clean_status,
        plan=plan_v2,
        reasons=[
            PDResolutionReason(
                code=(
                    "version_unconfirmed"
                    if non_clean_status == "needs_confirmation"
                    else "version_mismatch"
                ),
                role="prefill",
                message="unverified or conflicting",
            )
        ],
    )
    monkeypatch.setattr(
        pd_catalog_updates,
        "load_pd_deployment_resolution",
        AsyncMock(return_value=non_clean),
    )

    assert (
        await pd_catalog_updates.pd_catalog_update_revision(object(), model, head)
        is None
    )
    assert await pd_catalog_updates.pd_catalog_update_revisions(
        object(), [model], {1: head}
    ) == {1: None}
    with pytest.raises(NotFoundException):
        await pd_catalog_updates._resolve_catalog_update(object(), model, head)


@pytest.mark.asyncio
async def test_batch_catalog_updates_isolates_per_model_resolution_errors(
    monkeypatch, caplog
):
    bad_model = Model(
        id=101,
        name="bad-pd",
        source="huggingface",
        huggingface_repo_id="org/bad",
        owner_principal_id=5,
        cluster_id=7,
        disaggregation=DisaggregationSpec(mode="vllm-nixl"),
        pd_revision_state=PDRevisionState(running_revision_id=10),
    )
    good_model = Model(
        id=102,
        name="good-pd",
        source="huggingface",
        huggingface_repo_id="org/good",
        owner_principal_id=5,
        cluster_id=7,
        disaggregation=DisaggregationSpec(mode="vllm-nixl"),
        pd_revision_state=PDRevisionState(running_revision_id=20),
    )
    plan_v1 = PDDeploymentPlan.model_validate(
        {
            "mode": "vllm-nixl",
            "topology": "pd",
            "recipe_revision": 1,
            "router": "vLLM Router",
            "catalog_digest": "fixture",
            "mode_spec": {"name": "vllm-nixl"},
            "roles": {},
        }
    )
    plan_v2 = plan_v1.model_copy(update={"recipe_revision": 2})
    heads = {
        101: ModelRevision(id=10, model_id=101, revision=1, spec={}, plan=plan_v1.model_dump()),
        102: ModelRevision(id=20, model_id=102, revision=1, spec={}, plan=plan_v1.model_dump()),
    }
    catalog = SimpleNamespace(
        recipes={
            "vllm-nixl": [
                SimpleNamespace(
                    topology="pd",
                    router="vLLM Router",
                    revisions=[
                        SimpleNamespace(revision=1, status="active", auto_select=True),
                        SimpleNamespace(revision=2, status="active", auto_select=True),
                    ],
                )
            ]
        }
    )
    monkeypatch.setattr(pd_catalog_updates, "load_pd_mode_catalog", lambda: catalog)
    monkeypatch.setattr(
        pd_catalog_updates,
        "preload_pd_resolution_context",
        AsyncMock(return_value=SimpleNamespace()),
    )

    async def fake_resolve(_session, draft, **_kwargs):
        if draft.name == "bad-pd":
            raise RuntimeError("corrupt model data")
        return PDDeploymentResolution(status="satisfied", plan=plan_v2)

    monkeypatch.setattr(
        pd_catalog_updates, "load_pd_deployment_resolution", fake_resolve
    )

    with caplog.at_level("WARNING"):
        updates = await pd_catalog_updates.pd_catalog_update_revisions(
            object(), [bad_model, good_model], heads
        )

    assert updates == {101: None, 102: 2}
    assert "101" in caplog.text
