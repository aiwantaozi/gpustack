"""Check and resolve an update to a deployment's selected PD recipe."""

import logging
from typing import Any, Dict, List, Mapping, Optional, Sequence

from pydantic import ValidationError
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.api.exceptions import ConflictException, NotFoundException
from gpustack.schemas.inference_backend import is_sglang_router_family
from gpustack.schemas.model_revisions import ModelRevision
from gpustack.schemas.models import (
    Model,
    ModelUpdate,
    RoleSpec,
    role_backend_field,
)
from gpustack.schemas.pd_mode_resolution import PDDeploymentPlan, PDDeploymentResolution
from gpustack.server.model_revisions import latest_revision
from gpustack.server.pd_mode_catalog import load_pd_mode_catalog
from gpustack.server.pd_mode_resolver import (
    PDModelProbe,
    PDResolutionContext,
    load_pd_deployment_resolution,
    preload_pd_resolution_context,
    prepare_pd_plan_probe,
    resolution_can_commit,
)
from gpustack.utils.version import version_in_range

logger = logging.getLogger(__name__)


def _role_requirement(target, role_name: str) -> Optional[str]:
    requires = getattr(target, "requires", None) or {}
    if role_name in requires:
        return requires[role_name]
    if role_name not in ("router", "kv-conductor"):
        mode_spec = getattr(target, "mode_spec", None)
        return getattr(mode_spec, "backend_versions", None)
    return None


def _satisfies_requirement(version: str, constraint: Optional[str]) -> bool:
    if not constraint:
        return True
    return version_in_range(version, constraint) is True


def _is_role_unpinned(draft: ModelUpdate, role: RoleSpec) -> bool:
    if role.name in ("router", "kv-conductor"):
        return (
            role.backend_version is None
            and role.image_name is None
            and role.run_command is None
        )
    return (
        role_backend_field(role, "backend_version", draft.backend_version) is None
        and role_backend_field(role, "image_name", draft.image_name) is None
        and role_backend_field(role, "run_command", draft.run_command) is None
    )


def _pin_existing_role(
    draft: ModelUpdate, role: RoleSpec, current: PDDeploymentPlan, target
) -> tuple[RoleSpec, bool]:
    if role.name == "kv-conductor":
        return role, False
    planned = current.roles.get(role.name)
    if (
        planned is None
        or not planned.backend_version
        or not _is_role_unpinned(draft, role)
        or not _satisfies_requirement(
            planned.backend_version, _role_requirement(target, role.name)
        )
    ):
        return role, False
    updates = {"backend_version": planned.backend_version}
    if (
        role.name == "router"
        and is_sglang_router_family(role.backend)
        and planned.backend
    ):
        updates["backend"] = planned.backend
    return role.model_copy(update=updates), True


def _pin_unpinned_roles(
    draft: ModelUpdate, current: PDDeploymentPlan, target
) -> ModelUpdate:
    """Keep unpinned roles on their current plan versions when still compatible.

    Prevents a catalog recipe update from silently upgrading unpinned engine
    or Router versions unless the newer recipe revision's ``requires``
    constraint no longer accepts the currently running version. KV Conductor
    inherits its image/version from MindIE-Motor, so pinning Router suffices.
    """
    if not current.roles or not draft.roles:
        return draft
    pinned_roles = []
    present = set()
    changed = False
    for role in draft.roles:
        present.add(role.name)
        updated, role_changed = _pin_existing_role(draft, role, current, target)
        changed = changed or role_changed
        pinned_roles.append(updated)
    for role_name in ("router",):
        planned = None if role_name in present else current.roles.get(role_name)
        if (
            planned is None
            or not planned.backend_version
            or (role_name == "router" and current.router == "Custom")
            or not _satisfies_requirement(
                planned.backend_version, _role_requirement(target, role_name)
            )
        ):
            continue
        pinned_roles.append(
            RoleSpec(
                name=role_name,
                replicas=1,
                backend=planned.backend,
                backend_version=planned.backend_version,
            )
        )
        changed = True
    if changed:
        return draft.model_copy(update={"roles": pinned_roles})
    return draft


def check_catalog_update_allowed(model: Model, latest: ModelRevision) -> None:
    state = model.pd_revision_state
    if not state or model.disaggregation is None or latest.plan is None:
        raise NotFoundException(message="This deployment has no verified PD baseline.")
    if model.disaggregation.recipe_revision is not None:
        raise ConflictException(
            message="The deployment's PD recipe revision is pinned."
        )
    if (
        state.target_revision_id
        or state.running_revision_id not in (None, latest.id)
        or state.legacy_review_required
    ):
        raise ConflictException(
            message="Apply or discard the saved deployment change before updating the PD recipe."
        )


def _catalog_update_candidate(
    model: Model,
    latest: ModelRevision,
    *,
    catalog: Any = None,
) -> tuple[PDDeploymentPlan, ModelUpdate, ModelUpdate]:
    """Validate eligibility and build unpinned (save) and pinned (resolve) drafts."""
    check_catalog_update_allowed(model, latest)
    try:
        current = PDDeploymentPlan.model_validate(latest.plan)
    except ValidationError:
        raise ConflictException(message="The saved PD plan is invalid.") from None
    active_catalog = catalog if catalog is not None else load_pd_mode_catalog()
    recipes = active_catalog.recipes.get(current.mode, [])
    candidates = sorted(
        (
            candidate
            for recipe in recipes
            if (recipe.topology, recipe.router) == (current.topology, current.router)
            for candidate in recipe.revisions
            if candidate.revision > current.recipe_revision
            and candidate.status == 'active'
            and candidate.auto_select
        ),
        key=lambda candidate: candidate.revision,
        reverse=True,
    )
    if not candidates:
        raise NotFoundException(
            message="No newer compatible PD recipe revision is available."
        )
    try:
        save_draft = ModelUpdate.model_validate(model)
    except ValidationError:
        raise ConflictException(
            message="The saved deployment no longer passes validation."
        ) from None
    resolve_draft = _pin_unpinned_roles(save_draft, current, candidates[0])
    return current, save_draft, resolve_draft


async def prepare_catalog_update_probe(
    session: AsyncSession, model: Model
) -> Optional[PDModelProbe]:
    """Run any remote model probes for a catalog update before acquiring a lock."""
    latest = await latest_revision(session, model.id, for_update=False)
    if latest is None:
        return None
    try:
        _, _, resolve_draft = _catalog_update_candidate(model, latest)
    except (NotFoundException, ConflictException):
        return None
    return await prepare_pd_plan_probe(
        session,
        resolve_draft,
        owner_principal_id=model.owner_principal_id,
        cluster_id=model.cluster_id,
    )


async def resolve_catalog_update(
    session: AsyncSession,
    model: Model,
    *,
    for_update: bool = False,
    probe: Optional[PDModelProbe] = None,
) -> tuple[ModelRevision, ModelUpdate, ModelUpdate, PDDeploymentResolution]:
    latest = await latest_revision(session, model.id, for_update=for_update)
    if latest is None:
        raise NotFoundException(message="This deployment has no saved revision.")
    save_draft, resolve_draft, resolution = await _resolve_catalog_update(
        session, model, latest, probe=probe
    )
    return latest, save_draft, resolve_draft, resolution


async def _resolve_catalog_update(
    session: AsyncSession,
    model: Model,
    latest: ModelRevision,
    *,
    probe: Optional[PDModelProbe] = None,
    resolution_context: Optional[PDResolutionContext] = None,
    skip_remote_probes: bool = False,
    catalog: Any = None,
) -> tuple[ModelUpdate, ModelUpdate, PDDeploymentResolution]:
    current, save_draft, resolve_draft = _catalog_update_candidate(
        model, latest, catalog=catalog
    )
    resolve_options: Dict[str, Any] = {
        "owner_principal_id": model.owner_principal_id,
        "cluster_id": model.cluster_id,
    }
    if probe is not None:
        resolve_options["probe"] = probe
    if resolution_context is not None:
        resolve_options["resolution_context"] = resolution_context
    if skip_remote_probes:
        resolve_options["skip_remote_probes"] = True
    result = await load_pd_deployment_resolution(
        session,
        resolve_draft,
        **resolve_options,
    )
    plan = result.plan
    compatible = bool(
        plan
        and result.status == "satisfied"
        and (plan.mode, plan.topology, plan.router)
        == (current.mode, current.topology, current.router)
        and plan.recipe_revision > current.recipe_revision
    )
    if not compatible:
        raise NotFoundException(
            message="No newer compatible PD recipe revision is available."
        )
    return save_draft, resolve_draft, result


async def pd_catalog_update_revision(
    session: AsyncSession, model: Model, latest: ModelRevision | None
) -> int | None:
    """Check for a compatible catalog update using an already-loaded head."""
    if latest is None:
        return None
    try:
        _, _, result = await _resolve_catalog_update(
            session, model, latest, skip_remote_probes=True
        )
    except (NotFoundException, ConflictException):
        return None
    return (
        result.plan.recipe_revision
        if result.status == "satisfied" and resolution_can_commit(result)
        else None
    )


def _collect_batch_catalog_candidates(
    models: Sequence[Model],
    heads: Mapping[int, ModelRevision],
    catalog: Any,
) -> tuple[List[tuple[Model, PDDeploymentPlan, ModelUpdate]], Dict[int, Optional[int]]]:
    candidates: List[tuple[Model, PDDeploymentPlan, ModelUpdate]] = []
    results: Dict[int, Optional[int]] = {}
    for model in models:
        if model.pd_revision_state is None:
            continue
        latest = heads.get(model.id)
        if latest is None:
            results[model.id] = None
            continue
        try:
            current, _, resolve_draft = _catalog_update_candidate(
                model, latest, catalog=catalog
            )
        except (NotFoundException, ConflictException):
            results[model.id] = None
            continue
        except Exception:
            logger.warning(
                "Failed to prepare PD catalog update candidate for model %s",
                model.id,
                exc_info=True,
            )
            results[model.id] = None
            continue
        candidates.append((model, current, resolve_draft))
    return candidates, results


async def pd_catalog_update_revisions(
    session: AsyncSession,
    models: Sequence[Model],
    heads: Mapping[int, ModelRevision],
) -> Dict[int, Optional[int]]:
    """Batch-check compatible catalog updates without N+1 DB or hub queries."""
    catalog = load_pd_mode_catalog()
    candidates, results = _collect_batch_catalog_candidates(models, heads, catalog)
    if not candidates:
        return results

    context = await preload_pd_resolution_context(
        session,
        [
            (draft, model.owner_principal_id, model.cluster_id)
            for model, _, draft in candidates
        ],
        catalog=catalog,
    )
    for model, current, draft in candidates:
        try:
            result = await load_pd_deployment_resolution(
                session,
                draft,
                owner_principal_id=model.owner_principal_id,
                cluster_id=model.cluster_id,
                resolution_context=context,
                skip_remote_probes=True,
            )
        except Exception:
            logger.warning(
                "Failed to resolve PD catalog update for model %s",
                model.id,
                exc_info=True,
            )
            results[model.id] = None
            continue
        plan = result.plan
        compatible = bool(
            plan
            and result.status == "satisfied"
            and (plan.mode, plan.topology, plan.router)
            == (current.mode, current.topology, current.router)
            and plan.recipe_revision > current.recipe_revision
        )
        results[model.id] = (
            plan.recipe_revision
            if compatible and resolution_can_commit(result)
            else None
        )
    return results
