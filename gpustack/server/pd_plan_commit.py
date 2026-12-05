"""Validate versioned deployment writes against the preview and current inputs."""

from typing import Any, Dict, Optional

from pydantic import ValidationError
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.api.exceptions import ConflictException
from gpustack.schemas.models import Model, ModelSpecBase, ModelWriteBase, PDCommitContext
from gpustack.schemas.pd_mode_resolution import PDDeploymentPlan
from gpustack.server.model_revisions import latest_revision, pd_revision_status
from gpustack.server.pd_mode_catalog import load_pd_mode_catalog
from gpustack.server.pd_mode_resolver import (
    PDModelProbe,
    load_pd_deployment_resolution,
    prepare_pd_plan_probe,
    resolution_can_commit,
    verify_pd_preview_token,
)
from gpustack.utils.motor_kv_conductor import KV_CONDUCTOR_ROLE


def _role_matching_tuple(
    role_data: Optional[Dict[str, Any]],
    *,
    is_engine: bool,
    default_backend: Optional[str],
    default_version: Optional[str],
    default_image: Optional[str],
) -> tuple[Optional[str], Optional[str], Optional[str]]:
    role_backend = role_data.get("backend") if role_data else None
    role_version = role_data.get("backend_version") if role_data else None
    role_image = role_data.get("image_name") if role_data else None
    if not is_engine:
        return (role_backend, role_version, role_image)
    backend = role_backend if role_backend is not None else default_backend
    version = (
        role_version
        if role_backend is not None or role_version is not None
        else default_version
    )
    image = (
        role_image
        if role_backend is not None or role_image is not None
        else default_image
    )
    return (backend, version, image)


def _recipe_matching_inputs(spec: Any) -> Optional[Dict[str, Any]]:
    """Extract the recipe-selection inputs from a ModelSpecBase or saved spec dict."""
    data = spec if isinstance(spec, dict) else spec.model_dump(mode="json")
    disagg = data.get("disaggregation")
    if not isinstance(disagg, dict):
        return None
    mode = disagg.get("mode")
    topology = disagg.get("topology") or "pd"
    vendor = (disagg.get("vendor") or "").lower() or None
    features = sorted(set(disagg.get("features") or []))
    default_backend = data.get("backend")
    default_version = data.get("backend_version")
    default_image = data.get("image_name")
    roles_by_name = {
        role["name"]: role
        for role in (data.get("roles") or [])
        if isinstance(role, dict) and role.get("name")
    }
    engine_roles = (
        ("encoder", "prefill", "decode") if topology == "epd" else ("prefill", "decode")
    )
    role_inputs = {
        name: _role_matching_tuple(
            roles_by_name.get(name),
            is_engine=name in engine_roles,
            default_backend=default_backend,
            default_version=default_version,
            default_image=default_image,
        )
        for name in (*engine_roles, "router", KV_CONDUCTOR_ROLE)
    }
    return {
        "mode": mode,
        "topology": topology,
        "vendor": vendor,
        "features": features,
        "roles": role_inputs,
    }


async def preserved_baseline_recipe_revision(
    session: Optional[AsyncSession],
    deployment: ModelSpecBase,
    model_id: Optional[int],
    *,
    for_update: bool = False,
) -> Optional[int]:
    """Return the saved plan's recipe_revision when recipe-matching inputs are unchanged."""
    disagg = deployment.disaggregation
    if (
        session is None
        or not hasattr(session, "exec")
        or model_id is None
        or disagg is None
        or disagg.recipe_revision is not None
    ):
        return None
    latest = await latest_revision(session, model_id, for_update=for_update)
    if latest is None or not latest.plan or not latest.spec:
        return None
    try:
        saved_plan = PDDeploymentPlan.model_validate(latest.plan)
    except ValidationError:
        return None
    if _recipe_matching_inputs(deployment) != _recipe_matching_inputs(latest.spec):
        return None
    catalog = load_pd_mode_catalog()
    for recipe in catalog.recipes.get(saved_plan.mode, []):
        if (recipe.topology, recipe.router) != (saved_plan.topology, saved_plan.router):
            continue
        for revision in recipe.revisions:
            if (
                revision.revision == saved_plan.recipe_revision
                and revision.status != "archived"
            ):
                return saved_plan.recipe_revision
    return None


async def deployment_with_preserved_recipe_revision(
    session: Optional[AsyncSession],
    deployment: ModelSpecBase,
    model_id: Optional[int],
    *,
    for_update: bool = False,
) -> ModelSpecBase:
    """Return a resolution copy pinned to the baseline recipe_revision if applicable."""
    baseline = await preserved_baseline_recipe_revision(
        session, deployment, model_id, for_update=for_update
    )
    if baseline is None:
        return deployment
    return deployment.model_copy(
        update={
            "disaggregation": deployment.disaggregation.model_copy(
                update={"recipe_revision": baseline}
            )
        }
    )


async def pd_commit_context(
    session: AsyncSession, model: Optional[Model], *, for_update: bool = False
) -> PDCommitContext:
    if model is None:
        return PDCommitContext()
    status = await pd_revision_status(
        session, model, include_legacy=True, for_update=for_update
    )
    return PDCommitContext(
        expected_saved_revision=status.saved_revision,
        expected_running_revision=status.running_revision,
        expected_target_revision=status.target_revision,
    )


async def confirm_pd_plan(
    session: AsyncSession,
    deployment: ModelWriteBase,
    context: PDCommitContext,
    *,
    owner_principal_id: int,
    cluster_id: Optional[int],
    model_id: Optional[int] = None,
    probe: Optional[PDModelProbe] = None,
    preserve_baseline_recipe_revision: bool = True,
    resolve_deployment: Optional[ModelSpecBase] = None,
) -> PDDeploymentPlan:
    """Recompute the authorized plan under the same transaction as the write."""
    commit = deployment.pd_plan_commit
    expected = PDCommitContext.model_validate(
        commit.model_dump(include=set(PDCommitContext.model_fields))
    )
    if expected != context:
        raise ConflictException(
            message="The deployment revision changed. Refresh the PD preview."
        )
    if resolve_deployment is None:
        resolve_deployment = (
            await deployment_with_preserved_recipe_revision(
                session, deployment, model_id, for_update=True
            )
            if preserve_baseline_recipe_revision
            else deployment
        )
    resolve_options = {"probe": probe} if probe is not None else {}
    resolution = await load_pd_deployment_resolution(
        session,
        resolve_deployment,
        owner_principal_id=owner_principal_id,
        cluster_id=cluster_id,
        **resolve_options,
    )
    if not resolution_can_commit(resolution):
        raise ConflictException(
            message="The PD execution requirements must be confirmed before saving."
        )
    plan = resolution.plan
    if not verify_pd_preview_token(
        commit.preview_token,
        deployment,
        plan,
        owner_principal_id=owner_principal_id,
        cluster_id=cluster_id,
        model_id=model_id,
        context=context,
        resolution=resolution,
    ):
        raise ConflictException(
            message="The PD preview expired or the deployment inputs changed. Refresh the preview."
        )
    return plan
