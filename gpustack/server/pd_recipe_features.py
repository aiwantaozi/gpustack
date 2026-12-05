"""Apply named changes to a fresh copy of a recipe's launch declarations."""

from typing import Dict, List, Optional, Set

from gpustack.schemas.inference_backend import (
    InferenceBackend,
    MotorKVConductorConfig,
)
from gpustack.schemas.models import ModelSpecBase, RoleSpec
from gpustack.schemas.pd_mode_resolution import PDResolutionReason, PDResolvedRole
from gpustack.schemas.pd_modes import PDMode, PDRecipeRevision, iter_placeholders
from gpustack.schemas.role_images import (
    EngineCoordinate,
    RoleImage,
    RoleImageCatalog,
    RoleImageSelection,
)
from gpustack.server.pd_conductor_resolution import (
    configured_conductor_plan,
    validate_conductor_role_inputs,
)
from gpustack.utils.motor_kv_conductor import KV_CONDUCTOR_PROGRAM, KV_CONDUCTOR_ROLE
from gpustack.utils.version import version_in_range
from gpustack.validation.pd.effective import PDRoleConflict, argument_groups

_PROTECTED_FLAGS = {
    '--disaggregation-mode',
    '--disaggregation-transfer-backend',
    '--kv-transfer-config',
    '--pd-disaggregation',
    '--vllm-pd-disaggregation',
    '--kv-connector',
    '--host',
    '--port',
}

PD_FEATURE_CAPABILITIES = frozenset(
    {
        'kv_events',
        'kv_event_discovery',
        'kv_event_routing',
        'conductor_query',
        'kv_index',
        'metrics',
        'models_endpoint',
    }
)


def _named_items(field: str, values) -> dict:
    if field in ('args', 'connection_args'):
        groups = argument_groups(values)
        named = dict(groups)
        if len(groups) != len(named):
            raise ValueError(f'feature {field} cannot target repeated options')
        return named
    if field == 'ports':
        return {item['name']: item for item in values}
    return dict(values)


def _serialize_items(field: str, items: dict):
    if field in ('args', 'connection_args'):
        return [token for group in items.values() for token in group]
    if field == 'ports':
        return list(items.values())
    return items


def _remove_items(field: str, items: dict, removal: List[str], protected: set) -> None:
    for name in removal:
        if name not in items:
            raise ValueError(f'feature cannot remove undeclared {field} entry {name!r}')
        if (field in ('args', 'connection_args') and name in protected) or (
            field in ('args', 'connection_args', 'env')
            and any(iter_placeholders(items[name]))
        ):
            raise ValueError(f'feature cannot remove platform setting {name!r}')
        del items[name]


def _add_items(field: str, items: dict, addition, protected: set) -> None:
    added = _named_items(field, addition)
    conflicts = added.keys() & items.keys()
    if field in ('args', 'connection_args'):
        conflicts |= added.keys() & protected
        if len(added) != len(argument_groups(addition)) or '' in added:
            raise ValueError(f'feature {field} must contain unique named options')
    if field == 'ports' and len(added) != len(addition):
        raise ValueError('feature ports must have unique names')
    if conflicts:
        raise ValueError(
            f'feature cannot overwrite {field} entries {sorted(conflicts)}'
        )
    items.update(added)


def apply_pd_recipe_features(revision: PDRecipeRevision, features: List[str]) -> PDMode:
    """Apply all removals before additions and revalidate the result."""
    if not features:
        return revision.mode_spec
    if len(features) != len(set(features)):
        raise ValueError('feature names must be unique')
    unknown = set(features) - revision.features.keys()
    if unknown:
        raise ValueError(f'unknown features {sorted(unknown)}')

    mode = revision.mode_spec.model_dump()
    router = revision.mode_spec.router
    protected = (
        _PROTECTED_FLAGS
        | set(router.platform_owned_flags)
        | set(router.membership_api.requires_args)
    )
    roles = {**mode['roles'], 'router': mode['router']}
    for operation, apply in [('remove', _remove_items), ('add', _add_items)]:
        for name in features:
            for role, changes in getattr(
                revision.features[name], operation
            ).roles.items():
                target = roles.get(role)
                if target is None:
                    raise ValueError(f'feature {name!r} names undeclared role {role!r}')
                for field in changes.model_fields_set:
                    entries = getattr(changes, field)
                    if field not in target:
                        raise ValueError(
                            f'feature {name!r} cannot set {field} on {role!r}'
                        )
                    items = _named_items(field, target[field])
                    apply(
                        field,
                        items,
                        (
                            entries
                            if operation == 'remove'
                            else changes.model_dump()[field]
                        ),
                        protected,
                    )
                    target[field] = _serialize_items(field, items)
                    if field == 'connection_args':
                        target['command'] = []
    return PDMode.model_validate(mode)


def _motor_variant_catalog(
    catalog: RoleImageCatalog, coordinator: RoleImage
) -> RoleImageCatalog:
    return catalog.model_copy(
        update={
            'images': [
                image
                for image in catalog.images
                if image.release == coordinator.release
                and image.motor == coordinator.motor
            ]
        }
    )


def motor_catalog_with_companions(
    catalog: RoleImageCatalog,
    revision: PDRecipeRevision,
    features: List[str],
    coordinator: RoleSpec,
    conductor: Optional[RoleSpec],
    router_platforms: Optional[Set[str]],
    conductor_platforms: Optional[Set[str]],
    engines: Optional[List[EngineCoordinate]],
) -> tuple[RoleImageCatalog, bool]:
    """Prefer catalog Coordinators with a compatible automatic Conductor."""
    router = revision.mode_spec.router
    if (
        router is None
        or router.adapter != 'motor_v1'
        or 'kv_event_routing' not in features
        or coordinator.backend not in (None, 'MindIE-Motor')
        or (conductor is not None and bool(conductor.image_name))
    ):
        return catalog, False

    if coordinator.backend_version or coordinator.image_name:
        return catalog, True

    images = []
    for image, _ in catalog.programs('MindIE-Motor'):
        if router_platforms is not None and image.platform not in router_platforms:
            continue
        try:
            _select_conductor_image(
                _motor_variant_catalog(catalog, image),
                None,
                conductor_platforms,
                engines,
                preferred_platform=image.platform,
            )
        except PDRoleConflict:
            continue
        images.append(image)
    # Keep Coordinator diagnostics independent when no pair exists. Conductor
    # resolution can then explain why the selected Coordinator has no companion.
    return (catalog.model_copy(update={'images': images}) if images else catalog), True


def _catalog_coordinator_image(
    catalog: RoleImageCatalog, coordinator: PDResolvedRole
) -> Optional[RoleImage]:
    artifact = coordinator.artifact
    if artifact is None:
        return None
    return next(
        (
            image
            for image, _ in catalog.programs('MindIE-Motor')
            if (image.image, image.platform) == (artifact.image_name, artifact.platform)
            and (
                not artifact.manifest_digest
                or image.manifest_digest == artifact.manifest_digest
            )
        ),
        None,
    )


def _motor_events_engine_reason(
    name: str, role: PDResolvedRole, requirement: str
) -> Optional[PDResolutionReason]:
    artifact = role.artifact
    if not artifact:
        raise PDRoleConflict(
            'motor_events_engine_unverified',
            f'Motor KV Events requires an ARM64 vLLM-Ascend {requirement} Runner.',
            name,
        )
    if role.image_source != 'runner':
        return PDResolutionReason(
            code='motor_events_engine_unverified',
            message=(
                'Motor KV Events is only verified with official vLLM-Ascend '
                'Runner images. Please review the configuration.'
            ),
            role=name,
        )
    if artifact.platform != 'linux/arm64':
        return PDResolutionReason(
            code='motor_events_engine_unverified',
            message=(
                f'Motor KV Events requires an ARM64 vLLM-Ascend Runner '
                f'(current platform: {artifact.platform or "unknown"}).'
            ),
            role=name,
        )
    version_match = version_in_range(role.backend_version, requirement)
    if version_match is False:
        return PDResolutionReason(
            code='motor_events_engine_unverified',
            message=(
                f'Motor KV Events requires vLLM-Ascend {requirement} '
                f'(current version: {role.backend_version}).'
            ),
            role=name,
        )
    if version_match is None:
        return PDResolutionReason(
            code='motor_events_engine_unverified',
            message=(
                f'Unable to confirm vLLM-Ascend version satisfies '
                f'{requirement} for Motor KV Events.'
            ),
            role=name,
        )
    return None


def _router_kv_conductor_config(
    router_role: PDResolvedRole,
    backends: Optional[Dict[str, InferenceBackend]],
) -> Optional[MotorKVConductorConfig]:
    if not backends or not router_role.backend or not router_role.backend_version:
        return None
    backend = backends.get(router_role.backend)
    if not backend or not backend.version_configs:
        return None
    version_config = backend.version_configs.root.get(router_role.backend_version)
    return version_config.kv_conductor if version_config else None


def resolve_motor_conductor(
    revision: PDRecipeRevision,
    features: List[str],
    roles: Dict[str, PDResolvedRole],
    deployment: ModelSpecBase,
    conductor: Optional[RoleSpec],
    *,
    role_catalog: RoleImageCatalog,
    platforms: Optional[Set[str]] = None,
    engines: Optional[List[EngineCoordinate]] = None,
    pair_with_coordinator: bool = False,
    issues: Optional[List[PDResolutionReason]] = None,
    backends: Optional[Dict[str, InferenceBackend]] = None,
) -> None:
    """Add the CPU companion only to the enabled Motor plan."""
    router = revision.mode_spec.router
    if not router or router.adapter != 'motor_v1' or 'kv_event_routing' not in features:
        if conductor is not None:
            raise PDRoleConflict(
                'conductor_feature_required',
                'KV Conductor requires MindIE-Motor with KV Event Routing enabled.',
                KV_CONDUCTOR_ROLE,
                'backend',
            )
        return

    for name in ('prefill', 'decode'):
        role = roles[name]
        # The first revision uses the engine release recorded in its image matrix.
        requirement = revision.requires.get(name, '0.30.0')
        reason = _motor_events_engine_reason(name, role, requirement)
        if reason is not None:
            if issues is not None:
                issues.append(reason)
            else:
                raise PDRoleConflict(reason.code, reason.message, reason.role)
        flags = {flag for flag, _ in argument_groups(role.backend_parameters)}
        if flags & {
            '--tokenizer',
            '--tokenizer-mode',
            '--tokenizer-revision',
            '--skip-tokenizer-init',
            '--no-enable-prefix-caching',
        }:
            raise PDRoleConflict(
                'motor_events_engine_settings_unsupported',
                'Motor KV Events requires prefix caching with the deployment tokenizer.',
                name,
            )

    roles['prefill'].capabilities = list(
        dict.fromkeys([*roles['prefill'].capabilities, 'kv_events'])
    )
    if conductor is None:
        conductor = RoleSpec(name=KV_CONDUCTOR_ROLE)

    validate_conductor_role_inputs(conductor)
    router_role = roles['router']
    kv_conductor_config = _router_kv_conductor_config(router_role, backends)
    selection = None
    inherited_router = None
    if not conductor.image_name:
        if router_role.image_source == 'role_catalog':
            coordinator = (
                _catalog_coordinator_image(role_catalog, router_role)
                if pair_with_coordinator
                else None
            )
            selection = _select_conductor_image(
                (
                    _motor_variant_catalog(role_catalog, coordinator)
                    if coordinator
                    else role_catalog
                ),
                None,
                platforms,
                engines,
                preferred_platform=coordinator.platform if coordinator else None,
            )
        else:
            inherited_router = router_role
    roles[KV_CONDUCTOR_ROLE] = configured_conductor_plan(
        deployment,
        conductor,
        selection=selection,
        inherited_router=inherited_router,
        kv_conductor_config=kv_conductor_config,
    )


def _select_conductor_image(
    role_catalog: RoleImageCatalog,
    version: Optional[str],
    platforms: Optional[Set[str]],
    engines: Optional[List[EngineCoordinate]],
    *,
    preferred_platform: Optional[str] = None,
) -> RoleImageSelection:
    try:
        selection = role_catalog.select(
            KV_CONDUCTOR_PROGRAM,
            version=version,
            platforms=platforms,
            engines=engines,
            preferred_platform=preferred_platform,
        )
        if selection is None:
            raise ValueError(f'No published image for {KV_CONDUCTOR_PROGRAM}.')
    except ValueError as exc:
        raise PDRoleConflict(
            'conductor_catalog_image_unavailable',
            str(exc),
            KV_CONDUCTOR_ROLE,
            'backend_version',
        ) from exc
    return selection
