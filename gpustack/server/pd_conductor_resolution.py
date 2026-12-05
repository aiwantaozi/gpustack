"""Resolve the launch contract of an explicitly configured CPU Conductor."""

import re
import shlex
from typing import List, Optional

from gpustack.schemas.inference_backend import (
    KV_CONDUCTOR_TUNING,
    CommonParameterHint,
    MotorKVConductorConfig,
)
from gpustack.schemas.models import ModelSpecBase, RoleResources, RoleSpec
from gpustack.schemas.pd_mode_resolution import PDImageArtifact, PDResolvedRole
from gpustack.schemas.role_images import RoleImageSelection
from gpustack.utils.motor_kv_conductor import (
    KV_CONDUCTOR_CPU,
    KV_CONDUCTOR_CPU_ENV,
    KV_CONDUCTOR_MEMORY,
    KV_CONDUCTOR_ROLE,
    kv_conductor_role_plan,
)
from gpustack.utils.template import placeholders
from gpustack.validation.pd.effective import (
    PDRoleConflict,
    argument_groups,
    resolve_environment,
    resolve_parameters,
)

_CONDUCTOR_BINDINGS = {'--host': '{{worker_ip}}', '--port': '{{port}}'}


def kv_conductor_common_parameters() -> List[CommonParameterHint]:
    return [
        CommonParameterHint(flag=flag, value_type='int', min=1)
        for flag in KV_CONDUCTOR_TUNING
    ]


def validate_conductor_role_inputs(role: RoleSpec) -> None:
    if role.backend_version:
        raise _conductor_invalid(
            'conductor_version_unsupported',
            'KV Conductor inherits its version from MindIE-Motor '
            'and cannot set backend_version.',
            'backend_version',
        )
    if role.image_name is not None and not role.image_name.strip():
        raise _conductor_invalid(
            'conductor_image_invalid',
            'KV Conductor image_name cannot be blank.',
            'image_name',
        )
    if role.backend is not None:
        if role.backend != 'Custom':
            raise _conductor_invalid(
                'conductor_backend_unsupported',
                'KV Conductor inherits its backend from MindIE-Motor '
                'and does not accept a standalone backend.',
                'backend',
            )
        if not (role.image_name and role.image_name.strip()):
            raise _conductor_invalid(
                'conductor_image_invalid',
                'KV Conductor with Custom backend requires an image_name.',
                'image_name',
            )


def _conductor_invalid(code: str, message: str, setting: str) -> PDRoleConflict:
    return PDRoleConflict(code, message, KV_CONDUCTOR_ROLE, setting)


def _conductor_arguments(
    argv: List[str], *, native: bool, editable: bool, setting: str
) -> List[str]:
    """Check the CPU service contract and remove only generated bind templates."""
    result = []
    seen = set()
    for flag, tokens in argument_groups(argv, tokenized=True):
        flag = '--port' if flag == '-p' else flag
        if not flag and editable:
            raise _conductor_invalid(
                'conductor_argument_invalid',
                'KV Conductor parameters must begin with an option.',
                setting,
            )
        if flag in _CONDUCTOR_BINDINGS:
            value = tokens[0].partition('=')[2] if len(tokens) == 1 else tokens[1]
            if value != _CONDUCTOR_BINDINGS[flag] or len(tokens) > 2 or flag in seen:
                raise _conductor_invalid(
                    'conductor_binding_managed',
                    f'KV Conductor {flag} must use {_CONDUCTOR_BINDINGS[flag]}.',
                    setting,
                )
        else:
            if any(token.startswith('-p') for token in tokens):
                raise _conductor_invalid(
                    'conductor_binding_managed',
                    'KV Conductor port is assigned by GPUStack.',
                    setting,
                )
            if any(placeholders(token) for token in tokens) or flag == '--':
                raise _conductor_invalid(
                    'conductor_argument_invalid',
                    'KV Conductor arguments must use literal values.',
                    setting,
                )
            if editable and native and flag not in KV_CONDUCTOR_TUNING:
                raise _conductor_invalid(
                    'conductor_argument_unsupported',
                    f'The built-in KV Conductor does not support {flag}.',
                    setting,
                )
            if flag in KV_CONDUCTOR_TUNING:
                _, equals, inline = tokens[0].partition('=')
                value = inline if equals else tokens[1] if len(tokens) == 2 else ''
                if (
                    flag in seen
                    or len(tokens) != (1 if equals else 2)
                    or not re.fullmatch(r'[0-9]{1,20}', value)
                    or not 0 < int(value) < 2**64
                ):
                    raise _conductor_invalid(
                        'conductor_argument_invalid',
                        f'KV Conductor {flag} requires one positive integer.',
                        setting,
                    )
            result.extend(tokens)
        seen.add(flag)
    return result


def _parse_conductor_command(raw: str, *, setting: str) -> List[str]:
    try:
        tokens = shlex.split(raw)
    except ValueError as exc:
        raise _conductor_invalid(
            'conductor_command_invalid', str(exc), setting
        ) from exc
    if not tokens or tokens[0].startswith('-') or placeholders(tokens[0]):
        raise _conductor_invalid(
            'conductor_command_invalid',
            'KV Conductor requires an executable command.',
            setting,
        )
    return _conductor_arguments(tokens, native=False, editable=False, setting=setting)


def _conductor_base_plan(
    role: RoleSpec,
    *,
    selection: Optional[RoleImageSelection],
    inherited_router: Optional[PDResolvedRole],
    config_image: Optional[str],
) -> PDResolvedRole:
    if role.image_name:
        return PDResolvedRole(
            backend=role.backend or 'Custom',
            image_name=role.image_name,
            artifact=PDImageArtifact(image_name=role.image_name),
            command_source='recipe',
            image_source='role',
            entrypoint=['python3', '-m', 'motor.kv_conductor'],
            health_check_path='/health',
            resources=RoleResources(cpu=KV_CONDUCTOR_CPU, memory=KV_CONDUCTOR_MEMORY),
            capabilities=['kv_index'],
        )
    if selection is not None:
        return kv_conductor_role_plan(selection)
    if config_image:
        return PDResolvedRole(
            backend=(inherited_router.backend if inherited_router else None)
            or 'MindIE-Motor',
            backend_version=(
                inherited_router.backend_version if inherited_router else None
            ),
            image_name=config_image,
            artifact=PDImageArtifact(image_name=config_image),
            command_source='recipe',
            image_source='backend_version',
            entrypoint=['python3', '-m', 'motor.kv_conductor'],
            health_check_path='/health',
            resources=RoleResources(cpu=KV_CONDUCTOR_CPU, memory=KV_CONDUCTOR_MEMORY),
            capabilities=['kv_index'],
        )
    if inherited_router is not None:
        if not inherited_router.image_name or inherited_router.artifact is None:
            raise _conductor_invalid(
                'conductor_image_unavailable',
                'MindIE-Motor Router image is required to launch KV Conductor.',
                'image_name',
            )
        inherited_artifact = PDImageArtifact(
            image_name=inherited_router.artifact.image_name,
            platform=inherited_router.artifact.platform,
            manifest_digest=inherited_router.artifact.manifest_digest,
            index_digest=inherited_router.artifact.index_digest,
        )
        return PDResolvedRole(
            backend=inherited_router.backend or 'MindIE-Motor',
            backend_version=inherited_router.backend_version,
            image_name=inherited_router.image_name,
            artifact=inherited_artifact,
            command_source='recipe',
            image_source=inherited_router.image_source,
            entrypoint=['python3', '-m', 'motor.kv_conductor'],
            health_check_path='/health',
            resources=RoleResources(cpu=KV_CONDUCTOR_CPU, memory=KV_CONDUCTOR_MEMORY),
            capabilities=['kv_index'],
        )
    raise _conductor_invalid(
        'conductor_image_unavailable',
        'KV Conductor requires a resolved MindIE-Motor image or explicit image_name.',
        'image_name',
    )


def _apply_conductor_command(
    plan: PDResolvedRole,
    role: RoleSpec,
    *,
    config_run_command: Optional[str],
    config_entrypoint: Optional[str],
) -> None:
    if role.run_command:
        plan.entrypoint = _parse_conductor_command(
            role.run_command, setting='run_command'
        )
        plan.run_command = role.run_command
        plan.command_source = 'role'
    elif config_run_command:
        plan.entrypoint = _parse_conductor_command(
            config_run_command, setting='run_command'
        )
        plan.run_command = config_run_command
        plan.command_source = 'backend_version'
    elif config_entrypoint:
        plan.entrypoint = _parse_conductor_command(
            config_entrypoint, setting='entrypoint'
        )
        plan.command_source = 'backend_version'


def configured_conductor_plan(
    deployment: ModelSpecBase,
    role: RoleSpec,
    *,
    selection: Optional[RoleImageSelection] = None,
    inherited_router: Optional[PDResolvedRole] = None,
    kv_conductor_config: Optional[MotorKVConductorConfig] = None,
) -> PDResolvedRole:
    validate_conductor_role_inputs(role)
    config_image = (
        kv_conductor_config.image_name.strip()
        if kv_conductor_config and kv_conductor_config.image_name
        else None
    )
    config_run_command = (
        kv_conductor_config.run_command
        if kv_conductor_config
        and kv_conductor_config.run_command
        and kv_conductor_config.run_command.strip()
        else None
    )
    config_entrypoint = (
        kv_conductor_config.entrypoint
        if kv_conductor_config
        and kv_conductor_config.entrypoint
        and kv_conductor_config.entrypoint.strip()
        else None
    )
    native = selection is not None and not (
        role.image_name
        or role.run_command
        or config_image
        or config_run_command
        or config_entrypoint
    )
    plan = _conductor_base_plan(
        role,
        selection=selection,
        inherited_router=inherited_router,
        config_image=config_image,
    )
    _apply_conductor_command(
        plan,
        role,
        config_run_command=config_run_command,
        config_entrypoint=config_entrypoint,
    )

    # A Conductor never inherits the engine's arguments or environment.
    isolated = role.model_copy(
        update={
            'backend_parameters': role.backend_parameters or [],
            'env_mode': 'replace',
        }
    )
    if role.run_command:
        defaults = []
        default_source = 'recipe'
    elif (
        kv_conductor_config is not None
        and kv_conductor_config.default_backend_param is not None
    ):
        defaults = kv_conductor_config.default_backend_param
        default_source = 'backend_version'
    else:
        defaults = [f'{flag} {value}' for flag, value in KV_CONDUCTOR_TUNING.items()]
        default_source = 'recipe'
    argv, sources = resolve_parameters(
        isolated,
        deployment,
        defaults=defaults,
        default_source=default_source,
        required={},
    )
    plan.backend_parameters = _conductor_arguments(
        argv, native=native, editable=True, setting='backend_parameters'
    )
    plan.parameter_sources = {
        flag: source
        for flag, source in sources.items()
        if flag not in ('--host', '--port', '-p')
    }
    plan.env, plan.env_sources = resolve_environment(
        isolated,
        deployment,
        backend={},
        version=(kv_conductor_config.env or {}) if kv_conductor_config else {},
        required={},
    )
    if any(
        key in KV_CONDUCTOR_CPU_ENV
        or not re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*', key)
        or '\x00' in value
        or placeholders(value)
        for key, value in plan.env.items()
    ):
        raise _conductor_invalid(
            'conductor_env_invalid',
            'KV Conductor requires literal environment values and cannot override '
            'CPU isolation settings.',
            'env',
        )
    resources = role.resources
    if resources is not None:
        plan.resources = RoleResources(
            cpu=resources.cpu if resources.cpu is not None else plan.resources.cpu,
            memory=(
                resources.memory
                if resources.memory is not None
                else plan.resources.memory
            ),
        )
    plan.common_parameters = kv_conductor_common_parameters()
    return plan
