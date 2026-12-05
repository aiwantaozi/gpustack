"""Resolve Router backend definitions and command ownership."""

import re
import shlex
from dataclasses import dataclass, field
from typing import Dict, List, Literal, Optional

from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.schemas.inference_backend import InferenceBackend, is_sglang_router_family
from gpustack.schemas.models import (
    BackendEnum,
    PDModeEnum,
    RoleSpec,
    find_role,
    role_backend_field,
)
from gpustack.schemas.pd_modes import PDPeerStyleEnum, PDRouterProtocolEnum
from gpustack.utils.command import flatten_to_argv
from gpustack.utils.inference_backend import load_backend_definition

MODEL_PATH_PLACEHOLDER = "{{model_path}}"

NATIVE_VLLM_ROUTER_REPOSITORY = "vllm/vllm-router"
LEGACY_NATIVE_VLLM_ROUTER_VERSION = "0.1.17"
NATIVE_VLLM_ROUTER_VERSION = "0.1.18"
LEGACY_NATIVE_VLLM_ROUTER_IMAGE = (
    f"{NATIVE_VLLM_ROUTER_REPOSITORY}:v{LEGACY_NATIVE_VLLM_ROUTER_VERSION}"
)
NATIVE_VLLM_ROUTER_IMAGE = (
    f"{NATIVE_VLLM_ROUTER_REPOSITORY}:v{NATIVE_VLLM_ROUTER_VERSION}"
)
NATIVE_VLLM_ROUTER_AMD64_IMAGE = f"{NATIVE_VLLM_ROUTER_IMAGE}-x86_64"

LEGACY_NATIVE_VLLM_ROUTER_INDEX = (
    "sha256:1128e09f5dc92b201753bc2f306488942d608ec747410f6c207354f0bf377c42"
)
LEGACY_NATIVE_VLLM_ROUTER_MANIFESTS = {
    "linux/amd64": "sha256:cee5be1e3befa8784aa38ad1dfdfce5c121a9d067026d441988e25415404ba2e",
    "linux/arm64": "sha256:9bb911e0dcd2d86352537bc79873b0845411c73c37118063a636e73c8b6e149b",
}
NATIVE_VLLM_ROUTER_AMD64_MANIFEST = (
    'sha256:725021f8fa5d1db75996d81288f8da39600c0eb56bb8a1c6894ebea02d26e67e'
)


def has_explicit_pull_reference(image: Optional[str]) -> bool:
    """Check for an image reference with an explicit tag or digest."""
    if not image or re.search(r"\s", image):
        return False
    repository, separator, digest = image.partition("@")
    if separator:
        return bool(repository and re.fullmatch(r"sha256:[0-9a-f]{64}", digest))
    name, _, tag = image.rsplit("/", 1)[-1].partition(":")
    return bool(name and re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,127}", tag))


def native_vllm_router_image_version(image: str) -> Optional[str]:
    """Identify the upstream native Router image versions with a known CLI."""
    reference = image.removeprefix('docker.io/')
    if reference in (
        NATIVE_VLLM_ROUTER_IMAGE,
        NATIVE_VLLM_ROUTER_AMD64_IMAGE,
        f'{NATIVE_VLLM_ROUTER_REPOSITORY}@{NATIVE_VLLM_ROUTER_AMD64_MANIFEST}',
    ):
        return NATIVE_VLLM_ROUTER_VERSION
    repository, _, digest = reference.partition('@')
    if reference == LEGACY_NATIVE_VLLM_ROUTER_IMAGE or (
        repository == NATIVE_VLLM_ROUTER_REPOSITORY
        and digest
        in (
            LEGACY_NATIVE_VLLM_ROUTER_INDEX,
            *LEGACY_NATIVE_VLLM_ROUTER_MANIFESTS.values(),
        )
    ):
        return LEGACY_NATIVE_VLLM_ROUTER_VERSION
    return None


def is_native_vllm_router_selection(role: Optional[RoleSpec]) -> bool:
    return bool(
        role
        and role.name == 'router'
        and role.backend == 'vLLM Router'
        and role.image_name
        and native_vllm_router_image_version(role.image_name)
    )


_ISOLATED_CATALOG_ROUTER_BACKENDS = frozenset(
    {'sgl-router', 'vLLM Router', 'SGLang Model Gateway'}
)


def is_isolated_catalog_router(model, role_name: Optional[str]) -> bool:
    """Match non-Motor standalone CPU Routers selected by the frozen role catalog."""
    if role_name != 'router':
        return False
    executable = getattr(model, '_frozen_pd_router', None)
    mode = getattr(model, '_frozen_pd_mode', None)
    router = mode.router if mode else None
    return bool(
        executable
        and router
        and getattr(executable, 'image_source', None) == 'role_catalog'
        and getattr(executable, 'backend', None) in _ISOLATED_CATALOG_ROUTER_BACKENDS
        and getattr(router, 'adapter', None) != 'motor_v1'
        and getattr(router, 'protocol', None) != PDRouterProtocolEnum.USER_PROVIDED
    )


def is_standalone_sglang_router(model, role_name: Optional[str]) -> bool:
    """Match only native Router images selected by the frozen role catalog."""
    if not is_isolated_catalog_router(model, role_name):
        return False
    executable = getattr(model, '_frozen_pd_router', None)
    mode = getattr(model, '_frozen_pd_mode', None)
    router = mode.router if mode else None
    return bool(
        executable
        and executable.backend == 'sgl-router'
        and router
        and router.peers
        and router.peers.style == PDPeerStyleEnum.SGLANG_WORKER_URLS
    )


def _router_launch_reads_model_path(model, role_name: str) -> bool:
    """Whether the effective frozen Router launch references `{{model_path}}`.

    Recipe arguments whose flag the role overrides or suppresses are dropped,
    exactly as the Worker renders them, so an override such as a Hub tokenizer
    ID does not keep the recipe's tokenizer path alive.
    """
    from gpustack.validation.pd.effective import (
        argument_groups,
        suppressed_parameters,
    )

    executable = model._frozen_pd_router
    router = model._frozen_pd_mode.router
    overrides = flatten_to_argv(getattr(executable, 'backend_parameters', None))
    role = find_role(model, role_name) if hasattr(model, 'roles') else None
    replaced = suppressed_parameters(role) | {
        flag for flag, _ in argument_groups(overrides, tokenized=True) if flag
    }
    raw_recipe = (
        getattr(router, 'command', None)
        or getattr(executable, 'required_args', None)
        or []
    )
    recipe = [
        token
        for flag, tokens in argument_groups(raw_recipe, tokenized=True)
        if flag not in replaced
        for token in tokens
    ]
    values = [
        *recipe,
        *overrides,
        getattr(executable, 'run_command', None) or '',
        *(getattr(router, 'env', None) or {}).values(),
        *(getattr(executable, 'env', None) or {}).values(),
    ]
    return any(MODEL_PATH_PLACEHOLDER in value for value in values)


def standalone_router_model_files(
    model, role_name: Optional[str]
) -> Optional[Literal['none', 'tokenizer']]:
    """Select the model files an isolated catalog CPU Router can read.

    Returns:
        None when the role keeps the engine model acquisition (any non-Router
        role, an engine-image Router, or a Router the user brings). Otherwise
        'tokenizer' when the Router reads the bounded tokenizer whitelist, or
        'none' when it reads no model file at all.

    A catalog Router image reads model files only through `{{model_path}}`
    in its launch; without one it needs none. The isolated Router sees
    `{{model_path}}` as the read-only tokenizer directory. MindIE-Motor
    reads the tokenizer only for KV affinity, which is exactly when the plan
    carries a KV Conductor.
    """
    if role_name != 'router':
        return None
    executable = getattr(model, '_frozen_pd_router', None)
    mode = getattr(model, '_frozen_pd_mode', None)
    router = mode.router if mode else None
    if executable is None or router is None:
        return None
    if getattr(router, 'adapter', None) == 'motor_v1':
        from gpustack.utils.motor_kv_conductor import KV_CONDUCTOR_ROLE

        return 'tokenizer' if find_role(model, KV_CONDUCTOR_ROLE) else 'none'
    if (
        getattr(executable, 'image_source', None) != 'role_catalog'
        or getattr(router, 'protocol', None) == PDRouterProtocolEnum.USER_PROVIDED
    ):
        return None
    return 'tokenizer' if _router_launch_reads_model_path(model, role_name) else 'none'


def standalone_sglang_router_needs_tokenizer_files(
    model, role_name: Optional[str]
) -> bool:
    """Identify a catalog sgl-router whose launch reads the tokenizer directory."""
    return (
        is_standalone_sglang_router(model, role_name)
        and standalone_router_model_files(model, role_name) == 'tokenizer'
    )


def standalone_sglang_router_skips_model_files(model, role_name: Optional[str]) -> bool:
    """Skip acquisition when a catalog sgl-router launch reads no model file."""
    return (
        is_standalone_sglang_router(model, role_name)
        and standalone_router_model_files(model, role_name) == 'none'
    )


@dataclass
class RouterLaunch:
    source: str = 'recipe'
    command: Optional[str] = None
    entrypoint: Optional[List[str]] = None
    version: Optional[str] = None
    env: Dict[str, str] = field(default_factory=dict)

    @property
    def uses_backend_command(self) -> bool:
        return self.source in ('backend_version', 'backend_default')


def resolve_router_launch(
    model, backend: Optional[InferenceBackend] = None
) -> RouterLaunch:
    """Role command > selected version > selected backend default > recipe.

    Only an explicitly selected Router backend contributes a command. A parent
    backend supplies image/version defaults, never its engine invocation.
    Backend commands retain their entrypoint/args contract; role commands are
    complete invocations and replace that contract.
    """
    role = find_role(model, 'router')
    launch = RouterLaunch()
    if role is None:
        return launch
    frozen = getattr(model, "_frozen_pd_router", None)
    if frozen is not None:
        mode = model._frozen_pd_mode
        if mode.router.protocol != PDRouterProtocolEnum.USER_PROVIDED:
            return RouterLaunch(version=frozen.backend_version)
        if not frozen.run_command:
            return RouterLaunch(
                source="role",
                command=shlex.join(frozen.entrypoint or []),
                version=frozen.backend_version,
                env=frozen.env,
            )
        return RouterLaunch(
            source=frozen.command_source,
            command=frozen.run_command,
            entrypoint=frozen.entrypoint,
            version=frozen.backend_version,
            env=frozen.env,
        )
    command = getattr(role, 'run_command', None)
    has_role_command = bool(command and command.strip())
    if backend is not None and getattr(role, 'backend', None) == backend.backend_name:
        version = role_backend_field(role, 'backend_version', None)
        launch.version = backend.resolve_target_version(version) or version
        config = backend.version_configs.root.get(launch.version)
        launch.env = backend.get_backend_env(launch.version)
        version_command = config.run_command if config else None
        if version_command and version_command.strip():
            launch.source, launch.command = 'backend_version', version_command
        elif backend.default_run_command and backend.default_run_command.strip():
            launch.source, launch.command = (
                'backend_default',
                backend.default_run_command,
            )
        if launch.command:
            launch.entrypoint = backend.get_container_entrypoint(launch.version)
            if launch.version is None and backend.default_entrypoint:
                launch.entrypoint = shlex.split(backend.default_entrypoint)
        elif (
            not has_role_command
            and getattr(getattr(model, 'disaggregation', None), 'mode', None)
            == PDModeEnum.CUSTOM
        ):
            # A Custom Router can use a version's executable with no extra command.
            entrypoint = (
                config.entrypoint if config else None
            ) or backend.default_entrypoint
            if entrypoint:
                launch.entrypoint = shlex.split(entrypoint)
    if has_role_command:
        launch.source, launch.command, launch.entrypoint = 'role', command, None
    return launch


async def router_backend_definition(
    session: AsyncSession, model, *, cached: bool = False
) -> Optional[InferenceBackend]:
    """Load the Router's selected backend within the deployment owner's scope.

    Reconciliation uses the existing backend catalog cache, invalidated by
    backend writes and synchronized across servers. Admission reads its current
    session so an uncommitted definition can never be replaced by a cache entry.
    """
    role = find_role(model, 'router')
    if (
        role is None
        or not getattr(role, 'backend', None)
        or role.backend == BackendEnum.CUSTOM
        or is_sglang_router_family(role.backend)
        or is_native_vllm_router_selection(role)
    ):
        return None
    return await load_backend_definition(
        session, role.backend, getattr(model, 'owner_principal_id', None), cached=cached
    )
