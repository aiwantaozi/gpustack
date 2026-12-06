import json
from importlib.resources import files
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import yaml

from gpustack.schemas.inference_backend import InferenceBackend, VersionConfigDict
from gpustack.schemas.models import (
    DisaggregationSpec,
    ModelSpecBase,
    RoleDefaultSuppressions,
)
from gpustack.server.pd_mode_catalog import (
    PDModeCatalogError,
    parse_pd_mode_catalog,
    pd_catalog_lock,
    related_pd_verifications,
    validate_pd_catalog_lock,
)
from tests.pd_role_catalog import use_test_role_catalog  # noqa: F401

pytestmark = pytest.mark.usefixtures('use_test_role_catalog')


@pytest.mark.asyncio
async def test_pd_backend_lookup_batches_shared_and_owned_rows(monkeypatch):
    from gpustack.server.pd_mode_resolver import _visible_pd_backends

    shared = InferenceBackend(backend_name="engine", default_run_command="shared")
    owned = InferenceBackend(
        backend_name="engine", owner_principal_id=7, default_run_command="owned"
    )
    foreign = InferenceBackend(backend_name="hidden", owner_principal_id=8)
    read = AsyncMock(return_value=[shared, owned, foreign])
    monkeypatch.setattr(InferenceBackend, "all_by_fields", read)

    result = await _visible_pd_backends(object(), 7, {"engine", "hidden"})

    assert list(result) == ["engine"]
    assert result["engine"].default_run_command == "owned"
    read.assert_awaited_once()


def deployment(**router):
    return ModelSpecBase(
        name='model',
        source='local_path',
        local_path='/model',
        backend='vLLM',
        image_name='example/engine:latest',
        disaggregation={'mode': 'vllm-nixl', 'topology': 'pd'},
        roles=[{'name': 'prefill'}, {'name': 'decode'}, {'name': 'router', **router}],
    )


def test_router_worker_placement_ignores_engine_gpu_pins():
    from gpustack.schemas.models import GPUSelector
    from gpustack.server.pd_mode_resolver import _workers_for_role

    draft = deployment(worker_selector={"pool": "router"})
    draft.gpu_selector = GPUSelector(gpu_ids=["engine-node:cuda:0"])
    [prefill, _, router] = draft.roles
    engine = SimpleNamespace(name="engine-node", labels={"pool": "engine"})
    cpu = SimpleNamespace(name="cpu-node", labels={"pool": "router"})
    other = SimpleNamespace(name="other-node", labels={})

    assert _workers_for_role(draft, router, [engine, cpu, other]) == [cpu]
    prefill.worker_selector = {"pool": "engine"}
    assert _workers_for_role(draft, prefill, [engine, cpu, other]) == [engine]


def test_explicit_unknown_version_never_selects_auto():
    backend = InferenceBackend(
        backend_name='test-custom',
        default_version='new',
        version_configs=VersionConfigDict(root={'new': {'image_name': 'example:new'}}),
    )
    assert backend.resolve_target_version() == 'new'
    with pytest.raises(KeyError, match='missing'):
        backend.get_version_config('missing')


def test_backend_source_round_trips_version_contract_and_parameter_hints():
    from gpustack.schemas.inference_backend_source import normalize_backend_yaml

    source = [
        {
            'backend_name': 'test-custom',
            'common_parameters': ['--foo', {'flag': '--bar', 'options': ['x', 'y']}],
            'version_configs': {
                'v1': {
                    'ports': [{'name': 'metrics'}],
                    'capabilities': ['metrics'],
                    'pd_router': {
                        'compatible_with': 'vLLM Router',
                        'upstream_version': '0.1.17',
                    },
                    'default_backend_param': ['--bar', 'x'],
                    'bundles': {
                        'vLLM Router': {
                            'version': '0.1.17',
                            'entrypoint': '/opt/router',
                        }
                    },
                }
            },
        }
    ]
    assert (
        yaml.safe_load(normalize_backend_yaml(yaml.safe_dump(source), strict=True))
        == source
    )


def test_catalog_has_published_pd_revisions_and_preserves_flat_modes():
    raw = yaml.safe_load(files('gpustack.assets').joinpath('pd-modes.yaml').read_text())
    catalog = parse_pd_mode_catalog(raw)
    nixl = catalog.mode('vllm-nixl')
    recipe = catalog.recipes['vllm-nixl'][0]
    assert (recipe.topology, recipe.router) == ('pd', 'vLLM Router')
    assert recipe.revisions[0].revision == 1
    assert recipe.revisions[0].mode_spec.router == nixl.router
    assert 'recipes' not in nixl.model_dump()


def test_related_verification_does_not_apply_event_observations_without_events():
    from gpustack.schemas.pd_mode_resolution import PDDeploymentPlan

    plan = PDDeploymentPlan(
        mode='vllm-nixl',
        topology='pd',
        recipe_revision=2,
        router='vLLM Router',
        catalog_digest='fixture',
        mode_spec={'name': 'vllm-nixl'},
        roles={},
    )
    [baseline] = related_pd_verifications(plan)
    assert baseline.recipe_revision == 1
    assert baseline.results == [
        "OpenAI JSON HTTP 200 with answer 42",
        "OpenAI SSE HTTP 200 and DONE",
    ]

    enabled = plan.model_copy(update={'features': ['kv_event_routing']})
    [related] = related_pd_verifications(enabled)
    assert related.recipe_revision == 2
    assert related.platform == 'linux/amd64'
    assert related.model == 'Qwen3-0.6B'
    assert related.results


def test_related_verification_reports_a_failure_without_inventing_a_revision():
    from gpustack.schemas.pd_mode_resolution import PDDeploymentPlan

    plan = PDDeploymentPlan(
        mode='vllm-ascend-mooncake',
        topology='pd',
        recipe_revision=1,
        router='vLLM Router',
        catalog_digest='fixture',
        mode_spec={'name': 'vllm-ascend-mooncake'},
        roles={},
    )
    [observation] = [
        item for item in related_pd_verifications(plan) if item.outcome == 'failed'
    ]
    assert observation.outcome == 'failed'
    assert observation.recipe_revision is None
    assert observation.platform == 'linux/arm64'
    assert observation.model == 'Qwen3.5-0.8B'
    assert not related_pd_verifications(
        plan.model_copy(update={'features': ['kv_event_routing']})
    )


_ASCEND_030_MANIFEST = (
    'sha256:10731d1957583e22312f0f18d9d6a6a9192f3d8adc1ccc6be518a510cc2b3811'
)


def _ascend_030_runner(manifest):
    return SimpleNamespace(
        backend='cann',
        backend_variant='910b',
        service_version='0.30.0',
        docker_image='docker.io/gpustack/runner:cann9.2-910b-vllm0.30.0',
        platform='linux/arm64',
        image_manifest_digest=manifest,
        dependencies={'mooncake-transfer-engine': '0.3.11.post1'},
        bundles=[
            {
                'name': 'vllm-router',
                'version': '0.1.17',
                'entrypoint': '/usr/local/python3.12.16/bin/vllm-router',
                'args': [],
                'launch_mode': 'python_launcher',
                'cli_flags': ['--enable-igw'],
            }
        ],
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "source_type,parameters,connector,edit_decode",
    [
        ("qwen3", [], "MooncakeConnectorV1", False),
        ("qwen3", [], "MooncakeConnectorV1", True),
        ("deepseek_v4", [], "MooncakeHybridConnector", False),
        (
            "qwen3",
            ['--hf-overrides={"layer_types":["full_attention","linear_attention"]}'],
            "MooncakeHybridConnector",
            False,
        ),
        (None, [], "MooncakeHybridConnector", False),
    ],
)
async def test_ascend_motor_preview_freezes_the_model_connector(
    monkeypatch, source_type, parameters, connector, edit_decode
):
    from unittest.mock import AsyncMock

    from gpustack.scheduler import scheduler
    from gpustack.schemas.pd_mode_resolution import PDDeploymentPlan
    from gpustack.server import pd_mode_resolver
    from gpustack.server.pd_mode_catalog import get_pd_mode
    from tests.pd_role_catalog import role_catalog

    draft = deployment(backend="MindIE-Motor")
    draft.image_name = None
    draft.backend_version = "0.30.0"
    draft.meta = {"pd_connector_variant": "hybrid"}
    draft.disaggregation = DisaggregationSpec(
        mode="vllm-ascend-mooncake", topology="pd"
    )
    draft.roles[0].worker_selector = {"pool": "prefill"}
    draft.roles[0].backend_parameters = parameters
    override = [
        '--kv-transfer-config',
        '{"kv_connector":"{{pd_connector}}","kv_connector_extra_config":{"custom_timeout":45}}',
    ]
    if edit_decode:
        draft.roles[1].backend_parameters = override
        draft.roles[0].default_suppressions = RoleDefaultSuppressions(
            backend_parameters=['--kv-transfer-config']
        )
    workers = [
        SimpleNamespace(
            name=f"{pool}-worker",
            worker_version=pd_mode_resolver.__version__,
            labels={"pool": pool},
            status=SimpleNamespace(
                gpu_devices=[SimpleNamespace(vendor="Ascend")],
                kernel=SimpleNamespace(name="Linux", architecture="aarch64"),
                pd_execution_versions=[1],
            ),
        )
        for pool in ("prefill", "decode")
    ]
    monkeypatch.setattr(
        pd_mode_resolver.Worker, "all_by_fields", AsyncMock(return_value=workers)
    )
    monkeypatch.setattr(
        pd_mode_resolver.RunnerOverrideEntry,
        "all_by_fields",
        AsyncMock(return_value=[]),
    )
    monkeypatch.setattr(
        pd_mode_resolver, "_visible_pd_backends", AsyncMock(return_value={})
    )
    monkeypatch.setattr(
        pd_mode_resolver, 'active_role_images', AsyncMock(return_value=role_catalog())
    )
    monkeypatch.setattr(
        pd_mode_resolver,
        "_worker_runners",
        lambda *args: {"vLLM": [_ascend_030_runner(_ASCEND_030_MANIFEST)]},
    )
    loader = AsyncMock(
        return_value=SimpleNamespace(model_type=source_type),
        side_effect=(
            ValueError("model config unavailable") if source_type is None else None
        ),
    )
    monkeypatch.setattr(scheduler, "get_pretrained_config_with_workers", loader)

    result = await pd_mode_resolver.load_pd_deployment_resolution(
        None, draft, owner_principal_id=12, cluster_id=1
    )

    assert result.status == "satisfied", result.reasons
    plan = PDDeploymentPlan.model_validate_json(result.plan.model_dump_json())
    assert plan.router == "MindIE-Motor"
    for role in ("prefill", "decode"):
        assert plan.mode_spec.role(role).connector["kv_connector"] == connector
        assert (
            get_pd_mode(plan.mode).role(role).connector["kv_connector"]
            == "{{pd_connector}}"
        )
    if edit_decode:
        assert plan.roles['decode'].backend_parameters == override
        assert plan.roles['decode'].parameter_sources['--kv-transfer-config'] == 'role'
        assert '--kv-transfer-config' not in plan.roles['prefill'].parameter_sources
    loader.assert_awaited_once()
    model = loader.await_args.args[0]
    assert model.local_path == "/model"
    assert model.owner_principal_id == 12
    assert model.worker_selector == {"pool": "prefill"}
    assert loader.await_args.kwargs["workers"] == [workers[0]]
    assert draft.meta == {"pd_connector_variant": "hybrid"}


def test_ascend_vllm_router_revision_3_is_removed():
    from gpustack.server.pd_mode_resolver import (
        resolution_can_commit,
        resolve_pd_deployment,
    )

    draft = deployment()
    draft.image_name = None
    draft.backend_version = '0.30.0'
    draft.disaggregation = DisaggregationSpec(
        mode='vllm-ascend-mooncake', topology='pd'
    )
    measured = _ascend_030_runner(_ASCEND_030_MANIFEST)
    runners = {'prefill': [measured], 'decode': [measured]}

    automatic = resolve_pd_deployment(draft, {'ascend'}, {}, runners)
    assert automatic.status == 'satisfied', automatic.reasons
    assert automatic.plan.recipe_revision == 2
    assert (
        automatic.plan.mode_spec.connector_variants['hybrid']
        == 'MooncakeHybridConnector'
    )
    assert [
        candidate.recipe_revision
        for candidate in automatic.candidates
        if candidate.router == 'vLLM Router'
    ] == [2, 1]
    assert all(candidate.recipe_revision != 3 for candidate in automatic.candidates)

    draft.disaggregation.recipe_revision = 3
    removed = resolve_pd_deployment(draft, {'ascend'}, {}, runners)
    assert removed.plan is None
    assert not resolution_can_commit(removed)
    assert removed.reasons[0].code == 'recipe_unavailable'


def test_auto_prefers_highest_satisfied_revision_over_unconfirmed(monkeypatch):
    from gpustack.server import pd_mode_resolver

    resolve = pd_mode_resolver._resolve_revision

    def with_confirmed_old_revision(model, recipe, revision, *args, **kwargs):
        candidate, plan = resolve(model, recipe, revision, *args, **kwargs)
        candidate.status = (
            'satisfied' if revision.revision == 1 else 'needs_confirmation'
        )
        return candidate, plan

    monkeypatch.setattr(
        pd_mode_resolver, '_resolve_revision', with_confirmed_old_revision
    )
    result = pd_mode_resolver.resolve_pd_deployment(deployment(), {'nvidia'}, {}, {})
    assert result.status == 'satisfied'
    assert result.plan.recipe_revision == 1
    assert result.candidates[0].recipe_revision == 2
    assert result.candidates[0].status == 'needs_confirmation'


def test_worker_requires_reported_execution_schema_and_role_platform():
    from gpustack.schemas.pd_mode_resolution import PDImageArtifact
    from gpustack.server.pd_mode_resolver import (
        _check_execution_workers,
        resolve_pd_deployment,
    )

    model = deployment()
    result = resolve_pd_deployment(model, {'nvidia'}, {}, {})
    result.status = 'satisfied'
    result.reasons = []
    result.plan.roles['router'].artifact = PDImageArtifact(
        image_name='registry/router:1',
        manifest_digest='sha256:' + '0' * 64,
        platform='linux/arm64',
    )
    worker = SimpleNamespace(
        name='cuda-host',
        worker_version='0.0.0',
        labels={},
        status=SimpleNamespace(
            gpu_devices=[SimpleNamespace(vendor='NVIDIA')],
            kernel=SimpleNamespace(name='Linux', architecture='x86_64'),
            pd_execution_versions=[],
        ),
    )
    _check_execution_workers(model, result, [worker])
    assert result.status == 'needs_confirmation'
    assert {reason.role for reason in result.reasons} == {'prefill', 'decode', 'router'}

    worker.status.pd_execution_versions = [1]
    result.status = 'satisfied'
    result.reasons = []
    _check_execution_workers(model, result, [worker])
    assert result.status == 'needs_confirmation'
    assert [reason.role for reason in result.reasons] == ['router']


def test_preview_suppression_preserves_user_values_and_catalog_defaults():
    from gpustack.schemas.pd_mode_resolution import PDImageArtifact
    from gpustack.schemas.role_images import RoleImageCatalog
    from gpustack.server.pd_mode_resolver import resolve_pd_deployment

    model = deployment(
        default_suppressions={'backend_parameters': ['retry-max-retries']},
        backend_parameters=['--policy=random'],
    )
    catalog = RoleImageCatalog(schema_version=1, images=[])
    result = resolve_pd_deployment(model, {'nvidia'}, {}, {}, role_catalog=catalog)
    router = result.plan.roles['router']
    assert '--retry-max-retries' not in router.parameter_sources
    assert router.parameter_sources['--policy'] == 'role'
    assert router.artifact == PDImageArtifact(image_name='example/engine:latest')

    model.roles[-1].default_suppressions.backend_parameters.append('--port')
    result = resolve_pd_deployment(model, {'nvidia'}, {}, {}, role_catalog=catalog)
    router = result.plan.roles['router']
    assert '--port' not in router.parameter_sources
    assert '--port' in router.required_args


def test_nixl_preview_preserves_recipe_templates_with_editable_connector_and_env():
    from gpustack.server.pd_mode_resolver import resolve_pd_deployment

    model = deployment()
    prefill = model.roles[0]
    prefill.backend_parameters = [
        '--kv-transfer-config',
        '{"kv_connector":"NixlConnector","kv_role":"kv_producer",'
        '"kv_load_failure_policy":"{{kv_load_failure_policy}}"}',
    ]
    prefill.env = {
        'VLLM_NIXL_SIDE_CHANNEL_PORT': '{{ports.kv_side_channel}}',
        'UCX_NET_DEVICES': 'my-nic',
    }
    prefill.default_suppressions = RoleDefaultSuppressions(env=['UCX_NET_DEVICES'])
    model.roles[1].default_suppressions = RoleDefaultSuppressions(
        env=['UCX_NET_DEVICES']
    )
    result = resolve_pd_deployment(model, {'nvidia'}, {}, {})

    assert result.plan is not None, result.reasons
    effective = result.plan.roles['prefill']
    assert effective.parameter_sources['--kv-transfer-config'] == 'role'
    assert effective.env_sources['UCX_NET_DEVICES'] == 'role'
    assert effective.env['UCX_NET_DEVICES'] == 'my-nic'
    assert effective.required_env['UCX_NET_DEVICES'] == '{{net_device}}'
    assert (
        result.plan.mode_spec.role('prefill').env['UCX_NET_DEVICES'] == '{{net_device}}'
    )
    assert 'UCX_NET_DEVICES' not in result.plan.roles['decode'].env_sources


@pytest.mark.parametrize(
    'descriptor,setting',
    [
        ({'kv_connector': 'Different', 'kv_role': 'kv_producer'}, 'kv_connector'),
        ({'kv_connector': 'NixlConnector', 'kv_role': 'kv_consumer'}, 'kv_role'),
    ],
)
def test_nixl_connector_override_cannot_change_transport_or_role(descriptor, setting):
    from gpustack.server.pd_mode_resolver import resolve_pd_deployment

    model = deployment()
    model.roles[0].backend_parameters = ['--kv-transfer-config', json.dumps(descriptor)]
    result = resolve_pd_deployment(model, {'nvidia'}, {}, {})

    assert result.plan is None
    assert result.reasons[0].code == 'invalid_connector_override'
    assert setting in result.reasons[0].message


def test_packaged_catalog_preserves_published_revision_digests():
    assets = files('gpustack.assets')
    baseline = json.loads(assets.joinpath('pd-modes.lock.json').read_text())
    catalog = parse_pd_mode_catalog(
        yaml.safe_load(assets.joinpath('pd-modes.yaml').read_text())
    )
    validate_pd_catalog_lock(catalog, baseline)
    assert pd_catalog_lock(catalog) == baseline


def test_catalog_lock_rejects_changes_to_a_published_revision():
    path = files('gpustack.assets').joinpath('pd-modes.yaml')
    raw = yaml.safe_load(path.read_text())
    baseline = pd_catalog_lock(parse_pd_mode_catalog(raw))
    nixl = next(item for item in raw['modes'] if item['name'] == 'vllm-nixl')
    nixl['display_name'] = 'NIXL deployment'
    validate_pd_catalog_lock(parse_pd_mode_catalog(raw), baseline)

    nixl['recipes'][0]['revisions'].clear()
    nixl['recipes'].clear()
    with pytest.raises(PDModeCatalogError, match='vllm-nixl/pd/vLLM Router@1'):
        validate_pd_catalog_lock(parse_pd_mode_catalog(raw), baseline)


def test_recipe_features_remove_before_add_and_protect_platform_flags():
    from gpustack.schemas.pd_modes import PDRecipeRevision
    from gpustack.server.pd_recipe_features import apply_pd_recipe_features

    raw = yaml.safe_load(files('gpustack.assets').joinpath('pd-modes.yaml').read_text())
    recipe = parse_pd_mode_catalog(raw).recipes['vllm-nixl'][0]
    mode = recipe.revisions[0].mode_spec.model_dump()
    mode['roles']['prefill']['env']['FEATURE_FLAG'] = 'old'
    revision = PDRecipeRevision.model_validate(
        {
            'revision': 1,
            'mode_spec': mode,
            'features': {
                'replace': {
                    'remove': {'roles': {'prefill': {'env': ['FEATURE_FLAG']}}},
                    'add': {'roles': {'prefill': {'env': {'FEATURE_FLAG': 'new'}}}},
                },
                'protected': {
                    'remove': {'roles': {'router': {'connection_args': ['--port']}}}
                },
                'collision': {
                    'add': {'roles': {'prefill': {'env': {'FEATURE_FLAG': 'new'}}}}
                },
            },
        }
    )
    effective = apply_pd_recipe_features(revision, ['replace'])
    assert effective.roles['prefill'].env['FEATURE_FLAG'] == 'new'
    assert revision.mode_spec.roles['prefill'].env['FEATURE_FLAG'] == 'old'
    with pytest.raises(ValueError, match='platform setting'):
        apply_pd_recipe_features(revision, ['protected'])
    with pytest.raises(ValueError, match='cannot overwrite'):
        apply_pd_recipe_features(revision, ['collision'])


def test_preview_token_is_bound_to_scope_facts_and_input(config, monkeypatch):
    from gpustack.server import pd_mode_resolver as resolver
    from gpustack.schemas.pd_mode_resolution import PDDeploymentPlan

    monkeypatch.setattr(resolver.time, 'time', lambda: 1000)
    model = deployment()
    model.env = {'USER_CREDENTIAL': 'secret-value'}
    resolved = resolver.resolve_pd_deployment(model, {'nvidia'}, {}, {})
    plan = PDDeploymentPlan.model_validate(resolved.plan.model_dump(mode='json'))
    scope = dict(owner_principal_id=1, cluster_id=2, model_id=3, resolution=resolved)
    token = resolver.prepare_pd_preview_token(model, plan, **scope)
    assert 'secret-value' not in token
    assert resolver.verify_pd_preview_token(token, model, plan, **scope)
    assert not resolver.verify_pd_preview_token(
        token, model, plan, **{**scope, 'model_id': 4}
    )
    new_plan = plan.model_copy(update={'catalog_digest': 'new'})
    assert not resolver.verify_pd_preview_token(token, model, new_plan, **scope)
    assert not resolver.verify_pd_preview_token(
        token, model.model_copy(update={'env': {}}), plan, **scope
    )
    monkeypatch.setattr(resolver.time, 'time', lambda: 1000 + 15 * 60)
    assert not resolver.verify_pd_preview_token(token, model, plan, **scope)


def test_preview_token_binds_resolution_status_and_reason_codes(config, monkeypatch):
    from gpustack.schemas.pd_mode_resolution import (
        PDDeploymentResolution,
        PDResolutionReason,
    )
    from gpustack.server import pd_mode_resolver as resolver

    monkeypatch.setattr(resolver.time, 'time', lambda: 1000)
    model = deployment()
    plan = resolver.resolve_pd_deployment(model, {'nvidia'}, {}, {}).plan
    scope = dict(owner_principal_id=1, cluster_id=2, model_id=3)

    satisfied = PDDeploymentResolution(status='satisfied', plan=plan, reasons=[])
    token = resolver.prepare_pd_preview_token(
        model, plan, resolution=satisfied, **scope
    )
    assert resolver.verify_pd_preview_token(
        token, model, plan, resolution=satisfied, **scope
    )

    needs_confirm = PDDeploymentResolution(
        status='needs_confirmation',
        plan=plan,
        reasons=[
            PDResolutionReason(
                code='image_identity_unconfirmed',
                role='prefill',
                message='unconfirmed',
            ),
            PDResolutionReason(
                code='connector_dependency_unconfirmed',
                role='prefill',
                message='unconfirmed',
            ),
        ],
    )
    assert not resolver.verify_pd_preview_token(
        token, model, plan, resolution=needs_confirm, **scope
    )

    confirm_token = resolver.prepare_pd_preview_token(
        model, plan, resolution=needs_confirm, **scope
    )
    reordered = needs_confirm.model_copy(
        update={'reasons': list(reversed(needs_confirm.reasons))}
    )
    assert resolver.verify_pd_preview_token(
        confirm_token, model, plan, resolution=reordered, **scope
    )
    different_reasons = needs_confirm.model_copy(
        update={'reasons': needs_confirm.reasons[:1]}
    )
    assert not resolver.verify_pd_preview_token(
        confirm_token, model, plan, resolution=different_reasons, **scope
    )


def test_independent_router_auto_uses_version_defaults_and_version_port():
    from gpustack.server.pd_mode_resolver import resolve_pd_deployment

    router = InferenceBackend(
        backend_name='team-router-custom',
        default_version='team-rocks',
        default_backend_param=['--backend-default', 'fallback'],
        default_env={'SUPPRESS': 'remove this', 'PRECEDENCE': 'backend'},
        version_configs=VersionConfigDict(
            root={
                'team-rocks': {
                    'image_name': 'example/router:team',
                    'entrypoint': '/bin/vllm-router',
                    'run_command': '--host {{worker_ip}} --extra-port={{ports.extra}}',
                    'pd_router': {
                        'compatible_with': 'vLLM Router',
                        'upstream_version': '0.1.17',
                    },
                    'default_backend_param': [],
                    'env': {'PRECEDENCE': 'version'},
                    'ports': [{'name': 'extra'}],
                },
            }
        ),
    )
    model = deployment(
        backend=router.backend_name,
        env={'USER': 'role'},
        env_mode='merge',
        default_suppressions={'env': ['SUPPRESS']},
    )
    model.env = {'USER': 'deployment'}
    backends = {router.backend_name: router}
    result = resolve_pd_deployment(model, {'nvidia'}, backends, {})
    resolved = result.plan.roles['router']
    assert resolved.backend_version == 'team-rocks'
    assert resolved.image_name == 'example/router:team'
    assert resolved.entrypoint == ['/bin/vllm-router']
    assert resolved.backend_parameters == []
    assert resolved.env == {'USER': 'role', 'PRECEDENCE': 'version'}
    assert resolved.env_sources['PRECEDENCE'] == 'backend_version'
    assert resolved.parameter_sources['--host'] == 'backend_command'
    assert '--host' not in resolved.required_args
    assert {port.name for port in resolved.ports} == {'prometheus', 'extra'}

    model.roles[-1].backend_version = 'missing'
    result = resolve_pd_deployment(model, {'nvidia'}, backends, {})
    assert result.plan is None
    assert result.reasons[0].code == 'version_not_found'


@pytest.mark.parametrize(
    'image, explicit_ref',
    [
        ('example/router@sha256:' + '1' * 64, True),
        ('example/router:release', True),
        ('example:5000/router:release', True),
        ('example/router@sha256:bad', False),
        ('example/router:release@sha256:bad', False),
        ('example:5000/router', False),
        ('example/router:bad tag', False),
    ],
)
def test_declared_compatible_pd_router_accepts_an_explicit_pull_reference(
    image, explicit_ref
):
    from gpustack.server.pd_mode_resolver import (
        resolution_can_commit,
        resolve_pd_deployment,
    )

    router = InferenceBackend(
        backend_name='team-vllm',
        default_version='stable',
        version_configs=VersionConfigDict(
            root={
                'stable': {
                    'image_name': image,
                    'entrypoint': '/opt/team/vllm-router',
                    'pd_router': {
                        'compatible_with': 'vLLM Router',
                        'upstream_version': '0.1.17',
                    },
                },
            }
        ),
    )
    runner = SimpleNamespace(
        service_version='0.33.0',
        docker_image='example/verified-engine',
        platform='linux/amd64',
        image_manifest_digest='sha256:' + '2' * 64,
        dependencies={'nixl-cu12': '1'},
        bundles=[],
    )
    draft = deployment(backend=router.backend_name)
    draft.image_name = None
    draft.backend_version = runner.service_version
    result = resolve_pd_deployment(
        draft, {'nvidia'}, {router.backend_name: router}, {'vLLM': [runner]}
    )
    assert result.status == 'needs_confirmation', result.reasons
    assert result.plan is not None
    assert resolution_can_commit(result)
    resolved = result.plan.roles['router']
    assert resolved.image_name == image
    assert resolved.entrypoint == ['/opt/team/vllm-router']
    assert resolved.artifact.manifest_digest is None
    assert resolved.bundle is None
    codes = {reason.code for reason in result.reasons}
    assert ('router_compatibility_unverified' in codes) is explicit_ref


@pytest.mark.parametrize(
    'image, expected',
    [
        ('example/component:release', 'satisfied'),
        ('example/component@sha256:' + '1' * 64, 'satisfied'),
        ('example:5000/component', 'needs_confirmation'),
        ('example/component:release@sha256:bad', 'needs_confirmation'),
    ],
)
def test_custom_pd_accepts_explicit_role_pull_references(image, expected):
    from gpustack.server.pd_mode_resolver import resolve_pd_deployment

    draft = deployment(
        backend='Custom', image_name=image, run_command='router --port {{port}}'
    )
    draft.image_name = image
    draft.disaggregation = DisaggregationSpec(mode='custom', topology='pd')

    result = resolve_pd_deployment(draft, {'nvidia'}, {}, {})
    assert result.status == expected, result.reasons
    assert {role.image_name for role in result.plan.roles.values()} == {image}


def test_native_standalone_router_ignores_a_same_name_author_definition():
    from gpustack.server.pd_mode_resolver import (
        resolution_can_commit,
        resolve_pd_deployment,
    )
    from gpustack.utils.pd_router_launch import (
        NATIVE_VLLM_ROUTER_AMD64_IMAGE,
        NATIVE_VLLM_ROUTER_AMD64_MANIFEST,
        NATIVE_VLLM_ROUTER_IMAGE,
    )

    draft = deployment(backend='vLLM Router', image_name=NATIVE_VLLM_ROUTER_IMAGE)
    draft.image_name = None
    draft.backend_version = '0.33.0'
    backend = InferenceBackend(
        backend_name='vLLM Router',
        default_run_command='--host wrong',
        default_backend_param=['--not-a-native-flag'],
    )
    runner = SimpleNamespace(
        service_version='0.33.0',
        docker_image='example/verified-engine',
        platform='linux/amd64',
        image_manifest_digest='sha256:' + '2' * 64,
        dependencies={'nixl-cu12': '1'},
        bundles=[],
    )
    result = resolve_pd_deployment(
        draft, {'nvidia'}, {backend.backend_name: backend}, {'vLLM': [runner]}
    )
    assert result.status == 'needs_confirmation', result.reasons
    assert [(reason.code, reason.role) for reason in result.reasons] == [
        ('image_identity_unconfirmed', 'router')
    ]
    assert resolution_can_commit(result)
    router = result.plan.roles['router']
    assert router.image_name == NATIVE_VLLM_ROUTER_IMAGE
    assert router.artifact.manifest_digest is None
    assert router.entrypoint == ['/usr/local/bin/vllm-router']
    assert router.run_command is None
    assert '--not-a-native-flag' not in router.backend_parameters

    pinned = deployment(
        backend='vLLM Router', image_name=NATIVE_VLLM_ROUTER_AMD64_IMAGE
    )
    pinned.image_name = None
    pinned.backend_version = '0.33.0'
    pinned_result = resolve_pd_deployment(
        pinned, {'nvidia'}, {backend.backend_name: backend}, {'vLLM': [runner]}
    )
    assert pinned_result.status == 'satisfied', pinned_result.reasons
    assert (
        pinned_result.plan.roles['router'].artifact.manifest_digest
        == NATIVE_VLLM_ROUTER_AMD64_MANIFEST
    )


@pytest.mark.parametrize(
    'evidence, expected_code, expected_status',
    [
        ('version_mismatch', 'router_declared_version_mismatch', 'needs_confirmation'),
        ('missing', 'router_compatibility_unverified', 'needs_confirmation'),
        ('empty_bundles', 'router_compatibility_unverified', 'needs_confirmation'),
        ('unknown_cli', 'router_compatibility_unverified', 'needs_confirmation'),
        ('incompatible_cli', 'router_entrypoint_unverified', 'mismatch'),
        ('different_entrypoint', 'router_entrypoint_unverified', 'mismatch'),
        ('non_native', 'epd_native_router_required', 'mismatch'),
        ('ambiguous', 'router_entrypoint_unverified', 'mismatch'),
    ],
)
def test_declared_vllm_epd_router_distinguishes_missing_and_negative_evidence(
    evidence, expected_code, expected_status, monkeypatch
):
    from gpustack.server import pd_role_resolution
    from gpustack.server.pd_mode_resolver import (
        resolution_can_commit,
        resolve_pd_deployment,
    )
    from gpustack.utils.pd_router_launch import NATIVE_VLLM_ROUTER_AMD64_IMAGE

    alias = '0.18.0-custom'
    image = (
        'example.org/custom/router:release'
        if evidence == 'missing'
        else NATIVE_VLLM_ROUTER_AMD64_IMAGE
    )
    declared = '0.18.0' if evidence == 'version_mismatch' else '0.1.18'
    config = {
        'image_name': image,
        'pd_router': {'compatible_with': 'vLLM Router', 'upstream_version': declared},
    }
    if evidence == 'different_entrypoint':
        config['entrypoint'] = '/other/bin/vllm-router'
    backend = InferenceBackend(
        backend_name='vLLM Router',
        version_configs=VersionConfigDict(root={alias: config}),
    )
    draft = deployment(backend=backend.backend_name, backend_version=alias)
    draft.image_name = None
    draft.backend_version = '0.32.0'
    draft.disaggregation.topology = 'epd'
    draft.roles.insert(0, type(draft.roles[0])(name='encoder'))
    draft.meta = {'input_modalities': ['image']}
    original = pd_role_resolution._standalone_router_artifact

    def router_artifact(image, platform):
        artifact = original(image, platform)
        if evidence == 'unknown_cli':
            artifact.bundles[0].cli_flags = None
        elif evidence == 'empty_bundles':
            artifact.bundles = []
        elif evidence == 'incompatible_cli':
            artifact.bundles[0].cli_flags = ['--enable-igw']
        elif evidence == 'non_native':
            artifact.bundles[0].cli_flags = None
            artifact.bundles[0].launch_mode = 'python_launcher'
        elif evidence == 'ambiguous':
            artifact.bundles.append(artifact.bundles[0].model_copy())
        return artifact

    monkeypatch.setattr(
        pd_role_resolution, '_standalone_router_artifact', router_artifact
    )
    runner = SimpleNamespace(
        service_version='0.32.0',
        docker_image='example/verified-engine:0.32.0',
        platform='linux/amd64',
        image_manifest_digest='sha256:' + '2' * 64,
        dependencies={'nixl-cu12': '1', 'mooncake-transfer-engine': '1'},
        bundles=[],
    )
    result = resolve_pd_deployment(
        draft, {'nvidia'}, {backend.backend_name: backend}, {'vLLM': [runner]}
    )

    reason = next((item for item in result.reasons if item.code == expected_code), None)
    assert reason is not None, result.reasons
    assert reason.role == 'router'
    assert result.status == expected_status
    assert result.plan is not None
    assert resolution_can_commit(result)
    if expected_status == 'mismatch':
        return
    resolved = result.plan.roles['router']
    assert resolved.backend_version == alias
    assert resolved.entrypoint == ['/usr/local/bin/vllm-router']
    if evidence == 'version_mismatch':
        assert resolved.bundle.version == '0.1.18'
        assert '0.18.0' in reason.message and '0.1.18' in reason.message
    elif evidence in ('missing', 'empty_bundles'):
        assert resolved.bundle is None
    else:
        assert resolved.bundle.cli_flags is None


def test_runner_bundle_matches_launched_binary_and_cli_without_guessing_package_version():
    from gpustack.schemas.inference_backend import get_built_in_backend
    from gpustack.schemas.role_images import RoleImageCatalog
    from gpustack.server.pd_mode_resolver import resolve_pd_deployment

    model = deployment()
    model.image_name = None
    launcher = dict(
        name='vllm-router',
        version='0.1.16',
        entrypoint='/opt/python/bin/vllm-router',
        args=[],
        launch_mode='python_launcher',
        cli_flags=['--port'],
    )
    native = dict(
        name='vllm-router',
        version='0.1.17',
        entrypoint='/usr/bin/vllm-router',
        args=[],
        launch_mode='native_binary',
        cli_flags=['--port', '--enable-igw'],
    )
    runner = SimpleNamespace(
        service_version='0.30.0',
        docker_image='example/runner:latest',
        platform='linux/amd64',
        image_manifest_digest='sha256:' + '0' * 64,
        dependencies={'vllm-router': '0.1.16', 'nixl-cu12': '1'},
        bundles=[launcher, native],
    )
    backends = {backend.backend_name: backend for backend in get_built_in_backend()}
    catalog = RoleImageCatalog(schema_version=1, images=[])
    result = resolve_pd_deployment(
        model, {'nvidia'}, backends, {'vLLM': [runner]}, role_catalog=catalog
    )
    assert result.status == 'satisfied'
    router = result.plan.roles['router']
    assert router.backend_version == '0.1.17'
    assert router.entrypoint == ['/usr/bin/vllm-router']
    assert router.bundle.launch_mode == 'native_binary'
    assert router.image_name == runner.docker_image
    assert result.plan.roles['prefill'].image_name == runner.docker_image
    assert result.plan.roles['decode'].image_name == runner.docker_image
    assert router.artifact.manifest_digest == runner.image_manifest_digest

    manual_image = model.model_copy(update={'image_name': runner.docker_image})
    with_bundle = resolve_pd_deployment(
        manual_image, {'nvidia'}, backends, {'vLLM': [runner]}, role_catalog=catalog
    )
    assert with_bundle.status == 'satisfied', with_bundle.reasons
    assert with_bundle.plan.roles['router'].image_name == runner.docker_image
    assert with_bundle.plan.roles['router'].bundle.version == '0.1.17'

    for pin in (None, '0.1.17', '0.1.18'):
        standalone = model.model_copy(deep=True)
        standalone.roles[-1].backend = 'vLLM Router'
        standalone.roles[-1].backend_version = pin
        explicit = resolve_pd_deployment(
            standalone, {'nvidia'}, backends, {'vLLM': [runner]}
        )
        assert explicit.status == 'satisfied'
        expected_tag = 'v0.1.17' if pin == '0.1.17' else 'v0.1.18-x86_64'
        assert (
            explicit.plan.roles['router'].image_name
            == f'vllm/vllm-router:{expected_tag}'
        )
        assert explicit.plan.roles['router'].entrypoint == [
            '/usr/local/bin/vllm-router'
        ]

    runner.bundles = [launcher]
    result = resolve_pd_deployment(
        model, {'nvidia'}, backends, {'vLLM': [runner]}, role_catalog=catalog
    )
    assert result.status == 'mismatch'
    assert result.plan is not None
    assert result.plan.recipe_revision == 1
    assert result.reasons[0].code == 'router_entrypoint_unverified'


@pytest.mark.parametrize('name', ['vLLM Router', 'sgl-router', 'SGLang Model Gateway'])
def test_packaged_router_names_cannot_be_engine_selections(name):
    from gpustack.api.exceptions import BadRequestException
    from gpustack.validation.pd.roles import validate_roles

    draft = deployment()
    draft.roles[0].backend = name
    with pytest.raises(BadRequestException) as err:
        validate_roles(draft)
    assert "cannot use a built-in Router" in err.value.message

    draft.roles = None
    draft.disaggregation = None
    draft.backend = name
    with pytest.raises(BadRequestException) as err:
        validate_roles(draft)
    assert "only be used in the Router role" in err.value.message


def test_connector_absence_requires_complete_matching_probe():
    from gpustack.schemas.pd_mode_resolution import (
        PDDependencyProbe,
        PDImageArtifact,
        PDResolvedRole,
    )
    from gpustack.server.pd_role_resolution import connector_dependencies_confirmed

    artifact = PDImageArtifact(
        image_name='example/runner:release',
        platform='linux/amd64',
        manifest_digest='sha256:' + '1' * 64,
    )
    role = PDResolvedRole(command_source='image_entrypoint', artifact=artifact)
    assert connector_dependencies_confirmed(role, 'NIXL') is None
    artifact.dependency_probe = PDDependencyProbe(
        schema_version=1,
        status='complete',
        checked=['nixl', 'nixl-cu12', 'nixl-cu13'],
        image_manifest_digest='sha256:' + '2' * 64,
        platform='linux/amd64',
        mapping_digest='fixture',
        source_revision='fixture',
    )
    assert connector_dependencies_confirmed(role, 'NIXL') is None
    artifact.dependency_probe.image_manifest_digest = artifact.manifest_digest
    assert connector_dependencies_confirmed(role, 'NIXL') is False
    artifact.dependencies['nixl-cu13'] = '1'
    assert connector_dependencies_confirmed(role, 'NIXL') is True


@pytest.mark.parametrize('registry', ['', 'docker.io/', 'registry.example/'])
def test_explicit_engine_image_uses_only_exact_scoped_runner_evidence(registry):
    from gpustack.schemas.inference_backend import get_built_in_backend
    from gpustack.server.pd_mode_resolver import (
        resolution_can_commit,
        resolve_pd_deployment,
    )
    from gpustack.utils.pd_router_launch import NATIVE_VLLM_ROUTER_AMD64_MANIFEST

    runner_image = 'gpustack/runner:cuda13.0-vllm0.34.0'
    explicit = registry + runner_image
    draft = deployment(backend='vLLM Router')
    draft.image_name = explicit
    runner = SimpleNamespace(
        service_version='0.34.0',
        docker_image=runner_image,
        platform='linux/amd64',
        image_manifest_digest=None,
        dependencies={},
        bundles=None,
    )
    earlier_candidate = SimpleNamespace(
        **{
            **vars(runner),
            'service_version': '0.35.0',
            'docker_image': 'different/engine:0.35.0',
        }
    )
    backends = {backend.backend_name: backend for backend in get_built_in_backend()}
    result = resolve_pd_deployment(
        draft, {'nvidia'}, backends, {'vLLM': [earlier_candidate, runner]}
    )
    assert result.plan
    assert result.plan.roles['prefill'].pull_reference == explicit
    assert result.plan.roles['decode'].pull_reference == explicit
    if registry == 'registry.example/':
        assert result.status == 'needs_confirmation'
        assert resolution_can_commit(result)
        assert result.plan.recipe_revision == 2
        assert any(reason.code == 'version_unconfirmed' for reason in result.reasons)
        assert result.plan.roles['prefill'].artifact.platform is None
        return
    assert resolution_can_commit(result), result.reasons
    for role in ('prefill', 'decode'):
        resolved = result.plan.roles[role]
        assert resolved.backend_version == '0.34.0'
        assert resolved.image_source == 'deployment'
        assert resolved.artifact.platform == 'linux/amd64'
        assert resolved.artifact.manifest_digest is None
    assert result.plan.roles['router'].backend_version == '0.1.18'
    assert (
        result.plan.roles['router'].artifact.manifest_digest
        == NATIVE_VLLM_ROUTER_AMD64_MANIFEST
    )


@pytest.mark.asyncio
async def test_pd_resolution_reads_active_ota_catalog_without_workers(monkeypatch):
    from gpustack.schemas.pd_mode_resolution import PDDeploymentResolution
    from gpustack.schemas.runner_source import _parse_runner_json
    from gpustack.server import pd_mode_resolver

    session = object()
    digest = 'sha256:' + 'a' * 64
    overrides = _parse_runner_json(
        json.dumps(
            [
                {
                    'backend': 'cpu',
                    'service': 'vllm-router',
                    'service_version': '0.1.17',
                    'platform': 'linux/amd64',
                    'docker_image': 'vllm/vllm-router:v0.1.17',
                    'image_manifest_digest': digest,
                }
            ]
        )
    )
    read = AsyncMock(return_value=overrides)
    monkeypatch.setattr(pd_mode_resolver.RunnerOverrideEntry, 'all_by_fields', read)
    monkeypatch.setattr(
        pd_mode_resolver, '_visible_pd_backends', AsyncMock(return_value={})
    )

    def resolve(*args, role_catalog, **kwargs):
        [image] = role_catalog.images
        assert image.manifest_digest == digest
        return PDDeploymentResolution(status='mismatch')

    monkeypatch.setattr(pd_mode_resolver, 'resolve_pd_deployment', resolve)
    result = await pd_mode_resolver.load_pd_deployment_resolution(
        session, deployment(), owner_principal_id=12, cluster_id=None
    )
    assert result.plan is None
    read.assert_awaited_once_with(session, {'owner_principal_id': None})


@pytest.mark.asyncio
@pytest.mark.parametrize('narrow_router', [False, True])
async def test_standalone_router_without_engine_platform_uses_scoped_workers(
    monkeypatch, narrow_router
):
    from unittest.mock import AsyncMock

    from gpustack.server import pd_mode_resolver
    from gpustack.utils.pd_router_launch import LEGACY_NATIVE_VLLM_ROUTER_IMAGE

    draft = deployment(
        backend='vLLM Router', image_name=LEGACY_NATIVE_VLLM_ROUTER_IMAGE
    )
    if narrow_router:
        draft.roles[-1].worker_selector = {'platform': 'amd64'}
    workers = [
        SimpleNamespace(
            name=platform + '-worker',
            worker_version=pd_mode_resolver.__version__,
            labels={'platform': platform},
            status=SimpleNamespace(
                gpu_devices=[SimpleNamespace(vendor='NVIDIA')],
                kernel=SimpleNamespace(name='Linux', architecture=platform),
                pd_execution_versions=[1],
            ),
        )
        for platform in ['amd64', 'arm64']
    ]
    monkeypatch.setattr(
        pd_mode_resolver.Worker, 'all_by_fields', AsyncMock(return_value=workers)
    )
    monkeypatch.setattr(
        pd_mode_resolver.RunnerOverrideEntry,
        'all_by_fields',
        AsyncMock(return_value=[]),
    )
    monkeypatch.setattr(
        pd_mode_resolver, '_visible_pd_backends', AsyncMock(return_value={})
    )
    monkeypatch.setattr(
        pd_mode_resolver, 'active_role_images', AsyncMock(return_value=None)
    )
    monkeypatch.setattr(pd_mode_resolver, '_worker_runners', lambda *args: {})
    result = await pd_mode_resolver.load_pd_deployment_resolution(
        None, draft, owner_principal_id=12, cluster_id=1
    )
    assert result.plan
    assert result.plan.roles['prefill'].artifact.platform is None
    assert any(reason.code == 'version_unconfirmed' for reason in result.reasons)
    router = result.plan.roles['router']
    if narrow_router:
        assert router.artifact.platform == 'linux/amd64'
        assert router.bundle.version == '0.1.17'
    else:
        assert router.artifact.platform is None
        assert router.bundle is None


def test_motor_plan_resolves_independent_conductor_settings():
    from gpustack.schemas.models import RoleSpec
    from gpustack.server.pd_mode_resolver import resolve_pd_deployment

    draft = deployment(backend="MindIE-Motor")
    draft.image_name = None
    draft.backend_version = "0.30.0"
    draft.env = {"ENGINE_ONLY": "value"}
    draft.disaggregation = DisaggregationSpec(
        mode="vllm-ascend-mooncake", topology="pd", features=["kv_event_routing"]
    )
    draft.roles.append(
        RoleSpec(
            name="kv-conductor",
            image_name="example/conductor:2",
            run_command="/usr/local/bin/kv-conductor --handler motor",
            backend_parameters=["--maintenance-interval-secs 20"],
            env={"RUST_LOG": "debug"},
            resources={"cpu": 2, "memory": 768 << 20},
        )
    )
    result = resolve_pd_deployment(
        draft,
        {"ascend"},
        {},
        {"vLLM": [_ascend_030_runner(_ASCEND_030_MANIFEST)]},
    )
    assert result.plan, result.reasons
    role = result.plan.roles["kv-conductor"]
    assert role.backend == "Custom"
    assert role.backend_version is None
    assert role.image_source == "role"
    assert role.artifact.platform is None
    assert role.pull_reference == "example/conductor:2"
    assert role.entrypoint == [
        "/usr/local/bin/kv-conductor",
        "--handler",
        "motor",
    ]
    assert role.backend_parameters == ["--maintenance-interval-secs", "20"]
    assert role.env == {"RUST_LOG": "debug"}
    assert role.resources.cpu == 2
    assert role.resources.memory == 768 << 20


def test_motor_custom_version_inherits_image_for_kv_conductor():
    from gpustack.schemas.inference_backend import (
        KV_CONDUCTOR_TUNING,
        get_built_in_backend,
    )
    from gpustack.server.pd_mode_resolver import resolve_pd_deployment

    motor = next(
        row for row in get_built_in_backend() if row.backend_name == "MindIE-Motor"
    )
    motor.version_configs = VersionConfigDict(
        root={
            "3.3.0-custom": {
                "image_name": "example/custom-motor:3.3.0-custom",
            }
        }
    )
    draft = deployment(backend="MindIE-Motor", backend_version="3.3.0-custom")
    draft.image_name = None
    draft.backend_version = "0.30.0"
    draft.disaggregation = DisaggregationSpec(
        mode="vllm-ascend-mooncake", topology="pd", features=["kv_event_routing"]
    )
    result = resolve_pd_deployment(
        draft,
        {"ascend"},
        {"MindIE-Motor": motor},
        {"vLLM": [_ascend_030_runner(_ASCEND_030_MANIFEST)]},
    )
    assert result.plan, result.reasons
    router = result.plan.roles["router"]
    conductor = result.plan.roles["kv-conductor"]
    assert router.image_name == "example/custom-motor:3.3.0-custom"
    assert router.image_source == "backend_version"
    assert conductor.backend == "MindIE-Motor"
    assert conductor.backend_version == "3.3.0-custom"
    assert conductor.image_name == router.image_name
    assert conductor.image_source == "backend_version"
    assert conductor.artifact.image_name == router.artifact.image_name
    assert conductor.artifact.platform == router.artifact.platform
    assert conductor.artifact.manifest_digest == router.artifact.manifest_digest
    assert conductor.entrypoint == ["python3", "-m", "motor.kv_conductor"]
    assert conductor.health_check_path == "/health"
    assert {param.flag for param in conductor.common_parameters} == set(
        KV_CONDUCTOR_TUNING
    )
    for flag, value in KV_CONDUCTOR_TUNING.items():
        assert flag in conductor.backend_parameters
        assert value in conductor.backend_parameters


def test_motor_custom_router_image_inherits_for_kv_conductor():
    from gpustack.server.pd_mode_resolver import resolve_pd_deployment

    draft = deployment(backend="MindIE-Motor")
    draft.image_name = None
    draft.backend_version = "0.30.0"
    draft.roles[2].image_name = "example/custom-motor:dev"
    draft.disaggregation = DisaggregationSpec(
        mode="vllm-ascend-mooncake", topology="pd", features=["kv_event_routing"]
    )
    result = resolve_pd_deployment(
        draft,
        {"ascend"},
        {},
        {"vLLM": [_ascend_030_runner(_ASCEND_030_MANIFEST)]},
    )
    assert result.plan, result.reasons
    router = result.plan.roles["router"]
    conductor = result.plan.roles["kv-conductor"]
    assert conductor.image_name == router.image_name == "example/custom-motor:dev"
    assert conductor.image_source == router.image_source == "role"
    assert conductor.entrypoint == ["python3", "-m", "motor.kv_conductor"]
    assert conductor.health_check_path == "/health"


@pytest.mark.parametrize(
    ("role_kwargs", "expected_code"),
    [
        ({"backend": "KV Conductor"}, "conductor_backend_unsupported"),
        ({"backend": "vLLM"}, "conductor_backend_unsupported"),
        ({"backend": "Custom"}, "conductor_image_invalid"),
        ({"backend_version": "0.1.0"}, "conductor_version_unsupported"),
        (
            {"image_name": "example/conductor:1", "backend_version": "0.1.0"},
            "conductor_version_unsupported",
        ),
    ],
)
def test_conductor_rejects_standalone_backend_or_version(role_kwargs, expected_code):
    from gpustack.schemas.models import RoleSpec
    from gpustack.server.pd_conductor_resolution import configured_conductor_plan
    from gpustack.validation.pd.effective import PDRoleConflict

    role = RoleSpec(name="kv-conductor", **role_kwargs)
    with pytest.raises(PDRoleConflict) as conflict:
        configured_conductor_plan(deployment(), role)
    assert conflict.value.reason.code == expected_code


def test_raw_conductor_image_preserves_custom_override_without_inventing_platform():
    from gpustack.schemas.inference_backend import KV_CONDUCTOR_TUNING
    from gpustack.schemas.models import RoleSpec
    from gpustack.server.pd_conductor_resolution import configured_conductor_plan

    role = RoleSpec(
        name="kv-conductor",
        backend="Custom",
        image_name="example/conductor:override",
        backend_parameters=["--maintenance-interval-secs 21", "--custom-flag foo"],
    )

    plan = configured_conductor_plan(deployment(), role)

    assert plan.backend == "Custom"
    assert plan.backend_version is None
    assert plan.image_source == "role"
    assert plan.pull_reference == role.image_name
    assert plan.artifact.platform is None
    assert plan.entrypoint == ["python3", "-m", "motor.kv_conductor"]
    assert plan.health_check_path == "/health"
    assert "--custom-flag" in plan.backend_parameters
    assert "21" in plan.backend_parameters
    assert {param.flag for param in plan.common_parameters} == set(KV_CONDUCTOR_TUNING)


@pytest.mark.asyncio
async def test_automatic_conductor_uses_tuning_defaults_without_standalone_backend(
    monkeypatch,
):
    from gpustack.schemas.inference_backend import KV_CONDUCTOR_TUNING
    from gpustack.server import pd_mode_resolver
    from tests.pd_role_catalog import role_catalog

    draft = deployment(backend="MindIE-Motor")
    draft.image_name = None
    draft.backend_version = "0.30.0"
    draft.env = {"ENGINE_ONLY": "value"}
    draft.disaggregation = DisaggregationSpec(
        mode="vllm-ascend-mooncake", topology="pd", features=["kv_event_routing"]
    )
    worker = SimpleNamespace(
        name="ascend-worker",
        ip="10.20.30.1",
        labels={},
        worker_version=pd_mode_resolver.__version__,
        status=SimpleNamespace(
            gpu_devices=[SimpleNamespace(vendor="Ascend")],
            kernel=SimpleNamespace(name="Linux", architecture="aarch64"),
            pd_execution_versions=[1],
        ),
    )
    monkeypatch.setattr(
        pd_mode_resolver.Worker, "all_by_fields", AsyncMock(return_value=[worker])
    )
    monkeypatch.setattr(
        pd_mode_resolver.RunnerOverrideEntry,
        "all_by_fields",
        AsyncMock(return_value=[]),
    )
    queried_names = []

    async def _lookup(session, owner, names):
        queried_names.extend(names)
        return {}

    monkeypatch.setattr(pd_mode_resolver, "_visible_pd_backends", _lookup)
    monkeypatch.setattr(
        pd_mode_resolver, "active_role_images", AsyncMock(return_value=role_catalog())
    )
    monkeypatch.setattr(
        pd_mode_resolver,
        "_worker_runners",
        lambda *args: {"vLLM": [_ascend_030_runner(_ASCEND_030_MANIFEST)]},
    )
    monkeypatch.setattr(pd_mode_resolver, "_freeze_model_connector", AsyncMock())
    result = await pd_mode_resolver.load_pd_deployment_resolution(
        None, draft, owner_principal_id=12, cluster_id=1
    )

    assert result.plan, result.reasons
    assert "KV Conductor" not in queried_names
    role = result.plan.roles["kv-conductor"]
    assert role.backend == "MindIE-Motor"
    assert role.image_source == "role_catalog"
    assert role.env == {}
    assert {param.flag for param in role.common_parameters} == set(KV_CONDUCTOR_TUNING)
    for flag, value in KV_CONDUCTOR_TUNING.items():
        assert flag in role.backend_parameters
        assert value in role.backend_parameters


@pytest.mark.parametrize('router_version', ['0.1.18', '0.1.19'])
@pytest.mark.parametrize('legacy', [False, True])
def test_pack_catalog_router_uses_recipe_ports(router_version, legacy):
    from gpustack.schemas.role_images import RoleImageCatalog
    from gpustack.schemas.runner_source import _parse_runner_json, merged_runners
    from gpustack.server.pd_mode_resolver import resolve_pd_deployment
    from gpustack.server.pd_role_resolution import built_in_router_version_configs

    bundle = {
        'name': 'vllm-router',
        'version': router_version,
        'entrypoint': '/usr/local/bin/vllm-router',
    }
    if legacy:
        bundle.update(
            launch_mode='native_binary',
            cli_flags=[
                '--decode',
                '--enable-igw',
                '--epd-config',
                '--pd-kv-events',
                '--prefill',
            ],
            ports=[
                {'name': 'prometheus', 'count': 2, 'inject_to': 'args'},
                {'name': 'diagnostics', 'inject_to': 'env'},
            ],
        )
    engine = {
        'backend': 'cuda',
        'service': 'vllm',
        'service_version': '0.30.0',
        'platform': 'linux/amd64',
        'docker_image': 'example/runner:cuda13.0-vllm0.30.0',
        'image_manifest_digest': 'sha256:' + 'a' * 64,
        'image_index_digest': 'sha256:' + 'b' * 64,
        'dependencies': {'vllm-router-native': router_version, 'nixl-cu12': '1'},
        'bundles': [bundle],
    }
    [runner] = merged_runners(_parse_runner_json(json.dumps([engine]), strict=True))
    configs = built_in_router_version_configs('vLLM Router', [runner])
    assert configs[router_version].ports is None

    model = deployment(backend='vLLM Router', backend_version=router_version)
    model.image_name = None
    result = resolve_pd_deployment(
        model,
        {'nvidia'},
        {},
        {'vLLM': [runner]},
        role_catalog=RoleImageCatalog(schema_version=1, images=[]),
    )
    assert result.status == 'satisfied', result.reasons
    router = result.plan.roles['router']
    assert router.bundle.version == router_version
    assert router.image_name == engine['docker_image']
    assert [(port.name, port.count) for port in router.ports] == [('prometheus', 1)]
    if legacy:
        assert router.bundle.ports[0].count == 2

    engine['bundles'] = []
    [runner] = merged_runners(_parse_runner_json(json.dumps([engine]), strict=True))
    assert built_in_router_version_configs('vLLM Router', [runner]) == {}
    unverified = resolve_pd_deployment(
        model,
        {'nvidia'},
        {},
        {'vLLM': [runner]},
        role_catalog=RoleImageCatalog(schema_version=1, images=[]),
    )
    assert unverified.plan is None
    assert unverified.reasons[0].code == 'version_not_found'


def test_backend_default_prefers_the_standalone_router_catalog():
    from gpustack.server.pd_role_resolution import built_in_router_version_configs
    from tests.pd_role_catalog import role_catalog

    legacy = SimpleNamespace(
        backend='cuda', dependencies={'vllm-router-native': '0.1.17'}
    )
    configs = built_in_router_version_configs(
        'vLLM Router', [legacy], role_catalog=role_catalog()
    )

    assert list(configs) == ['0.1.18', '0.1.17']
    assert configs['0.1.17'].built_in_frameworks == ['cpu']


def test_embedded_router_versions_list_the_newest_first():
    from gpustack.server.pd_role_resolution import built_in_router_version_configs

    runners = [
        SimpleNamespace(backend=backend, dependencies={'vllm-router-native': version})
        for backend, version in (
            ('cuda', '0.1.17'),
            ('cann', '0.1.18'),
            ('cann', '0.1.17'),
        )
    ]
    configs = built_in_router_version_configs('vLLM Router', runners)

    assert list(configs) == ['0.1.18', '0.1.17']
    assert configs['0.1.17'].built_in_frameworks == ['cann', 'cuda']


@pytest.mark.parametrize(
    ('cpu_platform', 'router_version', 'expected_version', 'expected_source'),
    [
        ('linux/amd64', None, '0.1.18', 'role_catalog'),
        ('linux/arm64', None, '0.1.17', 'role_catalog'),
        ('linux/arm64', '0.1.18', '0.1.18', 'engine'),
    ],
)
def test_auto_router_prefers_standalone_platform_version(
    cpu_platform, router_version, expected_version, expected_source
):
    from gpustack.schemas.runner_source import (
        _parse_runner_json,
        merged_runners,
        role_images_from_runner_json,
    )
    from gpustack.server.pd_mode_resolver import resolve_pd_deployment

    executable = '/usr/local/bin/vllm-router'
    images = role_images_from_runner_json(
        json.dumps(
            [
                {
                    'backend': 'cpu',
                    'service': 'vllm-router',
                    'service_version': version,
                    'docker_image': f'vllm/vllm-router:v{version}',
                    'platform': platform,
                    'image_manifest_digest': 'sha256:' + digit * 64,
                }
                for platform, version, digit in (
                    ('linux/amd64', '0.1.18', 'c'),
                    ('linux/arm64', '0.1.17', 'd'),
                )
            ]
        )
    )
    row = {
        'backend': 'cuda',
        'service': 'vllm',
        'service_version': '0.30.0',
        'platform': cpu_platform,
        'docker_image': 'example/runner:cuda13.0-vllm0.30.0',
        'image_manifest_digest': 'sha256:' + 'a' * 64,
        'image_index_digest': 'sha256:' + 'b' * 64,
        'dependencies': {'vllm-router-native': '0.1.18', 'nixl-cu12': '1'},
        'bundles': [
            {'name': 'vllm-router', 'version': '0.1.18', 'entrypoint': executable}
        ],
    }
    [engine] = merged_runners(_parse_runner_json(json.dumps([row]), strict=True))
    model = deployment(backend='vLLM Router', backend_version=router_version)
    model.image_name = None
    result = resolve_pd_deployment(
        model,
        {'nvidia'},
        {},
        {'vLLM': [engine]},
        role_catalog=images,
        router_platforms={cpu_platform},
    )
    assert result.status == 'satisfied', result.reasons
    router = result.plan.roles['router']
    assert router.backend_version == expected_version
    assert router.image_source == expected_source
    assert router.artifact.platform == cpu_platform
    if expected_source == 'role_catalog':
        assert router.image_name == f'vllm/vllm-router:v{expected_version}'
        assert router.entrypoint == [executable]
        assert router.pull_reference.endswith(router.artifact.manifest_digest)
    else:
        assert router.image_name == row['docker_image']


@pytest.mark.parametrize(
    'invalid', ['manifest', 'index', 'platform', 'dependency', 'executable', 'prefix']
)
def test_compact_pack_router_requires_matching_artifact_evidence(invalid):
    from gpustack.schemas.role_images import RoleImageCatalog
    from gpustack.schemas.runner_source import _parse_runner_json, merged_runners
    from gpustack.server.pd_mode_resolver import resolve_pd_deployment
    from gpustack.server.pd_role_resolution import built_in_router_version_configs

    bundle = {
        'name': 'vllm-router',
        'version': '0.1.18',
        'entrypoint': '/usr/local/bin/vllm-router',
    }
    engine = {
        'backend': 'cuda',
        'service': 'vllm',
        'service_version': '0.30.0',
        'platform': 'linux/amd64',
        'docker_image': 'example/runner:cuda13.0-vllm0.30.0',
        'image_manifest_digest': 'sha256:' + 'a' * 64,
        'image_index_digest': 'sha256:' + 'b' * 64,
        'dependencies': {'vllm-router-native': '0.1.18'},
        'bundles': [bundle],
    }
    if invalid == 'manifest':
        engine['image_manifest_digest'] = 'not-a-digest'
    elif invalid == 'index':
        del engine['image_index_digest']
    elif invalid == 'platform':
        engine['platform'] = 'windows/amd64'
    elif invalid == 'dependency':
        engine['dependencies']['vllm-router-native'] = '0.1.19'
    elif invalid == 'executable':
        bundle['entrypoint'] = '/opt/bin/vllm-router'
    else:
        bundle['args'] = ['--custom-wrapper']

    [runner] = merged_runners(_parse_runner_json(json.dumps([engine]), strict=True))
    assert built_in_router_version_configs('vLLM Router', [runner]) == {}
    model = deployment(backend='vLLM Router', backend_version='0.1.18')
    model.image_name = None
    result = resolve_pd_deployment(
        model,
        {'nvidia'},
        {},
        {'vLLM': [runner]},
        role_catalog=RoleImageCatalog(schema_version=1, images=[]),
    )
    assert result.plan is None


@pytest.mark.parametrize('coordinator_supports_conductor', [None, False, True])
def test_motor_catalog_binds_distinct_cpu_manifests_for_verified_engine_variant(
    coordinator_supports_conductor,
):
    from gpustack.schemas.role_images import RoleImageCatalog
    from gpustack.server.pd_mode_resolver import resolve_pd_deployment

    images = [
        {
            'image': f'example/motor:3.3.0b1-vllm_ascend0.32.0rc1-{chip}-ubuntu22.04-py3.12',
            'platform': platform,
            'manifest_digest': 'sha256:' + marker * 64,
            'release': '3.3.0b1',
            'motor': {
                'engine': 'vllm-ascend',
                'engine_version': '0.32.0rc1',
                'chip': chip,
                'os': 'ubuntu22.04',
                'python': 'py3.12',
            },
            'compatibility': [
                {'engine': 'vllm-ascend', 'engine_versions': ['0.30.0'], 'chip': chip}
            ],
            'programs': [
                {
                    'name': 'MindIE-Motor',
                    'version': '3.3.0',
                    'entrypoint': ['python3', '-m', 'motor.coordinator.main'],
                    'ports': [
                        {'name': 'management', 'inject_to': 'files'},
                        {'name': 'prometheus', 'inject_to': 'files'},
                        {'name': f'diagnostics_{marker}', 'inject_to': 'files'},
                    ],
                },
                {
                    'name': 'KV Conductor',
                    'version': '0.1.0',
                    'entrypoint': ['python3', '-m', 'motor.kv_conductor'],
                    'capabilities': ['kv_index'],
                },
            ],
        }
        for platform, marker, chip in (
            ('linux/arm64', 'a', 'a2'),
            ('linux/arm64', 'b', 'a3'),
            ('linux/amd64', 'c', 'a2'),
        )
    ]
    if coordinator_supports_conductor is not None:
        for image in images:
            image['programs'][0]['capabilities'] = (
                ['conductor_query'] if coordinator_supports_conductor else []
            )
    draft = deployment(backend='MindIE-Motor')
    draft.image_name = None
    draft.backend_version = '0.30.0'
    draft.disaggregation = DisaggregationSpec(
        mode='vllm-ascend-mooncake', topology='pd', features=['kv_event_routing']
    )
    result = resolve_pd_deployment(
        draft,
        {'ascend'},
        {},
        {'vLLM': [_ascend_030_runner(_ASCEND_030_MANIFEST)]},
        role_catalog=RoleImageCatalog.model_validate(
            {'schema_version': 1, 'images': images}
        ),
        router_platforms={'linux/arm64'},
        conductor_platforms={'linux/amd64'},
    )
    if coordinator_supports_conductor is False:
        assert result.status == 'mismatch'
        assert result.plan is not None
        assert result.plan.recipe_revision == 1
        assert any('conductor_query' in reason.message for reason in result.reasons)
        return
    assert result.plan, result.reasons
    assert result.status == 'satisfied', result.reasons
    assert result.plan.roles['router'].image_source == 'role_catalog'
    assert (
        result.plan.roles['router'].pull_reference == 'example/motor@sha256:' + 'a' * 64
    )
    assert [port.name for port in result.plan.roles['router'].ports] == [
        'management',
        'prometheus',
    ]
    assert (
        result.plan.roles['kv-conductor'].pull_reference
        == 'example/motor@sha256:' + 'c' * 64
    )
    assert result.plan.roles['kv-conductor'].ports == []


def test_published_catalog_withdrawal_does_not_revive_old_motor_image():
    from gpustack.schemas.role_images import RoleImageCatalog
    from gpustack.server.pd_mode_resolver import resolve_pd_deployment

    draft = deployment(backend='MindIE-Motor')
    draft.image_name = None
    draft.backend_version = '0.30.0'
    draft.disaggregation = DisaggregationSpec(
        mode='vllm-ascend-mooncake', topology='pd'
    )
    result = resolve_pd_deployment(
        draft,
        {'ascend'},
        {},
        {'vLLM': [_ascend_030_runner(_ASCEND_030_MANIFEST)]},
        role_catalog=RoleImageCatalog(schema_version=1, images=[]),
        router_platforms={'linux/arm64'},
    )
    assert result.plan is None
    assert result.reasons[0].code == 'router_catalog_image_unavailable'


def test_stock_conductor_applies_role_overrides_without_engine_defaults():
    from gpustack.schemas.models import RoleSpec
    from gpustack.server.pd_conductor_resolution import configured_conductor_plan
    from tests.pd_role_catalog import role_catalog

    draft = deployment(backend="MindIE-Motor")
    draft.backend_parameters = ["--engine-only"]
    draft.env = {"ENGINE_ONLY": "value"}
    role = RoleSpec(
        name="kv-conductor",
        backend_parameters=["--maintenance-interval-secs=20", "--host {{worker_ip}}"],
        env={"RUST_LOG": "debug"},
        default_suppressions=RoleDefaultSuppressions(
            backend_parameters=["--offload-ttl-secs"]
        ),
    )

    [selection] = role_catalog().programs('KV Conductor')
    plan = configured_conductor_plan(draft, role, selection=selection)

    assert plan.entrypoint == ["python3", "-m", "motor.kv_conductor"]
    assert plan.resources.cpu == 1
    assert plan.resources.memory == 512 << 20
    assert plan.backend_parameters == [
        "--pending-ttl-secs",
        "60",
        "--content-ttl-secs",
        "300",
        "--maintenance-interval-secs=20",
    ]
    assert plan.parameter_sources["--maintenance-interval-secs"] == "role"
    assert plan.env == {"RUST_LOG": "debug"}


@pytest.mark.parametrize(
    "updates, reason",
    [
        ({"backend_parameters": ["-p80"]}, "conductor_binding_managed"),
        ({"run_command": "/opt/conductor -p80"}, "conductor_binding_managed"),
        ({"backend_parameters": ["--host 0.0.0.0"]}, "conductor_binding_managed"),
        ({"env": {"ASCEND_VISIBLE_DEVICES": "0"}}, "conductor_env_invalid"),
    ],
)
def test_custom_conductor_cannot_override_managed_resources(updates, reason):
    from gpustack.schemas.models import RoleSpec
    from gpustack.server.pd_conductor_resolution import configured_conductor_plan
    from gpustack.validation.pd.effective import PDRoleConflict

    role = RoleSpec(
        name="kv-conductor",
        backend="Custom",
        image_name="example/conductor:1",
        **updates,
    )
    with pytest.raises(PDRoleConflict) as conflict:
        configured_conductor_plan(deployment(), role)
    assert conflict.value.reason.code == reason


@pytest.mark.parametrize('configured', [True, False])
def test_conductor_preview_needs_eligible_cpu_worker(configured):
    from gpustack.schemas.models import RoleSpec
    from gpustack.schemas.workers import PD_CONFIGURED_KV_CONDUCTOR
    from gpustack.server import pd_mode_resolver
    from tests.pd_role_catalog import role_catalog

    draft = deployment(backend="MindIE-Motor")
    draft.image_name = None
    draft.backend_version = "0.30.0"
    draft.worker_selector = {"pool": "engines"}
    draft.disaggregation = DisaggregationSpec(
        mode="vllm-ascend-mooncake", topology="pd", features=["kv_event_routing"]
    )
    if configured:
        draft.roles.append(
            RoleSpec(name="kv-conductor", worker_selector={"pool": "cpu"})
        )
    result = pd_mode_resolver.resolve_pd_deployment(
        draft,
        {"ascend"},
        {},
        {"vLLM": [_ascend_030_runner(_ASCEND_030_MANIFEST)]},
        role_catalog=role_catalog(),
    )
    assert result.status == "satisfied", result.reasons
    workers = [
        SimpleNamespace(
            name=pool,
            ip=f"10.20.30.{index}" if configured else "127.0.0.1",
            labels={"pool": pool},
            worker_version=pd_mode_resolver.__version__,
            status=SimpleNamespace(
                kernel=SimpleNamespace(name="Linux", architecture="aarch64"),
                gpu_devices=(
                    [SimpleNamespace(vendor="ascend")] if pool == "engines" else []
                ),
                pd_execution_versions=[1],
                pd_execution_features=[],
            ),
        )
        for index, pool in enumerate(("engines", "cpu"), 1)
    ]

    unmet = result.model_copy(deep=True)
    pd_mode_resolver._check_execution_workers(draft, unmet, workers)
    assert [(r.role, r.code) for r in unmet.reasons] == [
        ('kv-conductor', 'worker_unconfirmed')
    ]

    workers[1].status.pd_execution_features = [PD_CONFIGURED_KV_CONDUCTOR]
    workers[1].ip = "10.20.30.2"
    pd_mode_resolver._check_execution_workers(draft, result, workers)
    assert result.status == "satisfied", result.reasons


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "distributed_patch,expected_distributed",
    [({}, False), ({"distributed_inference_across_workers": None}, True)],
)
async def test_sparse_preview_to_commit_preserves_omitted_distributed_inference_flag(
    config, monkeypatch, distributed_patch, expected_distributed
):
    from gpustack.api.tenant import TenantContext
    from gpustack.routes import models, pd_modes
    from gpustack.schemas.models import Model, ModelUpdate, PDCommitContext
    from gpustack.schemas.pd_mode_resolution import PDDeploymentResolveRequest
    from gpustack.schemas.principals import OrgRole, Principal, PrincipalType
    from gpustack.server import pd_plan_commit
    from gpustack.server.pd_mode_resolver import resolve_pd_deployment
    from tests.pd_role_catalog import role_catalog

    draft = {
        "name": "qwen-sparse",
        "source": "local_path",
        "local_path": "/model",
        "replicas": 0,
        "backend": "vLLM",
        "backend_version": "0.30.0",
        "disaggregation": {
            "mode": "vllm-ascend-mooncake",
            "topology": "pd",
            "features": ["kv_event_routing"],
        },
        "roles": [
            {"name": "prefill"},
            {"name": "decode"},
            {"name": "router", "backend": "MindIE-Motor"},
        ],
        **distributed_patch,
    }
    stored = Model.model_validate(
        {
            **draft,
            "id": 11,
            "cluster_id": 3,
            "owner_principal_id": 12,
            "distributed_inference_across_workers": False,
        }
    )
    cluster = SimpleNamespace(id=3, owner_principal_id=12, deleted_at=None)
    ctx = TenantContext(
        user=Principal(id=22, kind=PrincipalType.USER),
        is_platform_admin=False,
        current_principal_id=12,
        org_role=OrgRole.OWNER,
    )
    engine = SimpleNamespace(
        backend="cann",
        backend_variant="910b",
        service_version="0.30.0",
        platform="linux/arm64",
        docker_image="example/runner:cann-vllm0.30.0",
        image_manifest_digest="sha256:" + "b" * 64,
        dependencies={"mooncake-transfer-engine": "0.3.11.post1"},
    )
    seen_distributed = []

    async def resolve(_session, spec, *, owner_principal_id, cluster_id):
        assert (owner_principal_id, cluster_id) == (12, 3)
        seen_distributed.append(spec.distributed_inference_across_workers)
        return resolve_pd_deployment(
            spec, {"ascend"}, {}, {"vLLM": [engine]}, role_catalog=role_catalog()
        )

    monkeypatch.setattr(Model, "one_by_id", AsyncMock(return_value=stored))
    monkeypatch.setattr(pd_modes.Cluster, "one_by_id", AsyncMock(return_value=cluster))
    monkeypatch.setattr(pd_modes, "load_pd_deployment_resolution", resolve)
    monkeypatch.setattr(pd_plan_commit, "load_pd_deployment_resolution", resolve)
    context = PDCommitContext(expected_saved_revision=1)
    monkeypatch.setattr(pd_modes, "pd_commit_context", AsyncMock(return_value=context))
    monkeypatch.setattr(models, "pd_commit_context", AsyncMock(return_value=context))

    request = PDDeploymentResolveRequest.model_validate(
        {"model_id": 11, "deployment": draft}
    )
    if not distributed_patch:
        assert (
            "distributed_inference_across_workers"
            not in request.deployment.model_fields_set
        )
        assert request.deployment.distributed_inference_across_workers is None

    preview = await pd_modes.resolve_pd_deployment(None, ctx, request)
    assert preview.status == "satisfied", preview.reasons
    assert preview.preview_token

    update = ModelUpdate.model_validate(
        {
            **draft,
            "pd_plan_commit": {
                **preview.commit_context.model_dump(),
                "preview_token": preview.preview_token,
            },
        }
    )
    plan = await models._confirm_pd_model_update(None, ctx, stored, update)
    assert plan.router == "MindIE-Motor"
    assert seen_distributed == [expected_distributed, expected_distributed]


def test_custom_image_falls_back_to_latest_active_revision_and_can_commit():
    from gpustack.server.pd_mode_resolver import (
        resolution_can_commit,
        resolve_pd_deployment,
    )

    draft = deployment()
    draft.image_name = "registry.example/custom-vllm:dev"

    result = resolve_pd_deployment(draft, {"nvidia"}, {}, {})
    assert result.status == "needs_confirmation", result.reasons
    assert result.plan is not None
    assert result.plan.recipe_revision == 2
    assert resolution_can_commit(result)
    version_reasons = [r for r in result.reasons if r.code == "version_unconfirmed"]
    assert version_reasons
    for reason in version_reasons:
        assert "revision" not in reason.message.lower()


def test_version_above_closed_upper_bound_falls_back_to_latest_active_revision():
    from gpustack.schemas.models import ModelSpecBase
    from gpustack.server.pd_mode_catalog import load_pd_mode_catalog
    from gpustack.server.pd_mode_resolver import (
        resolution_can_commit,
        resolve_pd_deployment,
    )

    # sgl-router 0.2.0 against a closed "0.1.0" router requirement falls back with version_unverified_range.
    closed_sglang_catalog = load_pd_mode_catalog().model_copy(deep=True)
    sglang_recipe = next(
        recipe
        for recipe in closed_sglang_catalog.recipes["sglang-mooncake"]
        if recipe.topology == "pd" and recipe.router == "sgl-router"
    )
    for rev in sglang_recipe.revisions:
        rev.requires["router"] = "0.1.0"
    sglang_draft = ModelSpecBase.model_validate(
        {
            "name": "sglang-newer",
            "source": "local_path",
            "local_path": "/model",
            "backend": "SGLang",
            "backend_version": "0.5.24",
            "disaggregation": {"mode": "sglang-mooncake", "topology": "pd"},
            "roles": [
                {"name": "prefill"},
                {"name": "decode"},
                {"name": "router", "backend": "sgl-router"},
            ],
        }
    )
    runner = SimpleNamespace(
        service_version="0.5.24",
        platform="linux/amd64",
        docker_image="example/sglang:0.5.24",
        image_manifest_digest="sha256:" + "b" * 64,
        dependencies={"mooncake-transfer-engine": "1.0.0", "sgl-router": "0.2.0"},
        bundles=[
            {
                "name": "sgl-router",
                "version": "0.2.0",
                "entrypoint": "/usr/local/bin/sgl-router",
                "launch_mode": "native_binary",
                "args": [],
                "cli_flags": [
                    "--host",
                    "--port",
                    "--model-id",
                    "--no-tokenizer",
                    "--worker-urls",
                ],
            }
        ],
    )
    result = resolve_pd_deployment(
        sglang_draft,
        {"nvidia"},
        {},
        {"SGLang": [runner]},
        catalog=closed_sglang_catalog,
    )
    assert result.status == "needs_confirmation", result.reasons
    assert result.plan is not None
    assert result.plan.recipe_revision == 2
    assert resolution_can_commit(result)
    upper_reasons = [r for r in result.reasons if r.code == "version_unverified_range"]
    assert upper_reasons
    for reason in upper_reasons:
        assert "revision" not in reason.message.lower()

    # Multi-revision closed range: version exceeding upper bound selects latest active revision.
    catalog = load_pd_mode_catalog().model_copy(deep=True)
    vllm_recipe = next(
        recipe
        for recipe in catalog.recipes["vllm-nixl"]
        if recipe.topology == "pd" and recipe.router == "vLLM Router"
    )
    vllm_recipe.revisions[0].requires = {"prefill": "0.30.0", "decode": "0.30.0"}
    vllm_recipe.revisions[1].requires = {
        "prefill": ">=0.30.0,<=0.32.0",
        "decode": ">=0.30.0,<=0.32.0",
    }
    vllm_draft = deployment()
    vllm_draft.image_name = None
    vllm_draft.backend_version = "0.33.0"
    vllm_runner = SimpleNamespace(
        service_version="0.33.0",
        docker_image="example/vllm:0.33.0",
        platform="linux/amd64",
        image_manifest_digest="sha256:" + "c" * 64,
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
    multi = resolve_pd_deployment(
        vllm_draft, {"nvidia"}, {}, {"vLLM": [vllm_runner]}, catalog=catalog
    )
    assert multi.status == "needs_confirmation", multi.reasons
    assert multi.plan is not None
    assert multi.plan.recipe_revision == 2
    assert resolution_can_commit(multi)
    assert any(r.code == "version_unverified_range" for r in multi.reasons)


def test_version_below_lower_bound_and_missing_connector_fall_back_to_lowest_revision():
    from gpustack.server.pd_mode_resolver import (
        resolution_can_commit,
        resolve_pd_deployment,
    )

    draft = deployment()
    draft.image_name = None
    draft.backend_version = "0.25.0"
    old_runner = SimpleNamespace(
        service_version="0.25.0",
        docker_image="example/vllm:0.25.0",
        platform="linux/amd64",
        image_manifest_digest="sha256:" + "d" * 64,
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
    result = resolve_pd_deployment(draft, {"nvidia"}, {}, {"vLLM": [old_runner]})
    assert result.status == "mismatch"
    assert result.plan is not None
    # Both Rev 2 (>=0.30.0) and Rev 1 (>=0.27.1) fail lower bound -> pick lowest threshold (Rev 1).
    assert result.plan.recipe_revision == 1
    assert resolution_can_commit(result)
    assert any(r.code == "version_mismatch" for r in result.reasons)

    # Connector dependency missing also yields a runnable plan with mismatch + can_commit=True.
    draft.backend_version = "0.33.0"
    missing_dep_runner = SimpleNamespace(
        service_version="0.33.0",
        docker_image="example/vllm:0.33.0",
        platform="linux/amd64",
        image_manifest_digest="sha256:" + "e" * 64,
        dependencies={"vllm-router": "0.1.17"},
        dependency_probe={
            "schema_version": 1,
            "status": "complete",
            "checked": ["nixl", "nixl-cu12", "nixl-cu13"],
            "image_manifest_digest": "sha256:" + "e" * 64,
            "platform": "linux/amd64",
            "mapping_digest": "fixture",
            "source_revision": "fixture",
        },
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
    dep_result = resolve_pd_deployment(
        draft, {"nvidia"}, {}, {"vLLM": [missing_dep_runner]}
    )
    assert dep_result.status == "mismatch"
    assert dep_result.plan is not None
    assert dep_result.plan.recipe_revision == 1
    assert resolution_can_commit(dep_result)
    assert any(r.code == "connector_dependency_missing" for r in dep_result.reasons)


def test_physical_impossibility_blocks_commit_with_no_plan():
    from gpustack.schemas.role_images import RoleImageCatalog
    from gpustack.server.pd_mode_resolver import (
        resolution_can_commit,
        resolve_pd_deployment,
    )

    # No engine runner and no custom image -> artifact is None -> plan=None, can_commit=False.
    no_engine = deployment()
    no_engine.image_name = None
    result = resolve_pd_deployment(no_engine, {"nvidia"}, {}, {})
    assert result.plan is None
    assert result.status == "mismatch"
    assert not resolution_can_commit(result)
    assert any(r.code == "image_unresolved" for r in result.reasons)

    # MindIE-Motor without any compatible published image and no custom image -> plan=None.
    motor_draft = deployment(backend="MindIE-Motor")
    motor_draft.image_name = None
    motor_draft.backend_version = "0.30.0"
    motor_draft.disaggregation = DisaggregationSpec(
        mode="vllm-ascend-mooncake", topology="pd"
    )
    motor_result = resolve_pd_deployment(
        motor_draft,
        {"ascend"},
        {},
        {"vLLM": [_ascend_030_runner(_ASCEND_030_MANIFEST)]},
        role_catalog=RoleImageCatalog(schema_version=1, images=[]),
        router_platforms={"linux/arm64"},
    )
    assert motor_result.plan is None
    assert motor_result.status == "mismatch"
    assert not resolution_can_commit(motor_result)
    assert motor_result.reasons[0].code == "router_catalog_image_unavailable"


def test_motor_custom_version_applies_nested_kv_conductor_overrides():
    from gpustack.schemas.inference_backend import get_built_in_backend
    from gpustack.schemas.models import RoleSpec
    from gpustack.server.pd_mode_resolver import resolve_pd_deployment

    motor = next(
        row for row in get_built_in_backend() if row.backend_name == "MindIE-Motor"
    )
    motor.version_configs = VersionConfigDict(
        root={
            "3.3.0-custom": {
                "image_name": "example/custom-motor:3.3.0-custom",
                "kv_conductor": {
                    "image_name": "example/custom-conductor:0.2.0",
                    "entrypoint": "python3 -m custom.kv_conductor",
                    "default_backend_param": [
                        "--pending-ttl-secs 90",
                        "--stale-ttl-secs 300",
                    ],
                    "env": {
                        "CONDUCTOR_MODE": "custom",
                        "SHARED_KEY": "from_version",
                    },
                },
            },
            "3.3.1-custom": {
                "image_name": "example/custom-motor:3.3.1-custom",
                "kv_conductor": {
                    "default_backend_param": ["--pending-ttl-secs 75"],
                    "env": {"CONDUCTOR_MODE": "inherited-image"},
                },
            },
        }
    )

    # 1. Explicit kv_conductor overrides apply and role overrides take precedence.
    draft = deployment(backend="MindIE-Motor", backend_version="3.3.0-custom")
    draft.image_name = None
    draft.backend_version = "0.30.0"
    draft.env = {"ENGINE_ONLY": "ignored"}
    draft.disaggregation = DisaggregationSpec(
        mode="vllm-ascend-mooncake", topology="pd", features=["kv_event_routing"]
    )
    draft.roles.append(
        RoleSpec(
            name="kv-conductor",
            backend_parameters=["--pending-ttl-secs 45"],
            env={"SHARED_KEY": "from_role"},
        )
    )
    result = resolve_pd_deployment(
        draft,
        {"ascend"},
        {"MindIE-Motor": motor},
        {"vLLM": [_ascend_030_runner(_ASCEND_030_MANIFEST)]},
    )
    assert result.plan, result.reasons
    conductor = result.plan.roles["kv-conductor"]
    assert conductor.backend == "MindIE-Motor"
    assert conductor.backend_version == "3.3.0-custom"
    assert conductor.image_name == "example/custom-conductor:0.2.0"
    assert conductor.image_source == "backend_version"
    assert conductor.entrypoint == ["python3", "-m", "custom.kv_conductor"]
    assert conductor.command_source == "backend_version"
    assert conductor.backend_parameters == [
        "--stale-ttl-secs",
        "300",
        "--pending-ttl-secs",
        "45",
    ]
    assert conductor.parameter_sources["--stale-ttl-secs"] == "backend_version"
    assert conductor.parameter_sources["--pending-ttl-secs"] == "role"
    assert conductor.env == {
        "CONDUCTOR_MODE": "custom",
        "SHARED_KEY": "from_role",
    }
    assert conductor.env_sources["CONDUCTOR_MODE"] == "backend_version"
    assert conductor.env_sources["SHARED_KEY"] == "role"

    # 2. Without kv_conductor.image_name, conductor inherits MindIE-Motor version's image.
    draft_inherit = deployment(backend="MindIE-Motor", backend_version="3.3.1-custom")
    draft_inherit.image_name = None
    draft_inherit.backend_version = "0.30.0"
    draft_inherit.disaggregation = DisaggregationSpec(
        mode="vllm-ascend-mooncake", topology="pd", features=["kv_event_routing"]
    )
    res_inherit = resolve_pd_deployment(
        draft_inherit,
        {"ascend"},
        {"MindIE-Motor": motor},
        {"vLLM": [_ascend_030_runner(_ASCEND_030_MANIFEST)]},
    )
    assert res_inherit.plan, res_inherit.reasons
    conductor_inherit = res_inherit.plan.roles["kv-conductor"]
    assert conductor_inherit.image_name == "example/custom-motor:3.3.1-custom"
    assert conductor_inherit.image_source == "backend_version"
    assert conductor_inherit.entrypoint == ["python3", "-m", "motor.kv_conductor"]
    assert conductor_inherit.backend_parameters == ["--pending-ttl-secs", "75"]
    assert conductor_inherit.env == {"CONDUCTOR_MODE": "inherited-image"}


def test_available_features_reflects_actual_catalog_and_router_support():
    from gpustack.schemas.role_images import RoleImageCatalog
    from gpustack.server.pd_mode_resolver import resolve_pd_deployment

    # vllm-nixl with no published vLLM Router 0.1.18 image cannot enable kv_event_routing.
    empty_catalog = RoleImageCatalog(schema_version=1, images=[])
    nixl_draft = deployment()
    nixl_draft.image_name = None
    nixl_draft.backend_version = "0.32.0"
    nixl_res = resolve_pd_deployment(
        nixl_draft,
        {"nvidia"},
        {},
        {
            "vLLM": [
                SimpleNamespace(
                    backend="cuda",
                    backend_version="12.8",
                    service="vllm",
                    service_version="0.32.0",
                    platform="linux/amd64",
                    docker_image="gpustack/runner:cuda12.8-vllm0.32.0",
                    deprecated=False,
                    dependencies={"vllm-router": "0.1.17"},
                    bundles=None,
                    image_manifest_digest="sha256:" + "a" * 64,
                    image_index_digest=None,
                )
            ]
        },
        role_catalog=empty_catalog,
        router_platforms={"linux/amd64"},
    )
    assert nixl_res.plan is not None
    assert nixl_res.available_features == []

    # Ascend Mooncake with verified 0.30.0 runner + MindIE-Motor catalog supports kv_event_routing.
    ascend_draft = deployment()
    ascend_draft.image_name = None
    ascend_draft.backend_version = "0.30.0"
    ascend_draft.disaggregation = DisaggregationSpec(
        mode="vllm-ascend-mooncake", topology="pd"
    )
    ascend_res = resolve_pd_deployment(
        ascend_draft,
        {"ascend"},
        {},
        {"vLLM": [_ascend_030_runner(_ASCEND_030_MANIFEST)]},
        router_platforms={"linux/arm64"},
        conductor_platforms={"linux/arm64"},
    )
    assert ascend_res.plan is not None
    assert ascend_res.available_features == ["kv_event_routing"]


def test_preview_token_requires_explicit_resolution_without_global_fallback(
    config, monkeypatch
):
    from gpustack.server import pd_mode_resolver as resolver

    assert not hasattr(resolver, "_PLAN_RESOLUTIONS")
    monkeypatch.setattr(resolver.time, "time", lambda: 1000)
    model = deployment()
    resolved = resolver.resolve_pd_deployment(model, {"nvidia"}, {}, {})
    plan = resolved.plan

    with pytest.raises(TypeError):
        resolver.prepare_pd_preview_token(
            model, plan, owner_principal_id=1, cluster_id=2
        )
    with pytest.raises(ValueError, match="resolution is required"):
        resolver.prepare_pd_preview_token(
            model, plan, owner_principal_id=1, cluster_id=2, resolution=None
        )
    token = resolver.prepare_pd_preview_token(
        model, plan, owner_principal_id=1, cluster_id=2, resolution=resolved
    )
    with pytest.raises(ValueError, match="resolution is required"):
        resolver.verify_pd_preview_token(
            token, model, plan, owner_principal_id=1, cluster_id=2, resolution=None
        )


@pytest.mark.asyncio
async def test_load_pd_deployment_resolution_handles_invalid_conductor_selector(
    monkeypatch,
):
    from gpustack.schemas.models import RoleSpec
    from gpustack.server import pd_mode_resolver as resolver

    draft = deployment()
    draft.roles.append(RoleSpec(name="kv-conductor", replicas=1))
    monkeypatch.setattr(resolver.Worker, "all_by_fields", AsyncMock(return_value=[]))
    monkeypatch.setattr(resolver, "_visible_pd_backends", AsyncMock(return_value={}))
    monkeypatch.setattr(
        resolver.RunnerOverrideEntry, "all_by_fields", AsyncMock(return_value=[])
    )
    monkeypatch.setattr(
        resolver,
        "active_role_images",
        AsyncMock(return_value=SimpleNamespace(images=[])),
    )

    real_workers_for_role = resolver._workers_for_role

    def fail_on_conductor(model_spec, role, workers):
        if role.name == "kv-conductor":
            raise ValueError("Invalid GPU selector on kv-conductor")
        return real_workers_for_role(model_spec, role, workers)

    monkeypatch.setattr(resolver, "_workers_for_role", fail_on_conductor)

    result = await resolver.load_pd_deployment_resolution(
        None, draft, owner_principal_id=1, cluster_id=2
    )
    assert result.plan is None
    assert result.status == "mismatch"
    assert result.reasons[0].code == "invalid_gpu_selector"
    assert "kv-conductor" in result.reasons[0].message
