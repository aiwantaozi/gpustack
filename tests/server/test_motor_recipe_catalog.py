import json
from types import SimpleNamespace

import pytest

from gpustack.schemas.models import ModelCreate
from gpustack.schemas.motor_artifacts import MotorCompatibility
from gpustack.schemas.runner_source import role_images_from_runner_json
from gpustack.server.pd_mode_catalog import (
    PDModeCatalogError,
    load_pd_mode_catalog,
    pd_catalog_lock,
    validate_pd_catalog_lock,
)
from gpustack.server.pd_mode_resolver import (
    resolution_can_commit,
    resolve_pd_deployment,
)
from tests.pd_role_catalog import role_catalog


def _resolve_motor(
    catalog,
    *,
    version='0.30.0',
    measured_version=None,
    recipe_revision=None,
    engine_manifest_digest='sha256:' + '0' * 64,
    conductor=None,
    coordinator_version=None,
    conductor_platforms=('linux/arm64',),
):
    model = ModelCreate.model_validate(
        {
            'name': 'example',
            'source': 'local_path',
            'local_path': '/model',
            'backend': 'vLLM',
            'backend_version': version,
            'disaggregation': {
                'mode': 'vllm-ascend-mooncake',
                'recipe_revision': recipe_revision,
                'features': ['kv_event_routing'],
            },
            'roles': [
                {'name': 'prefill'},
                {'name': 'decode'},
                {
                    'name': 'router',
                    'backend': 'MindIE-Motor',
                    'backend_version': coordinator_version,
                },
                *([conductor] if conductor else []),
            ],
        }
    )
    runner = SimpleNamespace(
        backend='cann',
        backend_variant='910b',
        service_version=version,
        docker_image='example/ascend-engine',
        platform='linux/arm64',
        image_manifest_digest=engine_manifest_digest,
        dependencies={
            'mooncake-transfer-engine': '1',
            'vllm-ascend': measured_version or version,
        },
        bundles=[],
    )
    return resolve_pd_deployment(
        model,
        {'ascend'},
        {},
        {'vLLM': [runner]},
        role_catalog=catalog,
        router_platforms={'linux/arm64'},
        conductor_platforms=set(conductor_platforms),
    )


@pytest.mark.parametrize(
    'case', ['covered', 'variant', 'engine', 'measured_prerelease', 'legacy_override']
)
def test_compact_motor_catalog_uses_verified_recipe_coverage(case):
    [image] = [entry for entry in role_catalog().images if entry.motor]
    variant = image.motor.model_dump()
    if case == 'variant':
        variant['os'] = 'openeuler24.03'
    version = '0.32.0' if case in ('engine', 'legacy_override') else '0.30.0'
    role_image = {
        'motor': variant,
        'programs': [
            program.model_dump(include={'name', 'version', 'entrypoint'})
            for program in image.programs
        ],
    }
    if case == 'legacy_override':
        role_image['compatibility'] = [
            {'engine': 'vllm-ascend', 'engine_versions': [version], 'chip': 'a2'}
        ]
    catalog = role_images_from_runner_json(
        json.dumps(
            [
                {
                    'backend': 'cpu',
                    'backend_variant': 'vllm_ascend0.32.0rc1-a2-ubuntu22.04-py3.12',
                    'service': 'mindie-motor',
                    'service_version': image.release,
                    'platform': image.platform,
                    'docker_image': image.image,
                    'image_manifest_digest': image.manifest_digest,
                    'image_index_digest': image.index_digest,
                    'role_image': role_image,
                }
            ]
        ),
        authoritative=True,
    )
    result = _resolve_motor(
        catalog,
        version=version,
        measured_version='0.30.0rc1' if case == 'measured_prerelease' else None,
        recipe_revision=1,
    )
    if case == 'covered':
        assert result.status == 'satisfied', result.reasons
        assert result.plan.recipe_revision == 1
        router = result.plan.roles['router']
        assert router.artifact.manifest_digest == image.manifest_digest
        assert {port.name for port in router.ports} == {'management', 'prometheus'}
        conductor = result.plan.roles['kv-conductor']
        assert conductor.artifact.manifest_digest == image.manifest_digest
        assert conductor.health_check_path == '/health'
        assert 'kv_index' in conductor.capabilities
        assert not catalog.images[0].compatibility
    else:
        assert result.plan is None
        assert any(
            reason.code == 'router_catalog_image_unavailable'
            for reason in result.reasons
        )


@pytest.mark.parametrize(
    'service_version,measured_version,recipe_revision,has_digest,expected',
    [
        ('0.30.0', '0.30.0', 2, True, None),
        ('0.32.0', '0.32.0rc1', None, True, None),
        ('0.29.0', '0.29.0', 2, True, 'version_mismatch'),
        ('0.30.0', '0.30.0rc1', 2, True, 'router_catalog_image_unavailable'),
        ('0.32.0', '0.32.0rc1', 2, False, 'image_identity_unconfirmed'),
        ('0.32.0', '0.32.0rc1', None, False, 'image_identity_unconfirmed'),
    ],
)
def test_motor_kv_events_resolves_supported_engine_range(
    service_version, measured_version, recipe_revision, has_digest, expected
):
    result = _resolve_motor(
        role_catalog(),
        version=service_version,
        measured_version=measured_version,
        recipe_revision=recipe_revision,
        engine_manifest_digest=('sha256:' + '0' * 64) if has_digest else None,
    )
    if expected == 'image_identity_unconfirmed':
        assert result.status == 'needs_confirmation', result.reasons
        assert result.plan is not None
        assert resolution_can_commit(result)
        assert result.plan.recipe_revision == 2
        assert {reason.code for reason in result.reasons} == {
            'image_identity_unconfirmed'
        }
        assert {reason.role for reason in result.reasons} == {'prefill', 'decode'}
        return
    if expected is not None:
        assert result.status == 'mismatch'
        assert result.plan is None
        assert any(reason.code == expected for reason in result.reasons)
        return
    assert result.status == 'satisfied', result.reasons
    assert result.plan.recipe_revision == 2
    assert result.plan.roles['prefill'].backend_version == service_version
    assert result.plan.roles['kv-conductor'].backend_version == '0.1.0'


def test_motor_image_coverage_rejects_invalid_version_ranges():
    with pytest.raises(ValueError, match='invalid Motor engine version range'):
        MotorCompatibility(engine='vllm-ascend', engine_versions=['>='], chip='a2')


@pytest.mark.parametrize(
    ('case', 'expected_router_release'),
    [
        ('same_conductor_version', '3.4.0'),
        ('older_conductor_version', '3.4.0'),
        ('coordinator_only', '3.3.0b1'),
        ('different_variant', '3.3.0b1'),
        ('explicit_unpaired_coordinator', None),
        ('split_platforms', '3.4.0'),
        ('explicit_conductor_version', 'rejected'),
    ],
)
def test_ota_motor_variants_keep_catalog_companions_paired(
    case, expected_router_release
):
    catalog = role_catalog()
    [previous] = [image for image in catalog.images if image.motor]
    [router, conductor] = previous.programs
    old_conductor_version = '0.2.0' if case == 'older_conductor_version' else '0.1.0'
    previous = previous.model_copy(
        update={
            'programs': [
                router,
                conductor.model_copy(update={'version': old_conductor_version}),
            ],
        }
    )
    verified = MotorCompatibility(
        engine='vllm-ascend', engine_versions=['0.30.0'], chip='a2'
    )
    new_conductor_version = '0.2.0' if case == 'explicit_conductor_version' else '0.1.0'
    new_router = router.model_copy(update={'version': '3.4.0'})
    new_conductor = conductor.model_copy(update={'version': new_conductor_version})
    new_image = previous.model_copy(
        update={
            'image': f"example/motor:3.4.0-{previous.motor.os}",
            'manifest_digest': 'sha256:' + 'b' * 64,
            'release': '3.4.0',
            'compatibility': [verified],
            'programs': (
                [new_router]
                if case
                in (
                    'coordinator_only',
                    'different_variant',
                    'explicit_unpaired_coordinator',
                    'split_platforms',
                )
                else [new_router, new_conductor]
            ),
        }
    )
    images = [previous, new_image]
    platforms = ('linux/arm64',)
    if case == 'split_platforms':
        platforms = ('linux/amd64',)
        images.append(
            new_image.model_copy(
                update={
                    'platform': 'linux/amd64',
                    'manifest_digest': 'sha256:' + 'c' * 64,
                    'programs': [new_conductor],
                }
            )
        )
    if case == 'different_variant':
        images.append(
            new_image.model_copy(
                update={
                    'image': 'example/motor:3.4.0-openeuler24.03',
                    'motor': new_image.motor.model_copy(
                        update={'os': 'openeuler24.03'}
                    ),
                    'manifest_digest': 'sha256:' + 'c' * 64,
                    'programs': [new_conductor],
                }
            )
        )
    conductor_role = (
        {'name': 'kv-conductor', 'backend_version': '0.1.0'}
        if case == 'explicit_conductor_version'
        else None
    )

    result = _resolve_motor(
        catalog.model_copy(update={'images': images}),
        conductor_platforms=platforms,
        conductor=conductor_role,
        coordinator_version=(
            '3.4.0' if case == 'explicit_unpaired_coordinator' else None
        ),
    )

    if expected_router_release is None:
        assert result.plan is None
        assert result.reasons[0].code == 'conductor_catalog_image_unavailable'
        return
    if expected_router_release == 'rejected':
        assert result.plan is None
        assert result.reasons[0].code == 'invalid_roles'
        assert 'cannot set backend_version' in result.reasons[0].message
        return
    assert result.plan is not None, result.reasons
    picked_router = result.plan.roles['router'].artifact
    picked_conductor = result.plan.roles['kv-conductor']
    expected_router = (
        previous if expected_router_release == previous.release else new_image
    )
    expected_conductor = {
        'split_platforms': images[-1],
        'coordinator_only': previous,
        'different_variant': previous,
        'explicit_conductor_version': previous,
    }.get(case, new_image)
    assert picked_router.manifest_digest == expected_router.manifest_digest
    assert (
        picked_conductor.artifact.manifest_digest == expected_conductor.manifest_digest
    )
    assert picked_conductor.artifact.platform in platforms


def test_published_motor_image_coverage_is_locked():
    catalog = load_pd_mode_catalog().model_copy(deep=True)
    baseline = pd_catalog_lock(catalog)
    [motor] = [
        recipe
        for recipe in catalog.recipes['vllm-ascend-mooncake']
        if recipe.router == 'MindIE-Motor'
    ]
    motor.motor_images[0].compatibility[0].engine_versions.append('0.32.0')
    assert pd_catalog_lock(catalog)['revision_digests'] == baseline['revision_digests']
    with pytest.raises(PDModeCatalogError, match='MindIE-Motor/3.3.0b1'):
        validate_pd_catalog_lock(catalog, baseline)
