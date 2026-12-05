import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from gpustack.schemas import role_images, runner_source
from gpustack.schemas.role_images import RoleImageCatalog
from gpustack.schemas.runner_source import (
    RunnerOverrideEntry,
    _decode_runner_rows,
    _parse_runner_json,
    merged_runners,
    normalize_runner_json,
    reconcile_runner_overrides,
    role_images_from_runner_entries,
    role_images_from_runner_json,
)
from gpustack.schemas.source import SourceContent, SourceTypeEnum


def motor_image(chip='a2', *, platform='linux/arm64', digest='a', priority=0):
    return {
        'image': f'example/motor:3.3.0b1-vllm_ascend0.32.0rc1-{chip}-ubuntu22.04-py3.12',
        'platform': platform,
        'manifest_digest': 'sha256:' + digest * 64,
        'release': '3.3.0b1',
        'priority': priority,
        'programs': [
            {
                'name': 'MindIE-Motor',
                'version': '3.3.0',
                'entrypoint': ['python3', '-m', 'motor.coordinator.main'],
            },
            {
                'name': 'KV Conductor',
                'version': '0.1.0',
                'entrypoint': ['python3', '-m', 'motor.kv_conductor'],
            },
        ],
        'motor': {
            'engine': 'vllm_ascend',
            'engine_version': '0.32.0rc1',
            'chip': chip,
            'os': 'ubuntu22.04',
            'python': 'py3.12',
        },
        'compatibility': {
            'engine': 'vllm-ascend',
            'engine_versions': ['0.30.0'],
            'chip': chip,
        },
    }


def catalog(*images):
    return RoleImageCatalog.model_validate({'schema_version': 1, 'images': images})


def role_row(image):
    return {
        'backend': 'cpu',
        'backend_variant': image['motor']['chip'],
        'service': 'mindie-motor',
        'service_version': image['release'],
        'platform': image['platform'],
        'docker_image': image['image'],
        'image_manifest_digest': image['manifest_digest'],
        'role_image': {
            key: image[key]
            for key in ('motor', 'programs', 'compatibility', 'priority')
        },
    }


def router_row(**overrides):
    return {
        'backend': 'cpu',
        'service': 'vllm-router',
        'service_version': '0.1.17',
        'platform': 'linux/amd64',
        'docker_image': 'vllm/vllm-router:v0.1.17',
        'image_manifest_digest': 'sha256:' + 'a' * 64,
        **overrides,
    }


@pytest.mark.parametrize(
    'row,name,executable',
    [
        (router_row(), 'vLLM Router', '/usr/local/bin/vllm-router'),
        (
            router_row(
                service='sgl-router',
                service_version='0.1.0',
                platform='linux/arm64',
                docker_image='docker.io/lmsysorg/sgl-router:v0.1.0',
            ),
            'sgl-router',
            '/usr/local/bin/sgl-router',
        ),
    ],
)
def test_official_router_shorthand_stays_compact_on_the_wire(
    row, name, executable, monkeypatch, tmp_path
):
    raw = json.dumps([row])
    normalized = normalize_runner_json(raw, strict=True)
    assert 'role_image' not in json.loads(normalized)[0]
    assert normalize_runner_json(normalized, strict=True) == normalized
    [entry] = _parse_runner_json(normalized)
    assert entry.artifact.role_image is None
    assert merged_runners([entry]) == []

    (tmp_path / 'runner.py.json').write_text(raw)
    monkeypatch.setattr(role_images.resources, 'files', lambda _package: tmp_path)
    remote = role_images_from_runner_json(normalized)
    assert role_images.embedded_role_images.__wrapped__() == remote
    [selection] = remote.programs(name)
    assert selection.program.version == row['service_version']
    assert selection.program.entrypoint == [executable]
    assert selection.image.manifest_digest == row['image_manifest_digest']


@pytest.mark.parametrize(
    'overrides',
    [
        {'platform': 'linux/ppc64le'},
        {'docker_image': 'local/vllm-router:v0.1.17'},
        {'docker_image': 'example.com/team/vllm-router:v0.1.17'},
        {'docker_image': 'team/vllm/vllm-router:v0.1.17'},
        {'docker_image': 'vllm/vllm-router:v0.1.17-x86_64'},
        {'docker_image': 'vllm/vllm-router:v0.1.18'},
        {'docker_image': 'vllm/vllm-router:v0.1.18rc1', 'service_version': '0.1.18rc1'},
        {'image_manifest_digest': None},
        {'image_manifest_digest': 'invalid'},
        {'image_index_digest': 'invalid'},
    ],
)
def test_bad_official_router_shorthand_rejects_the_catalog(overrides):
    with pytest.raises(ValueError, match='entry #0 is invalid'):
        normalize_runner_json(json.dumps([router_row(**overrides)]), strict=True)
    engine = {
        'backend': 'cuda',
        'service': 'vllm',
        'service_version': '0.15.0',
        'platform': 'linux/amd64',
        'docker_image': 'gpustack/runner:cuda12.8-vllm0.15.0',
    }
    lenient = normalize_runner_json(json.dumps([engine, router_row(**overrides)]))
    assert [row['service'] for row in json.loads(lenient)] == ['vllm']


@pytest.mark.parametrize(
    'image',
    ['mirror.corp/vllm/vllm-router:v0.1.17', 'localhost:5000/vllm/vllm-router:v0.1.17'],
)
def test_official_router_shorthand_reads_through_a_registry_mirror(image):
    normalized = normalize_runner_json(
        json.dumps([router_row(docker_image=image)]), strict=True
    )
    [selection] = role_images_from_runner_json(normalized).programs('vLLM Router')
    assert selection.image.image == image
    assert selection.program.entrypoint == ['/usr/local/bin/vllm-router']
    assert selection.artifact().pull_reference == (
        image.rpartition(':')[0] + '@sha256:' + 'a' * 64
    )


def test_existing_invalid_router_row_can_be_replaced_on_refresh():
    stored = _decode_runner_rows(json.dumps([router_row(image_manifest_digest='bad')]))
    assert role_images_from_runner_entries(stored, authoritative=True) == catalog()


@pytest.mark.parametrize(
    'overrides',
    [
        {'backend': 'cuda'},
        {'service': 'mindie-motor'},
        {'service': 'sglang-model-gateway'},
    ],
)
def test_unrelated_runner_rows_are_not_router_shorthand(overrides):
    normalized = normalize_runner_json(
        json.dumps([router_row(**overrides)]), strict=True
    )
    assert role_images_from_runner_json(normalized, authoritative=True) == catalog()


def test_shorthand_and_explicit_router_share_the_same_catalog_coordinate():
    compact = router_row()
    legacy = {
        **compact,
        'docker_image': 'example/router:0.1.17',
        'role_image': {
            'programs': [
                {
                    'name': 'vLLM Router',
                    'version': '0.1.17',
                    'entrypoint': ['/custom/vllm-router'],
                },
            ],
        },
    }
    old_catalog = role_images_from_runner_json(json.dumps([legacy]))
    [selection] = old_catalog.programs('vLLM Router')
    assert selection.program.entrypoint == ['/custom/vllm-router']
    with pytest.raises(ValueError, match='duplicate Runner coordinate'):
        normalize_runner_json(json.dumps([legacy, compact]), strict=True)


def test_one_runner_document_preserves_role_metadata_outside_engine_selection():
    images = [motor_image(), motor_image('a3', digest='b')]
    engine = {
        'backend': 'cuda',
        'service': 'vllm',
        'service_version': '0.15.0',
        'platform': 'linux/amd64',
        'docker_image': 'gpustack/runner:cuda12.8-vllm0.15.0',
    }
    normalized = normalize_runner_json(
        json.dumps([engine, *(role_row(image) for image in images)]), strict=True
    )
    assert normalize_runner_json(normalized, strict=True) == normalized
    assert role_images_from_runner_json(normalized) == catalog(*images)
    entries = _parse_runner_json(normalized)
    assert [runner.docker_image for runner in merged_runners(entries)] == [
        engine['docker_image']
    ]
    assert merged_runners(entries, backend='cpu') == []
    legacy = role_row(images[0])
    del legacy['role_image']
    assert role_images_from_runner_json(json.dumps([engine, legacy])) is None
    assert [
        runner.service
        for runner in merged_runners(_parse_runner_json(json.dumps([engine, legacy])))
    ] == ['vllm']


def test_select_motor_from_engine_facts_and_cpu_platform():
    selected = catalog(
        motor_image('a2'),
        motor_image('a3', digest='b'),
        motor_image('a2', platform='linux/amd64', digest='c'),
    ).select(
        'MindIE-Motor',
        platforms={'linux/amd64'},
        engines=[('vllm_ascend', '0.30.0', '910b')] * 2,
    )
    assert selected.image.motor.engine_version == '0.32.0rc1'
    assert selected.image.manifest_digest.endswith('c' * 64)
    assert selected.image.platform == 'linux/amd64'
    assert selected.program.version == '3.3.0'


def test_legacy_motor_ports_are_read_without_affecting_backend_config(
    monkeypatch, tmp_path
):
    motor = motor_image()
    ports = [{'name': 'management', 'inject_to': 'files'}]
    motor['programs'][0]['ports'] = ports
    raw = json.dumps([role_row(motor)])
    (tmp_path / 'runner.py.json').write_text(raw)
    monkeypatch.setattr(role_images.resources, 'files', lambda _package: tmp_path)
    embedded = role_images.embedded_role_images.__wrapped__()
    remote = role_images_from_runner_json(normalize_runner_json(raw, strict=True))
    assert remote == embedded

    [selected] = remote.programs('MindIE-Motor')
    [bundle] = selected.artifact().bundles
    assert bundle.ports == selected.program.ports
    assert bundle.ports[0].inject_to == 'files'
    assert remote.version_configs('MindIE-Motor')['3.3.0'].ports is None
    assert remote.version_configs('KV Conductor')['0.1.0'].ports is None

    variant = motor_image(platform='linux/amd64', digest='c')
    variant['programs'][0]['ports'] = [{'name': 'metrics', 'inject_to': 'args'}]
    assert (
        catalog(motor, variant).version_configs('MindIE-Motor')['3.3.0'].ports is None
    )


def test_standalone_program_ports_reject_duplicate_names_and_conductor_extras():
    motor = motor_image()
    motor['programs'][0]['ports'] = ['management', 'management']
    with pytest.raises(ValueError, match='port names must be unique'):
        catalog(motor)
    del motor['programs'][0]['ports']

    motor['programs'][1]['ports'] = ['management']
    with pytest.raises(ValueError, match='single platform-assigned port'):
        catalog(motor)


def test_motor_does_not_match_unverified_engine_or_mixed_chips():
    images = catalog(motor_image())
    for engines in (
        [('sglang', '0.30.0', 'a2')] * 2,
        [('vllm-ascend', '0.32.0rc1', 'a2')] * 2,
        [('vllm-ascend', '0.30.0', 'a2'), ('vllm-ascend', '0.30.0', 'a3')],
    ):
        with pytest.raises(ValueError, match='No compatible'):
            images.select('KV Conductor', engines=engines)


def test_motor_variants_require_a_unique_match_or_priority():
    first = motor_image()
    second = motor_image(digest='b')
    second['image'] = second['image'].replace('ubuntu22.04', 'openeuler24.03')
    second['motor']['os'] = 'openeuler24.03'
    engines = [('vllm-ascend', '0.30.0', 'a2')]
    with pytest.raises(ValueError, match='Multiple compatible'):
        catalog(first, second).select('KV Conductor', engines=engines)
    preferred = catalog(first, {**second, 'priority': 1}).select(
        'KV Conductor', engines=engines
    )
    assert preferred.image.image == second['image']


@pytest.mark.parametrize(
    'rows,error',
    [
        (lambda row: [row, row], 'duplicate Runner coordinate'),
        (
            lambda row: [row, {**row, 'backend_variant': 'other'}],
            'duplicate role image tag and platform',
        ),
        (
            lambda row: [{**row, 'backend': 'cann'}],
            'requires a reserved CPU role service',
        ),
        (lambda row: [{**row, 'service': 'vllm-router'}], 'programs must belong to'),
        (
            lambda row: [{**row, 'docker_image': 'example/motor:latest'}],
            'versioned tag',
        ),
        (lambda row: [{**row, 'service': 'llm-d-router'}], 'requires a reserved'),
        (lambda row: [{**row, 'platform': 'linux/riscv64'}], 'platform'),
    ],
)
def test_runner_normalization_rejects_invalid_role_coordinates_and_metadata(
    rows, error
):
    row = role_row(motor_image())
    with pytest.raises(ValueError, match=error):
        normalize_runner_json(json.dumps(rows(row)), strict=True)


ENGINE_ROW = {
    'backend': 'cuda',
    'service': 'vllm',
    'service_version': '0.34.0',
    'platform': 'linux/amd64',
    'docker_image': 'gpustack/runner:cuda12.8-vllm0.34.0',
}


@pytest.mark.parametrize(
    'future_row',
    [
        {**router_row(), 'service': 'llm-d-router', 'docker_image': 'x/r:v1.0.0'},
        {
            **router_row(),
            'service': 'llm-d-router',
            'docker_image': 'x/r:v1.0.0',
            'role_image': {
                'programs': [
                    {'name': 'llm-d Router', 'version': '1.0.0', 'entrypoint': ['r']}
                ]
            },
        },
        router_row(platform='linux/riscv64'),
        {**role_row(motor_image()), 'backend': 'cann'},
        {
            **role_row(motor_image()),
            'role_image': {
                **role_row(motor_image())['role_image'],
                'motor': {**motor_image()['motor'], 'chip': 'a9'},
            },
        },
    ],
)
def test_lenient_runner_document_skips_role_rows_it_cannot_read(future_row):
    known = role_row(motor_image())
    raw = json.dumps([ENGINE_ROW, known, future_row])
    with pytest.raises(ValueError):
        normalize_runner_json(raw, strict=True)
    entries = _parse_runner_json(normalize_runner_json(raw))
    assert [entry.docker_image for entry in entries] == [
        ENGINE_ROW['docker_image'],
        known['docker_image'],
    ]
    assert [runner.service for runner in merged_runners(entries)] == ['vllm']
    assert role_images_from_runner_entries(entries) == catalog(motor_image())


def test_lenient_runner_document_ignores_unknown_role_metadata():
    future = role_row(motor_image())
    metadata = future['role_image']
    metadata['readiness'] = {'path': '/ready'}
    metadata['motor']['accelerator'] = 'npu'
    metadata['compatibility']['topology'] = 'pd'
    metadata['programs'][0]['health_timeout'] = 30
    metadata['programs'].append(
        {'name': 'Motor Controller', 'version': '1.0.0', 'entrypoint': ['ctl']}
    )
    raw = json.dumps([ENGINE_ROW, future])
    with pytest.raises(ValueError, match='unknown runner field|Extra inputs'):
        normalize_runner_json(raw, strict=True)
    normalized = normalize_runner_json(raw)
    assert normalize_runner_json(normalized, strict=True) == normalized
    assert role_images_from_runner_json(normalized) == catalog(motor_image())


@pytest.mark.asyncio
async def test_remote_role_catalog_respects_source_switch(monkeypatch):
    embedded = catalog(motor_image())
    official = catalog(motor_image('a3'))
    row = role_row(motor_image('a3'))
    read = AsyncMock(return_value=_parse_runner_json(json.dumps([row])))
    monkeypatch.setattr(RunnerOverrideEntry, 'all', read)
    monkeypatch.setattr(role_images, 'embedded_role_images', lambda: embedded)
    assert await role_images.active_role_images(object()) == official
    read.return_value = []
    assert await role_images.active_role_images(object()) == embedded
    engine_only = json.dumps(
        [
            {
                'backend': 'cuda',
                'service': 'vllm',
                'service_version': '0.30.0',
                'platform': 'linux/amd64',
                'docker_image': 'example/engine:0.30.0',
            }
        ]
    )
    read.return_value = _parse_runner_json(engine_only)
    assert await role_images.active_role_images(object()) == catalog()
    read.return_value = _parse_runner_json(json.dumps([{**row, 'deprecated': True}]))
    deprecated = await role_images.active_role_images(object())
    assert deprecated == catalog({**motor_image('a3'), 'deprecated': True})
    assert deprecated.programs('MindIE-Motor') == []
    read.return_value = []
    monkeypatch.setattr(role_images, 'embedded_role_images', lambda: None)
    assert await role_images.active_role_images(object()) == catalog()


@pytest.mark.asyncio
async def test_directory_cannot_remove_explicit_live_role_version(monkeypatch):
    from gpustack.schemas.models import Model

    current = catalog(motor_image())
    next_catalog = catalog()
    current_role = SimpleNamespace(
        name='router', backend='MindIE-Motor', backend_version='3.3.0'
    )
    read = AsyncMock(
        return_value=[SimpleNamespace(name='live-motor', roles=[current_role])]
    )
    monkeypatch.setattr(Model, 'all_by_fields', read)
    await role_images.reject_removing_live_role_versions(object(), current, current)
    read.assert_not_awaited()
    with pytest.raises(ValueError, match='live-motor'):
        await role_images.reject_removing_live_role_versions(
            object(), current, next_catalog
        )
    current_role.backend_version = None
    await role_images.reject_removing_live_role_versions(
        object(), current, next_catalog
    )


@pytest.mark.asyncio
async def test_refresh_keeps_pinned_router_platform_and_updates_other_rows(monkeypatch):
    from gpustack.schemas.models import Model

    amd64, arm64 = _parse_runner_json(
        json.dumps([router_row(), router_row(platform='linux/arm64')])
    )
    monkeypatch.setattr(
        RunnerOverrideEntry, 'all', AsyncMock(return_value=[amd64, arm64])
    )
    monkeypatch.setattr(
        Model,
        'all_by_fields',
        AsyncMock(
            return_value=[
                SimpleNamespace(
                    name='live-pd',
                    roles=[
                        SimpleNamespace(
                            name='router', backend=None, backend_version='0.1.17'
                        )
                    ],
                )
            ]
        ),
    )
    deleted = []

    async def remove(entry, session, auto_commit):
        deleted.append(entry)

    monkeypatch.setattr(RunnerOverrideEntry, 'delete', remove)
    create = AsyncMock()
    monkeypatch.setattr(RunnerOverrideEntry, 'create', create)
    engine = {
        'backend': 'cuda',
        'service': 'vllm',
        'service_version': '0.34.0',
        'platform': 'linux/amd64',
        'docker_image': 'example/engine:0.34.0',
    }
    source = SourceContent(
        'official', SourceTypeEnum.OFFICIAL, json.dumps([router_row(), engine])
    )
    session = SimpleNamespace(commit=AsyncMock())

    await reconcile_runner_overrides(session, [source])

    assert deleted == [amd64]
    assert {call.args[1].service for call in create.call_args_list} == {
        'vllm-router',
        'vllm',
    }
    session.commit.assert_awaited_once()


def test_deprecated_role_image_serves_only_pinned_requests():
    images = role_images_from_runner_json(
        json.dumps([router_row(deprecated=True)]), authoritative=True
    )
    assert images.version_configs('vLLM Router') == {}
    assert images.select('vLLM Router') is None
    assert images.select('vLLM Router', version='0.1.17').image.deprecated
    assert images.select('vLLM Router', manifest_digest='sha256:' + 'a' * 64)


def test_stored_role_rows_with_a_shared_tag_do_not_break_the_catalog():
    first, second = _decode_runner_rows(
        json.dumps([router_row(), router_row(backend_variant='mirror')])
    )
    [image] = role_images_from_runner_entries(
        [first, second], authoritative=True
    ).images
    assert image.image == first.docker_image


def _live_router_model(model_id=None, state=None, version='0.1.17'):
    return SimpleNamespace(
        id=model_id,
        name=f'live-{model_id}',
        pd_revision_state=state,
        roles=[SimpleNamespace(name='router', backend=None, backend_version=version)],
    )


class _Rows:
    def __init__(self, *results):
        self.results = list(results)

    async def exec(self, _statement):
        return SimpleNamespace(all=lambda rows=self.results.pop(0): rows)


def _plan(digest):
    return {'roles': {'router': {'artifact': {'manifest_digest': digest}}}}


@pytest.mark.asyncio
async def test_role_image_in_use_follows_the_bound_manifest(monkeypatch):
    from gpustack.schemas.models import Model, PDRevisionState

    amd64, arm64 = role_images_from_runner_json(
        json.dumps(
            [
                router_row(),
                router_row(
                    platform='linux/arm64', image_manifest_digest='sha256:' + 'b' * 64
                ),
            ]
        )
    ).images
    models = [
        _live_router_model(1, PDRevisionState(running_revision_id=11)),
        _live_router_model(2, PDRevisionState(target_revision_id=21)),
    ]
    monkeypatch.setattr(Model, 'all_by_fields', AsyncMock(return_value=models))
    rows = _Rows([(2, 22)], [(11, _plan(amd64.manifest_digest)), (21, None)])
    in_use = await role_images.role_images_in_use(rows)
    # Model 2 has a revision without a readable plan, so it still pins both.
    assert in_use(amd64) and in_use(arm64)

    rows = _Rows(
        [(2, 22)],
        [
            (11, _plan(amd64.manifest_digest)),
            (21, _plan(amd64.manifest_digest)),
            (22, _plan('sha256:' + 'c' * 64)),
        ],
    )
    in_use = await role_images.role_images_in_use(rows)
    assert in_use(amd64) and not in_use(arm64)

    models[:] = [_live_router_model()]
    in_use = await role_images.role_images_in_use(object())
    assert in_use(amd64) and in_use(arm64)


async def _reconcile(monkeypatch, stored, document, in_use):
    monkeypatch.setattr(RunnerOverrideEntry, 'all', AsyncMock(return_value=stored))
    monkeypatch.setattr(
        runner_source, 'role_images_in_use', AsyncMock(return_value=in_use)
    )
    deleted = []

    async def remove(entry, session, auto_commit):
        deleted.append(entry)

    monkeypatch.setattr(RunnerOverrideEntry, 'delete', remove)
    monkeypatch.setattr(RunnerOverrideEntry, 'create', AsyncMock())
    monkeypatch.setattr(
        runner_source, '_pinned_coordinates', AsyncMock(return_value={})
    )
    source = SourceContent('official', SourceTypeEnum.OFFICIAL, json.dumps(document))
    await reconcile_runner_overrides(SimpleNamespace(commit=AsyncMock()), [source])
    return [entry for entry in stored if entry not in deleted]


ENGINE_ROW_NEXT = {**ENGINE_ROW, 'service_version': '0.35.0'}


@pytest.mark.asyncio
async def test_reconcile_keeps_only_withdrawn_role_images_in_use(monkeypatch):
    stored = _parse_runner_json(
        json.dumps(
            [
                ENGINE_ROW,
                router_row(),
                router_row(
                    platform='linux/arm64', image_manifest_digest='sha256:' + 'b' * 64
                ),
            ]
        )
    )
    offline = router_row(docker_image='mirror.corp/vllm/vllm-router:v0.1.17')
    kept = await _reconcile(
        monkeypatch,
        stored,
        [ENGINE_ROW_NEXT, offline],
        lambda image: image.platform == 'linux/amd64',
    )
    assert kept == []

    kept = await _reconcile(
        monkeypatch, stored, [ENGINE_ROW_NEXT, offline], lambda image: True
    )
    assert [entry.platform for entry in kept] == ['linux/arm64']


@pytest.mark.asyncio
async def test_reconcile_supersedes_a_survivor_republished_under_another_key(
    monkeypatch,
):
    stored = _parse_runner_json(json.dumps([ENGINE_ROW, router_row()]))
    renamed = router_row(backend_variant='standalone')
    kept = await _reconcile(
        monkeypatch, stored, [ENGINE_ROW_NEXT, renamed], lambda image: True
    )
    assert kept == []


@pytest.mark.asyncio
async def test_reconcile_keeps_deprecated_live_role_image_resolvable(monkeypatch):
    stored = _parse_runner_json(json.dumps([ENGINE_ROW, router_row()]))
    document = [ENGINE_ROW_NEXT, router_row(deprecated=True)]
    kept = await _reconcile(monkeypatch, stored, document, lambda image: True)
    assert kept == []
    images = role_images_from_runner_entries(
        _parse_runner_json(json.dumps(document)), authoritative=True
    )
    assert images.select('vLLM Router', version='0.1.17').image.deprecated


@pytest.mark.asyncio
async def test_role_images_in_use_protects_auto_unpinned_router_and_kv_conductor(
    monkeypatch,
):
    from gpustack.schemas.models import Model, PDRevisionState

    amd64, arm64 = role_images_from_runner_json(
        json.dumps(
            [
                router_row(),
                router_row(
                    platform='linux/arm64', image_manifest_digest='sha256:' + 'b' * 64
                ),
            ]
        )
    ).images
    motor_arm64 = catalog(motor_image()).images[0]
    auto_router_model = SimpleNamespace(
        id=10,
        name='auto-router-pd',
        pd_revision_state=PDRevisionState(running_revision_id=101),
        roles=[
            SimpleNamespace(name='prefill', backend=None, backend_version=None),
            SimpleNamespace(name='decode', backend=None, backend_version=None),
            SimpleNamespace(name='router', backend=None, backend_version=None),
        ],
    )
    auto_conductor_model = SimpleNamespace(
        id=11,
        name='auto-conductor-pd',
        pd_revision_state=PDRevisionState(running_revision_id=102),
        roles=[
            SimpleNamespace(name='kv-conductor', backend=None, backend_version=None)
        ],
    )
    monkeypatch.setattr(
        Model,
        'all_by_fields',
        AsyncMock(return_value=[auto_router_model, auto_conductor_model]),
    )
    rows = _Rows(
        [],
        [
            (101, _plan(amd64.manifest_digest)),
            (
                102,
                {
                    'roles': {
                        'kv-conductor': {
                            'artifact': {'manifest_digest': motor_arm64.manifest_digest}
                        }
                    }
                },
            ),
        ],
    )

    in_use = await role_images.role_images_in_use(rows)

    assert in_use(amd64)
    assert not in_use(arm64)
    assert in_use(motor_arm64)


@pytest.mark.asyncio
async def test_reject_removing_live_role_versions_is_platform_and_digest_aware(
    monkeypatch,
):
    from gpustack.schemas.models import Model, PDRevisionState

    amd64_row = router_row()
    arm64_row = router_row(
        platform='linux/arm64', image_manifest_digest='sha256:' + 'b' * 64
    )
    both = role_images_from_runner_json(json.dumps([amd64_row, arm64_row]))
    amd64_only = role_images_from_runner_json(json.dumps([amd64_row]))
    arm64_only = role_images_from_runner_json(json.dumps([arm64_row]))
    retagged_same_digest = role_images_from_runner_json(
        json.dumps(
            [
                router_row(docker_image='mirror.corp/vllm/vllm-router:v0.1.17'),
                arm64_row,
            ]
        )
    )
    replaced_digest = role_images_from_runner_json(
        json.dumps(
            [
                router_row(image_manifest_digest='sha256:' + 'c' * 64),
                arm64_row,
            ]
        )
    )
    auto_amd64 = SimpleNamespace(
        id=20,
        name='auto-amd64-pd',
        pd_revision_state=PDRevisionState(running_revision_id=201),
        roles=[SimpleNamespace(name='router', backend=None, backend_version=None)],
    )
    monkeypatch.setattr(Model, 'all_by_fields', AsyncMock(return_value=[auto_amd64]))

    def make_rows():
        return _Rows([], [(201, _plan(amd64_row['image_manifest_digest']))])

    # Dropping unused arm64 while keeping bound amd64 is allowed.
    await role_images.reject_removing_live_role_versions(make_rows(), both, amd64_only)

    # Mirroring tag with the same platform + manifest digest is allowed.
    await role_images.reject_removing_live_role_versions(
        make_rows(), both, retagged_same_digest
    )

    # Dropping bound amd64 while keeping arm64 (same version) is rejected.
    with pytest.raises(ValueError, match='auto-amd64-pd'):
        await role_images.reject_removing_live_role_versions(
            make_rows(), both, arm64_only
        )

    # Replacing the bound manifest digest on the same platform is rejected.
    with pytest.raises(ValueError, match='auto-amd64-pd'):
        await role_images.reject_removing_live_role_versions(
            make_rows(), both, replaced_digest
        )


def test_runner_entries_from_sources_later_source_wins_for_role_under_different_key():
    from gpustack.schemas.runner_source import runner_entries_from_sources

    first_row = router_row(
        backend_variant='',
        image_manifest_digest='sha256:' + 'a' * 64,
    )
    second_row = router_row(
        backend_variant='standalone',
        image_manifest_digest='sha256:' + 'b' * 64,
    )
    sources = [
        SourceContent('official', SourceTypeEnum.OFFICIAL, json.dumps([first_row])),
        SourceContent('custom', SourceTypeEnum.URL, json.dumps([second_row])),
    ]

    entries = runner_entries_from_sources(sources)

    assert len(entries) == 1
    assert entries[0].backend_variant == 'standalone'
    assert entries[0].source_name == 'custom'
    [image] = role_images_from_runner_entries(entries, authoritative=True).images
    assert image.manifest_digest == 'sha256:' + 'b' * 64

    # Overwriting a key with a new tag releases the old tag cleanly.
    mirror_row = router_row(
        backend_variant='',
        docker_image='mirror.corp/vllm/vllm-router:v0.1.17',
        image_manifest_digest='sha256:' + 'c' * 64,
    )
    three_sources = [
        SourceContent('official', SourceTypeEnum.OFFICIAL, json.dumps([first_row])),
        SourceContent('mirror', SourceTypeEnum.URL, json.dumps([mirror_row])),
        SourceContent('extra', SourceTypeEnum.URL, json.dumps([second_row])),
    ]
    merged = runner_entries_from_sources(three_sources)
    assert {(e.docker_image, e.backend_variant) for e in merged} == {
        ('mirror.corp/vllm/vllm-router:v0.1.17', ''),
        ('vllm/vllm-router:v0.1.17', 'standalone'),
    }


def test_role_image_catalog_populates_motor_kv_conductor_companion():
    from gpustack.schemas.inference_backend import KV_CONDUCTOR_TUNING

    motor_configs = catalog(motor_image()).version_configs('MindIE-Motor')
    motor_v = motor_configs['3.3.0']
    assert motor_v.kv_conductor is not None
    assert motor_v.kv_conductor.version == '0.1.0'
    assert motor_v.kv_conductor.image_name is None
    assert motor_v.kv_conductor.entrypoint == 'python3 -m motor.kv_conductor'
    assert motor_v.kv_conductor.default_backend_param == [
        f'{flag} {val}' for flag, val in KV_CONDUCTOR_TUNING.items()
    ]

    vllm_router_catalog = role_images_from_runner_json(json.dumps([router_row()]))
    vllm_v = vllm_router_catalog.version_configs('vLLM Router')['0.1.17']
    assert vllm_v.kv_conductor is None
