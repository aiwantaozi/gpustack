from contextlib import asynccontextmanager

import pytest

from gpustack.server.sglang_epd import reconcile_encoder_registry


class Registry:
    def __init__(self, urls=(), *, admit=True):
        self.urls = set(urls)
        self.calls = []
        self.admit = admit

    @asynccontextmanager
    async def request(self, method, url, **kwargs):
        self.calls.append((method, url.rsplit('/', 1)[-1], kwargs.get('json')))
        payload = kwargs.get('json') or {}
        if method == 'POST' and self.admit:
            self.urls.add(payload['url'])
        elif method == 'DELETE':
            self.urls.discard(payload['url'])
        yield self

    status = 200

    async def json(self):
        return {'encoder_urls': sorted(self.urls)}

    def raise_for_status(self):
        pass


@pytest.mark.asyncio
async def test_prefill_registry_converges_with_restarted_encoder():
    new = 'http://10.2.0.2:8765'
    old = 'http://10.2.0.2:7654'
    registry = Registry([old])
    assert await reconcile_encoder_registry(registry, 'http://prefill:8997', {new})
    assert registry.urls == {new}
    assert registry.calls == [
        ('GET', 'list_encoder_urls', None),
        ('DELETE', 'unregister_encoder_url', {'url': old}),
        ('POST', 'register_encoder_url', {'url': new}),
        ('GET', 'list_encoder_urls', None),
    ]


@pytest.mark.asyncio
async def test_prefill_registry_must_report_the_expected_encoder():
    registry = Registry(admit=False)
    assert not await reconcile_encoder_registry(
        registry, 'http://prefill:8997', {'http://encoder:7000'}
    )


def _epd_group():
    from types import SimpleNamespace

    from gpustack.schemas.models import ModelInstanceStateEnum

    model = SimpleNamespace(
        id=4301,
        name='epd',
        cluster_id=1,
        roles=[SimpleNamespace(name='router', run_command=None)],
        disaggregation=SimpleNamespace(
            mode=SimpleNamespace(value='sglang-nixl'), topology='epd'
        ),
        restart_on_error=True,
    )

    def member(role, port, member_id):
        return SimpleNamespace(
            id=member_id,
            role=role,
            port=port,
            worker_id=7,
            worker_ip='10.0.0.1',
            group_id='g',
            state=ModelInstanceStateEnum.RUNNING,
            draining_since=None,
            deleted_at=None,
        )

    return model, [
        member('prefill', 40010, 1),
        member('decode', 40011, 2),
        member('router', 40027, 99),
    ]


@pytest.mark.asyncio
async def test_encoder_wait_still_reconciles_pd_members_and_keeps_router_streak(
    monkeypatch,
):
    from unittest.mock import AsyncMock

    from gpustack.schemas.pd_modes import PDRouterMembershipUpdateEnum
    from gpustack.server import (
        controllers,
        pd_membership,
        pd_router_membership,
        sglang_epd,
    )

    model, instances = _epd_group()
    encoder_reason = 'waiting for SGLang Encoder registration'
    monkeypatch.setattr(
        sglang_epd,
        'reconcile_sglang_encoders',
        AsyncMock(side_effect=[None, encoder_reason, encoder_reason]),
    )
    monkeypatch.setattr(
        controllers, 'router_backend_definition', AsyncMock(return_value=None)
    )
    monkeypatch.setattr(
        pd_router_membership,
        'membership_policy',
        lambda *args: PDRouterMembershipUpdateEnum.DYNAMIC,
    )
    monkeypatch.setattr(
        controllers, '_router_dial', AsyncMock(return_value=('10.0.0.1', None, None))
    )
    reconcile = AsyncMock(
        side_effect=[
            pd_membership.MembershipOutcome(ok=True),
            pd_membership.MembershipOutcome(ok=False, unreadable=True),
            pd_membership.MembershipOutcome(ok=False, unreadable=True),
        ]
    )
    monkeypatch.setattr(pd_membership, 'reconcile', reconcile)

    pd_membership.forget(model.id)
    try:
        # Settled P/D membership does not hide a new Encoder wait.
        await controllers._reconcile_router_membership(None, model, instances)
        assert pd_membership.outcome_for(model.id).ok is True
        for _ in range(2):
            await controllers._reconcile_router_membership(None, model, instances)
        assert reconcile.await_count == 3
        outcome = pd_membership.outcome_for(model.id)
        assert outcome.ok is False
        assert outcome.retry_encoder_registration is True
        assert outcome.reason.startswith(encoder_reason)
        assert outcome.unreadable is True
        assert outcome.unreadable_router_ids == [99]
        assert pd_membership._unreadable[model.id] == {99: 2}
    finally:
        pd_membership.forget(model.id)


@pytest.mark.asyncio
async def test_encoder_registry_sends_the_hop_credential_through_a_plain_http_proxy():
    import asyncio
    import json

    import aiohttp

    received = []
    body = json.dumps({'encoder_urls': ['http://10.2.0.2:8765']}).encode()

    async def proxy(reader, writer):
        received.append((await reader.readuntil(b'\r\n\r\n')).decode())
        writer.write(
            b'HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n'
            b'Content-Length: %d\r\nConnection: close\r\n\r\n' % len(body) + body
        )
        await writer.drain()
        writer.close()

    server = await asyncio.start_server(proxy, '127.0.0.1', 0)
    port = server.sockets[0].getsockname()[1]
    try:
        async with aiohttp.ClientSession() as client:
            assert await reconcile_encoder_registry(
                client,
                'http://10.0.0.9:30001',
                {'http://10.2.0.2:8765'},
                proxy=f'http://127.0.0.1:{port}',
                proxy_token='hop-token',
            )
    finally:
        server.close()
        await server.wait_closed()
    assert len(received) == 1
    assert received[0].startswith('GET http://10.0.0.9:30001/list_encoder_urls ')
    assert 'Proxy-Authorization: Bearer hop-token' in received[0]
