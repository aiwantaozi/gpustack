from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from kubernetes_asyncio.client.rest import ApiException

from gpustack import gateway
from gpustack.config.config import Config
from gpustack.gateway.client.networking_istio_io_v1alpha3_api import (
    INTERNAL_REQUEST_HEADERS,
    get_internal_headers_envoyfilter,
)
from gpustack.gateway.utils import (
    _upstreams_ingress,
    ensure_internal_headers_filter,
    internal_headers_filter_name,
)
from gpustack.schemas.config import GatewayModeEnum

NAMESPACE = "higress-system"


def _filter():
    return get_internal_headers_envoyfilter(internal_headers_filter_name, NAMESPACE)


def _patch(apply_to):
    spec = _filter().model_dump(mode="json", exclude_none=True)["spec"]
    (found,) = [p for p in spec["configPatches"] if p["applyTo"] == apply_to]
    return found["patch"]


def test_the_headers_are_dropped_before_any_other_filter():
    change = _patch("HTTP_FILTER")
    assert change["operation"] == "INSERT_FIRST"
    script = change["value"]["typed_config"]["default_source_code"]["inline_string"]
    for header in (
        "x-gpustack-lb-origin",
        "x-higress-target-cluster",
        "x-gpustack-upstreams",
    ):
        assert f'headers:remove("{header}")' in script
    # What a redirect inside the gateway carries has to stay.
    assert 'if headers:get("x-envoy-internal-route") ~= "true" then' in script


def test_no_client_can_send_the_header_of_the_route_that_names_all_upstreams():
    matcher = _upstreams_ingress("ns", set()).metadata.annotations
    prefix = "higress.io/regex-match-header-"
    headers = {k[len(prefix) :] for k in matcher if k.startswith(prefix)}
    assert headers == {"x-gpustack-upstreams"}
    assert headers <= set(INTERNAL_REQUEST_HEADERS)


def test_no_client_address_is_trusted():
    # Envoy leaves the mark of a redirect on requests from trusted addresses,
    # and reads an empty list as "every private address".
    hcm = _patch("NETWORK_FILTER")["value"]["typed_config"]
    assert hcm["internal_address_config"]["cidr_ranges"] == [
        {"address_prefix": "192.0.2.1", "prefix_len": 32}
    ]


def _api(create_status=None, existing=None):
    error = ApiException(status=create_status) if create_status else None
    return SimpleNamespace(
        create_envoyfilter=AsyncMock(side_effect=error),
        get_envoyfilter=AsyncMock(return_value=existing),
        edit_envoyfilter=AsyncMock(),
    )


@pytest.mark.asyncio
async def test_an_outdated_filter_is_replaced_and_a_current_one_left_alone():
    live = _filter().model_dump(mode="json", exclude_none=True)
    live["metadata"]["resourceVersion"] = "7"
    api = _api(409, live)
    await ensure_internal_headers_filter(NAMESPACE, api)
    api.edit_envoyfilter.assert_not_awaited()

    live["spec"]["configPatches"].pop()
    await ensure_internal_headers_filter(NAMESPACE, api)
    body = api.edit_envoyfilter.await_args.args[2]
    assert body.spec == _filter().spec
    assert body.metadata["resourceVersion"] == "7"


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [403, 404])
async def test_a_gateway_without_the_api_does_not_stop_the_start(status, caplog):
    await ensure_internal_headers_filter(NAMESPACE, _api(status))
    assert internal_headers_filter_name in caplog.text


@pytest.mark.parametrize(
    "mode",
    [GatewayModeEnum.embedded, GatewayModeEnum.external, GatewayModeEnum.incluster],
)
def test_every_gateway_gets_the_filter(monkeypatch, mode):
    for name in (
        "init_async_k8s_config",
        "wait_for_apiserver_ready",
        "validate_ai_statistics_plugin_content_types",
        "get_async_k8s_config",
        "ext_auth_plugin",
        "ai_statistics_plugin",
        "generic_proxy_router_plugin",
        "ai_proxy_plugin",
        "model_pre_route_plugin",
    ):
        monkeypatch.setattr(gateway, name, MagicMock(return_value=("p", MagicMock())))
    monkeypatch.setattr(gateway, "_append_route_plugin_entries", lambda *_: {})
    monkeypatch.setattr(gateway.k8s_client, "ApiClient", MagicMock())
    for name in (
        "ensure_tls_secret",
        "ensure_mcp_resources",
        "ensure_gateway_timeout",
        "ensure_ingress_resources",
        "ensure_wasm_plugin",
    ):
        monkeypatch.setattr(gateway, name, AsyncMock())
    ensure = AsyncMock()
    monkeypatch.setattr(gateway, "ensure_internal_headers_filter", ensure)
    gateway.initialize_gateway(
        SimpleNamespace(
            gateway_mode=mode,
            gateway_namespace=NAMESPACE,
            server_role=lambda: Config.ServerRole.WORKER,
        )
    )
    assert ensure.await_args.kwargs["namespace"] == NAMESPACE
