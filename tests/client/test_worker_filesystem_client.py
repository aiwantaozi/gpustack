from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import aiohttp
import pytest

from gpustack.client import worker_filesystem_client as module


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [404, 403, 500])
async def test_optional_model_config_distinguishes_absence_from_failure(
    monkeypatch, status
):
    response = Mock(status=status)
    response.raise_for_status.side_effect = aiohttp.ClientResponseError(
        request_info=SimpleNamespace(real_url="http://worker/files/model-config"),
        history=(),
        status=status,
    )
    request = AsyncMock(return_value=(response, b'{}'))
    monkeypatch.setattr(module, "request_to_worker", request)
    client = module.WorkerFilesystemClient.__new__(module.WorkerFilesystemClient)
    client._http_client = object()
    client._http_client_no_proxy = object()
    if status == 404:
        assert (
            await client.read_model_config(
                object(), "/model/model_index.json", missing_ok=True
            )
            is None
        )
        response.raise_for_status.assert_not_called()
    else:
        with pytest.raises(aiohttp.ClientResponseError) as error:
            await client.read_model_config(
                object(), "/model/model_index.json", missing_ok=True
            )
        assert error.value.status == status
    assert request.call_args.kwargs["raise_on_error"] is False


@pytest.mark.asyncio
@pytest.mark.parametrize("scenario", ["valid", "oversize", "compressed", "old_worker"])
async def test_training_config_bounds_worker_responses(scenario):
    async def chunks(_size):
        yield b'{"model_type":"llama"}'
        if scenario == "oversize":
            yield b" " * module.MAX_TRAINING_CONFIG_BYTES

    response = Mock(
        status=404 if scenario == "old_worker" else 200,
        headers={"Content-Encoding": "gzip"} if scenario == "compressed" else {},
        content=SimpleNamespace(iter_chunked=chunks),
    )
    session = SimpleNamespace(request=AsyncMock(return_value=response))
    worker = SimpleNamespace(
        id=1,
        advertise_address=None,
        ip="127.0.0.1",
        port=10000,
        get_proxy_address=lambda: None,
        token="test-worker-token",
    )
    client = module.WorkerFilesystemClient.__new__(module.WorkerFilesystemClient)
    client._http_client = client._http_client_no_proxy = session
    if scenario in ("oversize", "compressed"):
        with pytest.raises(aiohttp.ClientError):
            await client.read_training_model_config(worker, "/models/example")
    else:
        result = await client.read_training_model_config(worker, "/models/example")
        assert result == (None if scenario == "old_worker" else {"model_type": "llama"})
    options = session.request.await_args.kwargs
    assert options["allow_redirects"] is False and options["auto_decompress"] is False
    assert options["headers"]["Authorization"] == "Bearer test-worker-token"
    response.close.assert_called_once()
