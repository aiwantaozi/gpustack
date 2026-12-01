import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import httpx
import pytest

from gpustack.api.exceptions import ConflictException
from gpustack.gateway.utils import router_header_key
from gpustack.schemas.config import ModelInstanceProxyModeEnum
from gpustack.schemas.models import (
    LoraListEntry,
    Model,
    ModelInstance,
    ModelInstanceStateEnum,
    SourceEnum,
)
from gpustack.schemas.post_training_eval_tasks import EvaluationTaskCreate
from gpustack.schemas.workers import WorkerStateEnum
from gpustack.server.post_training_candidates import ScoringInstance
from gpustack.server.post_training_inference import (
    complete_case,
    resolve_runtime,
    worker_scoring_endpoint,
)


def _worker(**overrides):
    return SimpleNamespace(
        **(
            {
                "proxy_mode": ModelInstanceProxyModeEnum.DIRECT,
                "get_dial_address": lambda: "worker.invalid",
                "get_proxy_address": lambda: None,
                "port": 10101,
                "cluster_id": 8,
                "state": WorkerStateEnum.READY,
                "deleted_at": None,
                "unreachable": False,
            }
            | overrides
        )
    )


def test_worker_endpoint_disallows_userinfo_and_uses_fixed_request_path():
    worker = _worker(
        proxy_mode=ModelInstanceProxyModeEnum.TUNNEL,
        get_proxy_address=lambda: "https://worker.invalid:443/unused?query=value#fragment",
    )
    assert worker_scoring_endpoint(worker) == httpx.URL(
        "https://worker.invalid/v1/chat/completions"
    )
    worker.get_proxy_address = lambda: "https://user:secret@worker.invalid"
    assert worker_scoring_endpoint(worker) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("artifact", [False, True])
async def test_pins_the_registered_worker_endpoint_and_refuses_a_new_process(artifact):
    artifact_path = "/artifacts/21/2-" + "a" * 64
    adapter = LoraListEntry(
        lora_name="model:trained",
        source=SourceEnum.LOCAL_PATH,
        local_path=artifact_path,
        path=artifact_path,
    )
    model = Model(
        id=4,
        name="model",
        source=SourceEnum.LOCAL_PATH,
        local_path="/models/base",
        cluster_id=8,
        owner_principal_id=2,
        meta=(
            {"post_training_artifact": {"job_id": 21, "attempt": 2, "sha256": "a" * 64}}
            if artifact
            else None
        ),
        lora_list=[adapter] if artifact else None,
    )
    instance = ModelInstance(
        id=6,
        name="instance",
        model_id=4,
        model_name="model",
        source=SourceEnum.LOCAL_PATH,
        worker_id=7,
        cluster_id=8,
        port=11000,
        state=ModelInstanceStateEnum.RUNNING,
        pid=50,
        owner_principal_id=2,
        mounted_loras=[adapter] if artifact else None,
    )
    cluster = SimpleNamespace(id=8, deleted_at=None, registration_token="private-token")
    worker = _worker()
    session = Mock()
    session.get = AsyncMock(
        side_effect=lambda _table, key: {8: cluster, 7: worker}[key]
    )

    def reset_queries():
        session.exec = AsyncMock(
            side_effect=[
                Mock(first=Mock(return_value=model)),
                Mock(first=Mock(return_value=None)),
                Mock(all=Mock(return_value=[instance])),
            ]
        )

    reset_queries()
    runtime = await resolve_runtime(session, model.id)
    assert runtime.registry_name == "model-4-6.dns"
    assert runtime.endpoint.port == 10101
    assert runtime.served_name == ("model:trained" if artifact else "model")
    assert "private-token" not in repr(runtime)

    if artifact:
        reset_queries()
        instance.mounted_loras = []
        with pytest.raises(ConflictException):
            await resolve_runtime(session, model.id)
        instance.mounted_loras = [adapter]
        reset_queries()
        adapter.local_path = "/artifacts/different"
        with pytest.raises(ConflictException) as error:
            await resolve_runtime(session, model.id)
        assert "training adapter configured" in error.value.message
        adapter.local_path = artifact_path

    expected = {
        "registry_name": runtime.registry_name,
        "generation": runtime.generation,
    }
    reset_queries()
    worker.cluster_id = 9
    with pytest.raises(ConflictException):
        await resolve_runtime(session, model.id, expected=expected)

    reset_queries()
    worker.cluster_id = 8
    instance.pid += 1
    with pytest.raises(ConflictException) as error:
        await resolve_runtime(session, model.id, expected=expected)
    assert "changed or is unavailable" in error.value.message

    reset_queries()
    instance.pid -= 1
    model.owner_principal_id = instance.owner_principal_id = 3
    with pytest.raises(ConflictException):
        await resolve_runtime(session, model.id, expected=expected)


@pytest.mark.asyncio
@pytest.mark.parametrize("response_model", ["served", "different"])
async def test_completion_uses_pinned_target_and_validates_served_model(response_model):
    config = EvaluationTaskCreate(
        name="Task",
        mode="custom",
        model_id=4,
        dataset_id=1,
        temperature=0.5,
        max_tokens=30,
        seed=11,
    )
    messages = [{"role": "user", "content": "Hello"}]
    runtime = ScoringInstance(
        httpx.URL("http://worker.invalid/v1/chat/completions"),
        "model-4-6.dns",
        "token",
        "served",
        "generation",
    )

    async def request_handler(request):
        assert request.url == runtime.endpoint
        assert request.headers[router_header_key] == runtime.registry_name
        assert request.headers["authorization"] == "Bearer token"
        assert json.loads(request.content) == {
            "model": "served",
            "messages": messages,
            "temperature": 0.5,
            "max_tokens": 30,
            "seed": 11,
            "stream": False,
        }
        return httpx.Response(
            200,
            json={
                "model": response_model,
                "choices": [{"message": {"content": "Answer"}}],
            },
        )

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(request_handler)
    ) as client:
        if response_model == "served":
            assert await complete_case(client, runtime, messages, config) == "Answer"
        else:
            with pytest.raises(ValueError, match="Unexpected response model"):
                await complete_case(client, runtime, messages, config)
