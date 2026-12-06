import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import httpx
import pytest

from gpustack import envs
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
    InferenceTimeout,
    buffered_read_timeout,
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
async def test_completion_uses_pinned_target_and_validates_served_model(
    response_model, monkeypatch
):
    monkeypatch.setattr(envs, "POST_TRAINING_EVAL_STREAM", False)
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


_RUNTIME = ScoringInstance(
    httpx.URL("http://worker.invalid/v1/chat/completions"),
    "model-4-6.dns",
    "token",
    "served",
    "generation",
)
_CONFIG = EvaluationTaskCreate(
    name="Task", mode="custom", model_id=4, dataset_id=1, max_tokens=4096
)
_MESSAGES = [{"role": "user", "content": "Hello"}]


def _sse(*deltas, model="served"):
    return [
        b"data: "
        + json.dumps({"model": model, "choices": [{"delta": delta}]}).encode()
        + b"\n\n"
        for delta in deltas
    ]


def _streaming(events, delay=0.0, *, hang_after=None):
    async def body():
        for index, event in enumerate(events):
            if hang_after is not None and index == hang_after:
                await asyncio.sleep(60)
            await asyncio.sleep(delay)
            # Split events across reads so the parser must reassemble lines.
            yield event[:7]
            yield event[7:]
        yield b"data: [DONE]\n\n"

    return httpx.Response(
        200, headers={"content-type": "text/event-stream"}, content=body()
    )


@pytest.fixture
def fast_timeouts(monkeypatch):
    monkeypatch.setattr(envs, "POST_TRAINING_EVAL_STREAM", True)
    monkeypatch.setattr(envs, "POST_TRAINING_EVAL_FIRST_TOKEN_TIMEOUT", 0.3)
    monkeypatch.setattr(envs, "POST_TRAINING_EVAL_IDLE_TIMEOUT", 0.15)
    monkeypatch.setattr(envs, "POST_TRAINING_EVAL_TIMEOUT_MAX", 5.0)


async def _complete(handler):
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        return await complete_case(client, _RUNTIME, _MESSAGES, _CONFIG)


@pytest.mark.asyncio
async def test_streamed_generation_outlives_the_idle_timeout_while_tokens_flow(
    fast_timeouts,
):
    requests = []

    def handler(request):
        requests.append(json.loads(request.content))
        # Twelve tokens 0.05s apart outlast both the 0.15s idle and the 0.3s
        # first-token budget, but no gap between tokens exceeds the idle one.
        thinking = [{"reasoning_content": "step "}] * 10
        return _streaming(_sse(*thinking, {"content": "An"}, {"content": "swer"}), 0.05)

    assert await _complete(handler) == "Answer"
    assert requests[0]["stream"] is True


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "hang_after, message",
    [(0, "no tokens within 0.3s"), (2, "no new tokens for 0.15s")],
)
async def test_streamed_generation_fails_when_tokens_stop(
    fast_timeouts, hang_after, message
):
    def handler(_request):
        return _streaming(
            _sse({"content": "a"}, {"content": "b"}, {"content": "c"}),
            hang_after=hang_after,
        )

    with pytest.raises(InferenceTimeout, match=message):
        await _complete(handler)


@pytest.mark.asyncio
async def test_streamed_generation_is_capped_by_the_hard_ceiling(
    fast_timeouts, monkeypatch
):
    monkeypatch.setattr(envs, "POST_TRAINING_EVAL_TIMEOUT_MAX", 0.2)

    def handler(_request):
        return _streaming(_sse(*[{"content": "x"}] * 20), 0.05)

    with pytest.raises(InferenceTimeout, match="0.2s time budget"):
        await _complete(handler)


@pytest.mark.asyncio
async def test_streamed_chunks_must_come_from_the_pinned_model(fast_timeouts):
    def handler(_request):
        return _streaming(_sse({"content": "a"}, model="other"))

    with pytest.raises(ValueError, match="Unexpected response model"):
        await _complete(handler)


@pytest.mark.asyncio
async def test_rejected_stream_falls_back_to_a_max_tokens_read_timeout(
    fast_timeouts, monkeypatch
):
    monkeypatch.setattr(envs, "POST_TRAINING_EVAL_TIMEOUT_BASE", 60)
    monkeypatch.setattr(envs, "POST_TRAINING_EVAL_TIMEOUT_PER_TOKEN", 0.1)
    monkeypatch.setattr(envs, "POST_TRAINING_EVAL_TIMEOUT_MIN", 90)
    monkeypatch.setattr(envs, "POST_TRAINING_EVAL_TIMEOUT_MAX", 1800)
    seen = []

    def handler(request):
        payload = json.loads(request.content)
        seen.append((payload["stream"], request.extensions["timeout"]["read"]))
        if payload["stream"]:
            return httpx.Response(400, json={"error": "stream unsupported"})
        return httpx.Response(
            200,
            json={"model": "served", "choices": [{"message": {"content": "ok"}}]},
        )

    assert await _complete(handler) == "ok"
    assert seen[0][0] is True
    assert seen[1] == (False, 60 + 4096 * 0.1)


@pytest.mark.asyncio
async def test_endpoint_ignoring_the_stream_flag_still_returns_its_body(
    fast_timeouts,
):
    def handler(_request):
        return httpx.Response(
            200,
            json={"model": "served", "choices": [{"message": {"content": "ok"}}]},
        )

    assert await _complete(handler) == "ok"


@pytest.mark.parametrize(
    "max_tokens, expected", [(1, 90), (1024, 162.4), (8192, 879.2), (100000, 1800)]
)
def test_buffered_read_timeout_scales_with_max_tokens_within_bounds(
    monkeypatch, max_tokens, expected
):
    monkeypatch.setattr(envs, "POST_TRAINING_EVAL_TIMEOUT_BASE", 60)
    monkeypatch.setattr(envs, "POST_TRAINING_EVAL_TIMEOUT_PER_TOKEN", 0.1)
    monkeypatch.setattr(envs, "POST_TRAINING_EVAL_TIMEOUT_MIN", 90)
    monkeypatch.setattr(envs, "POST_TRAINING_EVAL_TIMEOUT_MAX", 1800)
    assert buffered_read_timeout(max_tokens) == pytest.approx(expected)
