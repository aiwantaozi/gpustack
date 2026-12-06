"""Resolve standalone evaluation targets through the authenticated worker proxy."""

import asyncio
import json
import re
from contextlib import aclosing
from dataclasses import asdict, dataclass
from pathlib import PurePosixPath

import httpx
from sqlmodel import col, select
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack import envs
from gpustack.api.exceptions import ConflictException, NotFoundException
from gpustack.api.tenant import TenantContext, tenant_list_conditions
from gpustack.gateway.utils import router_header_key
from gpustack.schemas.clusters import Cluster
from gpustack.schemas.config import ModelInstanceProxyModeEnum
from gpustack.schemas.models import (
    Model,
    ModelBase,
    ModelInstance,
    ModelInstanceStateEnum,
    is_llm_model,
    servable_instances,
)
from gpustack.schemas.post_training_candidates import PostTrainingCandidate
from gpustack.schemas.post_training_eval_tasks import EvaluationTaskCreate
from gpustack.schemas.workers import Worker, WorkerStateEnum
from gpustack.server.post_training_candidates import (
    ScoringInstance,
    document_digest,
)
from gpustack.utils.model_instance_workers import (
    ModelInstanceEndpoint,
    model_instance_endpoints,
)

_MODEL_FIELDS = set(ModelBase.model_fields) - {
    "ready_replicas",
    "replicas",
    "description",
    "meta",
    "access_policy",
    "scaling_schedule",
}


@dataclass(frozen=True)
class ChatCompletionOptions:
    temperature: float
    max_tokens: int
    seed: int
    response_format: dict | None = None


def worker_scoring_endpoint(worker: Worker) -> httpx.URL | None:
    """Use the authenticated worker proxy for both direct and tunnel workers."""
    if worker.proxy_mode == ModelInstanceProxyModeEnum.TUNNEL:
        endpoint_base = worker.get_proxy_address()
        if not endpoint_base:
            return None
        url = httpx.URL(endpoint_base)
    else:
        address = worker.get_dial_address()
        if not address or not worker.port:
            return None
        url = httpx.URL(scheme="http", host=address, port=worker.port)
    if url.scheme not in ("http", "https") or not url.host or url.userinfo:
        return None
    return url.copy_with(path="/v1/chat/completions", query=None, fragment=None)


def _generation(
    model: Model,
    instance: ModelInstance,
    endpoint: ModelInstanceEndpoint,
    served_name: str,
) -> str:
    return document_digest(
        {
            "model": model.model_dump(mode="json", include=_MODEL_FIELDS),
            "instance": instance.model_dump(
                mode="json",
                include={
                    "pid",
                    "restart_count",
                    "last_restart_time",
                    "resolved_path",
                    "backend_version",
                    "mounted_loras",
                    "model_config_snapshot",
                    "created_at",
                },
            ),
            "endpoint": asdict(endpoint),
            "served_name": served_name,
        }
    )


async def resolve_runtime(
    session: AsyncSession,
    model_id: int,
    *,
    expected: dict | None = None,
    ctx: TenantContext | None = None,
) -> ScoringInstance:
    """Select a live chat deployment or revalidate its pinned generation."""
    conditions = tenant_list_conditions(ctx, Model) if ctx is not None else []
    model = (
        await session.exec(
            select(Model).where(
                Model.id == model_id,
                col(Model.deleted_at).is_(None),
                *conditions,
            )
        )
    ).first()
    if model is None:
        raise NotFoundException(message=f"Model {model_id} is unavailable")
    if not is_llm_model(model):
        raise ConflictException(
            message=f"Model {model_id} does not support chat evaluation"
        )
    cluster = await session.get(Cluster, model.cluster_id) if model.cluster_id else None
    if (
        cluster is None
        or cluster.deleted_at is not None
        or not cluster.registration_token
    ):
        raise ConflictException(message=f"Model {model_id} has no available cluster")

    candidate = (
        await session.exec(
            select(PostTrainingCandidate).where(
                PostTrainingCandidate.model_id == model_id,
                PostTrainingCandidate.owner_principal_id == model.owner_principal_id,
                col(PostTrainingCandidate.deleted_at).is_(None),
            )
        )
    ).first()
    adapter_path = (
        candidate.adapter_path if candidate else _artifact_adapter_path(model)
    )
    served_name = f"{model.name}:trained" if adapter_path else model.name
    instances = (
        await session.exec(
            select(ModelInstance)
            .where(
                ModelInstance.model_id == model_id,
                ModelInstance.cluster_id == cluster.id,
                ModelInstance.owner_principal_id == model.owner_principal_id,
                ModelInstance.state == ModelInstanceStateEnum.RUNNING,
                col(ModelInstance.deleted_at).is_(None),
            )
            .order_by(col(ModelInstance.id))
        )
    ).all()
    for instance in servable_instances(model, instances):
        if adapter_path and not any(
            item.lora_name == served_name and item.path == adapter_path
            for item in (instance.mounted_loras or [])
        ):
            continue
        for endpoint in model_instance_endpoints(instance):
            registry_name = f"{endpoint.registry_name}.dns"
            if expected and registry_name != expected["registry_name"]:
                continue
            generation = _generation(model, instance, endpoint, served_name)
            if expected and generation != expected["generation"]:
                break
            worker = await session.get(Worker, endpoint.worker_id)
            url = _available_worker_endpoint(worker, cluster.id)
            if url is not None:
                return ScoringInstance(
                    url,
                    registry_name,
                    cluster.registration_token,
                    served_name,
                    generation,
                )
    message = (
        "changed or is unavailable" if expected else "has no ready chat deployment"
    )
    raise ConflictException(message=f"Model {model_id} {message}")


def _artifact_adapter_path(model: Model) -> str | None:
    artifact = (model.meta or {}).get("post_training_artifact")
    if not isinstance(artifact, dict):
        return None
    job_id = artifact.get("job_id")
    attempt = artifact.get("attempt")
    digest = artifact.get("sha256")
    if (
        type(job_id) is not int
        or job_id <= 0
        or type(attempt) is not int
        or attempt <= 0
        or not isinstance(digest, str)
        or not re.fullmatch(r"[a-f0-9]{64}", digest)
    ):
        raise ConflictException(
            message=f"Model {model.id} has invalid training provenance"
        )
    expected = (str(job_id), f"{attempt}-{digest}")
    for adapter in model.lora_list or []:
        if (
            adapter.lora_name in ("trained", f"{model.name}:trained")
            and adapter.local_path
            and PurePosixPath(adapter.local_path).parts[-2:] == expected
        ):
            return adapter.local_path
    raise ConflictException(
        message=f"Model {model.id} no longer has its training adapter configured"
    )


def _available_worker_endpoint(
    worker: Worker | None, cluster_id: int
) -> httpx.URL | None:
    if (
        worker is None
        or worker.deleted_at is not None
        or worker.cluster_id != cluster_id
        or worker.state != WorkerStateEnum.READY
        or worker.unreachable
    ):
        return None
    return worker_scoring_endpoint(worker)


_MAX_LINE_BYTES = 1024**2
_MAX_OUTPUT_CHARS = 32 * 1024
_CONNECT_TIMEOUT = 30.0


class InferenceTimeout(TimeoutError):
    """A completion stalled or exceeded its time budget."""


def buffered_read_timeout(max_tokens: int) -> float:
    """Time budget for a completion that cannot report token progress.

    Args:
        max_tokens: The request's generation limit.

    Returns:
        ``BASE + max_tokens * PER_TOKEN`` seconds clamped to the configured
        minimum and maximum.
    """
    budget = (
        envs.POST_TRAINING_EVAL_TIMEOUT_BASE
        + max_tokens * envs.POST_TRAINING_EVAL_TIMEOUT_PER_TOKEN
    )
    return min(
        envs.POST_TRAINING_EVAL_TIMEOUT_MAX,
        max(envs.POST_TRAINING_EVAL_TIMEOUT_MIN, budget),
    )


async def complete_case(
    client: httpx.AsyncClient,
    runtime: ScoringInstance,
    messages: list[dict],
    config: EvaluationTaskCreate | ChatCompletionOptions,
) -> str:
    """Execute one bounded chat completion on the selected worker instance.

    The completion streams so that a long generation is limited by token
    progress instead of a fixed wall clock. An endpoint that rejects streaming
    is retried once without it under a ``max_tokens``-scaled read timeout.

    Raises:
        InferenceTimeout: No token arrived within the idle budget, or the
            request exceeded its overall budget.
    """
    payload = {
        "model": runtime.served_name,
        "messages": messages,
        "temperature": config.temperature,
        "max_tokens": config.max_tokens,
        "seed": config.seed,
        "stream": envs.POST_TRAINING_EVAL_STREAM,
    }
    if isinstance(config, ChatCompletionOptions) and config.response_format is not None:
        payload["response_format"] = config.response_format
    if payload["stream"]:
        try:
            return await _streamed_completion(client, runtime, payload)
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code not in (400, 422):
                raise
        payload["stream"] = False
    return await _buffered_completion(client, runtime, payload)


def _request(client: httpx.AsyncClient, runtime: ScoringInstance, payload, timeout):
    return client.stream(
        "POST",
        runtime.endpoint,
        headers={
            "Authorization": f"Bearer {runtime.registration_token}",
            router_header_key: runtime.registry_name,
        },
        json=payload,
        timeout=httpx.Timeout(timeout, connect=_CONNECT_TIMEOUT),
    )


async def _buffered_completion(
    client: httpx.AsyncClient, runtime: ScoringInstance, payload: dict
) -> str:
    budget = buffered_read_timeout(payload["max_tokens"])
    try:
        async with (
            asyncio.timeout(budget),
            _request(client, runtime, payload, budget) as response,
        ):
            response.raise_for_status()
            body = await _read_body(response)
    except TimeoutError as exc:
        raise InferenceTimeout(
            f"Inference exceeded the {budget:g}s time budget"
        ) from exc
    return _completion_content(body, runtime)


async def _streamed_completion(
    client: httpx.AsyncClient, runtime: ScoringInstance, payload: dict
) -> str:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + envs.POST_TRAINING_EVAL_TIMEOUT_MAX
    idle = envs.POST_TRAINING_EVAL_IDLE_TIMEOUT
    first = envs.POST_TRAINING_EVAL_FIRST_TOKEN_TIMEOUT
    socket_timeout = max(first, idle)
    progressed = False
    try:
        async with asyncio.timeout_at(min(loop.time() + first, deadline)) as budget:
            async with _request(client, runtime, payload, socket_timeout) as response:
                response.raise_for_status()
                content_type = response.headers.get("content-type", "")
                if not content_type.startswith("text/event-stream"):
                    # The endpoint ignored the stream flag and sent one body.
                    return _completion_content(await _read_body(response), runtime)
                parts: list[str] = []
                size = 0
                received = False
                async with aclosing(_sse_data(response)) as events:
                    async for data in events:
                        if data == "[DONE]":
                            break
                        text, active = _stream_delta(json.loads(data), runtime)
                        received = True
                        if text:
                            size += len(text)
                            if size > _MAX_OUTPUT_CHARS:
                                raise ValueError("Invalid completion content")
                            parts.append(text)
                        if active:
                            progressed = True
                            budget.reschedule(min(loop.time() + idle, deadline))
    except TimeoutError as exc:
        if loop.time() >= deadline:
            message = (
                "Inference exceeded the "
                f"{envs.POST_TRAINING_EVAL_TIMEOUT_MAX:g}s time budget"
            )
        elif progressed:
            message = f"Inference stalled: no new tokens for {idle:g}s"
        else:
            message = f"Inference produced no tokens within {first:g}s"
        raise InferenceTimeout(message) from exc
    if not received:
        raise ValueError("Completion stream was empty")
    return _validated_output("".join(parts))


def _stream_delta(chunk, runtime: ScoringInstance) -> tuple[str, bool]:
    """Return the chunk's answer text and whether it carried any new tokens."""
    if not isinstance(chunk, dict) or chunk.get("model") != runtime.served_name:
        raise ValueError("Unexpected response model")
    if chunk.get("error"):
        raise ValueError("Completion stream reported an error")
    choices = chunk.get("choices") or []
    if not choices:
        return "", False
    delta = choices[0].get("delta") or {}
    text = delta.get("content") or ""
    if not isinstance(text, str):
        raise ValueError("Invalid completion content")
    reasoning = delta.get("reasoning_content") or delta.get("reasoning")
    return text, bool(text or reasoning)


async def _sse_data(response: httpx.Response):
    """Yield the ``data`` field of each server-sent event line."""
    buffer = bytearray()
    async for chunk in response.aiter_bytes():
        buffer.extend(chunk)
        while (end := buffer.find(b"\n")) >= 0:
            line = bytes(buffer[:end]).rstrip(b"\r")
            del buffer[: end + 1]
            if line.startswith(b"data:"):
                yield line[5:].strip().decode("utf-8")
        if len(buffer) > _MAX_LINE_BYTES:
            raise ValueError("Completion stream line exceeded 1 MiB")
    line = bytes(buffer).strip()
    if line.startswith(b"data:"):
        yield line[5:].strip().decode("utf-8")


async def _read_body(response: httpx.Response) -> bytes:
    body = bytearray()
    async for chunk in response.aiter_bytes():
        if len(body) + len(chunk) > 1024**2:
            raise ValueError("Completion exceeded 1 MiB")
        body.extend(chunk)
    return bytes(body)


def _completion_content(body: bytes, runtime: ScoringInstance) -> str:
    completion = json.loads(body)
    if (
        not isinstance(completion, dict)
        or completion.get("model") != runtime.served_name
    ):
        raise ValueError("Unexpected response model")
    return _validated_output(completion["choices"][0]["message"]["content"])


def _validated_output(output) -> str:
    if not isinstance(output, str) or len(output) > _MAX_OUTPUT_CHARS:
        raise ValueError("Invalid completion content")
    output.encode("utf-8")
    return output
