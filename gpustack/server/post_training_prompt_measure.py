"""Measure submitted online prompts with the tokenizer in a training Worker's runner."""

import json
import math

import aiohttp

from gpustack.schemas.post_training_prompts import (
    MAX_PROMPT_BYTES,
    MAX_PROMPT_ROWS,
    PromptMeasurementRequest,
    PromptTokenCounts,
)
from gpustack.schemas.workers import Worker, WorkerStateEnum
from gpustack.server.worker_request import request_to_worker
from gpustack.utils.post_training import is_training_worker


def _sample(rows, validation_rows) -> list[list[dict]]:
    # Sample evenly spaced ranks by text length, including the longest text.
    # The reported quantiles use measured token counts for the sampled rows.
    ranked = []
    for row in (*rows, *validation_rows):
        messages = row["messages"]
        if messages and messages[-1]["role"] == "assistant":
            messages = messages[:-1]
        if not messages:
            return []
        prompt = [{"role": m["role"], "content": m["content"]} for m in messages]
        ranked.append((sum(len(m["content"]) for m in prompt), prompt))
    ranked.sort(key=lambda item: item[0], reverse=True)
    count = min(len(ranked), MAX_PROMPT_ROWS)
    while count:
        stride_denominator = max(1, count - 1)
        prompts = [
            ranked[i * (len(ranked) - 1) // stride_denominator][1] for i in range(count)
        ]
        if (
            len(json.dumps(prompts, ensure_ascii=False, separators=(",", ":")).encode())
            <= MAX_PROMPT_BYTES - 2048
        ):
            return prompts
        count //= 2  # Re-sample all strata under the payload budget.
    return []


async def measure_training_prompts(
    recipe: str,
    model_id: str,
    model_source: str | None,
    rows: list[dict],
    validation_rows: list[dict],
    workers: list[Worker],
    *,
    model_revision: str | None = None,
    total_rows: int | None = None,
) -> dict | None:
    if recipe not in ("grpo", "agentic-grpo", "opd"):
        return None
    source = model_source or (
        "local_path" if model_id.startswith("/") else "huggingface"
    )
    if source == "modelscope" or (source == "huggingface" and not model_revision):
        return None
    worker = next(
        (
            w
            for w in workers
            if is_training_worker(w)
            and w.state == WorkerStateEnum.READY
            and not w.unreachable
        ),
        None,
    )
    if worker is None:
        return None
    prompts = _sample(rows, validation_rows)
    if not prompts:
        return None
    try:
        request = PromptMeasurementRequest(
            recipe=recipe,
            model_id=model_id,
            model_source=source,
            model_revision=model_revision if source == "huggingface" else None,
            prompts=prompts,
        )
        async with (
            aiohttp.ClientSession(trust_env=True) as proxy,
            aiohttp.ClientSession() as direct,
        ):
            response, body = await request_to_worker(
                worker=worker,
                method="POST",
                path="post-training/measure-prompts",
                data=request.model_dump_json().encode(),
                proxy_client=proxy,
                no_proxy_client=direct,
                headers={
                    "Content-Type": "application/json",
                    "Accept-Encoding": "identity",
                },
                timeout=aiohttp.ClientTimeout(total=18, sock_connect=1),
                max_response_bytes=2048,
                raise_on_error=False,
            )
        if response.status != 200 or not body:
            return None
        counts = sorted(PromptTokenCounts.model_validate_json(body).counts)
    except (ValueError, OSError, aiohttp.ClientError):
        return None
    if len(counts) != len(prompts):
        return None
    return {
        "max_tokens": counts[-1],
        "p95_tokens": counts[math.ceil(len(counts) * 0.95) - 1],
        "sampled_rows": len(counts),
        "total_rows": (
            len(rows) + len(validation_rows) if total_rows is None else total_rows
        ),
        "method": "runner_tokenizer",
        "model_revision": request.model_revision,
    }
