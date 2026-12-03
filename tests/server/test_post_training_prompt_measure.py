import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from gpustack.schemas.workers import WorkerStateEnum
from gpustack.server import post_training_prompt_measure as measure


def row(text):
    return {
        "messages": [
            {"role": "user", "content": text},
            {"role": "assistant", "content": "private target"},
        ],
        "facts": {"secret": "private fact"},
        "answer": "private answer",
    }


def worker(*, opted_in=True):
    return SimpleNamespace(
        state=WorkerStateEnum.READY,
        unreachable=False,
        labels={"post-training": "enabled"} if opted_in else {},
    )


@pytest.mark.asyncio
async def test_measures_only_selected_prompt_text_including_train_and_validation(
    monkeypatch,
):
    rows = [row("x" * n) for n in range(1, 61)]
    validation = [row("v" * 99)]

    async def send(**kwargs):
        assert kwargs["method"] == "POST"
        assert kwargs["max_response_bytes"] == 2048
        data = kwargs["data"]
        assert b"private" not in data and b"facts" not in data
        sample = json.loads(data)["prompts"]
        assert len(sample) == 32
        assert sample[0] == [{"role": "user", "content": "v" * 99}]
        return (
            SimpleNamespace(status=200),
            json.dumps({"counts": [len(p[0]["content"]) for p in sample]}).encode(),
        )

    monkeypatch.setattr(measure, "request_to_worker", send)
    result = await measure.measure_training_prompts(
        "grpo", "/models/m", None, rows, validation, [worker()]
    )
    assert result["max_tokens"] == 99
    assert result["p95_tokens"] == 60
    assert result["total_rows"] == 61 and result["sampled_rows"] == 32
    assert result["method"] == "runner_tokenizer"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "source, model_id, revision, opted_in, recipe",
    [
        ("huggingface", "owner/model", None, True, "opd"),
        ("modelscope", "owner/model", None, True, "opd"),
        ("local_path", "/models/m", None, False, "grpo"),
        ("local_path", "/models/m", None, True, "sft-lora"),
        ("local_path", "/etc/../secrets", None, True, "grpo"),
    ],
)
async def test_ineligible_requests_do_not_send_samples(
    monkeypatch, source, model_id, revision, opted_in, recipe
):
    send = AsyncMock()
    monkeypatch.setattr(measure, "request_to_worker", send)
    assert (
        await measure.measure_training_prompts(
            recipe,
            model_id,
            source,
            [row("x")],
            [],
            [worker(opted_in=opted_in)],
            model_revision=revision,
        )
        is None
    )
    send.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("body", [b'{"counts":[0]}', b'{"counts":[19,18]}', b'invalid'])
async def test_incomplete_counts_do_not_affect_admission(monkeypatch, body):
    send = AsyncMock(return_value=(SimpleNamespace(status=200), body))
    monkeypatch.setattr(measure, "request_to_worker", send)
    assert (
        await measure.measure_training_prompts(
            "opd",
            "owner/model",
            "huggingface",
            [row("x")],
            [],
            [worker()],
            model_revision="a" * 40,
        )
        is None
    )
    assert json.loads(send.await_args.kwargs["data"])["model_revision"] == "a" * 40
