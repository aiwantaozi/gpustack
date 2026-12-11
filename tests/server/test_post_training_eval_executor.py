from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from gpustack.server import post_training_eval_tasks as service
from gpustack.server.post_training_scoring_sandbox import (
    ScorerCrashed,
    ScorerError,
    ScorerTimeout,
)


def _case(suite):
    return SimpleNamespace(
        id=1,
        case_key=f"{suite}:0",
        suite=suite,
        messages=[{"role": "user", "content": "What is 2 + 2?"}],
        reference={"answer": "4"},
        case_metadata={},
    )


@pytest.mark.asyncio
async def test_baseline_scoring_uses_sandbox():
    sandbox = SimpleNamespace(call=AsyncMock(return_value={"accuracy": 1.0}))
    config = SimpleNamespace(mode="baseline", judge=None)
    case = _case("math-500")
    result = await service._score_output(
        sandbox, config, case, {"model_id": 1, "output": "4", "scores": {}}
    )
    assert result["scores"] == {"accuracy": 1.0}
    sandbox.call.assert_awaited_once_with(
        "baseline_score",
        {
            "id": case.case_key,
            "suite": case.suite,
            "messages": case.messages,
            "reference": case.reference,
            "metadata": case.case_metadata,
        },
        "4",
    )


@pytest.mark.asyncio
async def test_math_scoring_timeout_is_an_incorrect_answer():
    sandbox = SimpleNamespace(call=AsyncMock(side_effect=ScorerTimeout()))
    result = await service._score_output(
        sandbox,
        SimpleNamespace(mode="baseline", judge=None),
        _case("math-500"),
        {"model_id": 1, "output": "4", "scores": {}},
    )
    assert result == {"model_id": 1, "output": "4", "scores": {"accuracy": 0.0}}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "suite, failure",
    [
        ("gsm8k", ScorerTimeout()),
        ("ifeval", ScorerCrashed()),
        ("math-500", ScorerCrashed()),
        ("gsm8k", ScorerError("ValueError")),
    ],
)
async def test_failed_baseline_scoring_leaves_the_output_unscored(suite, failure):
    sandbox = SimpleNamespace(call=AsyncMock(side_effect=failure))
    result = await service._score_output(
        sandbox,
        SimpleNamespace(mode="baseline", judge=None),
        _case(suite),
        {"model_id": 1, "output": "4", "scores": {}},
    )
    assert result == {
        "model_id": 1,
        "output": "4",
        "scores": {},
        "error": "Scorer failed for this case",
        "error_kind": "unscored",
    }


@pytest.mark.asyncio
async def test_custom_scoring_uses_sandbox():
    sandbox = SimpleNamespace(call=AsyncMock(return_value={"numeric": 1.0}))
    case = SimpleNamespace(id=1, reference="4")
    result = await service._score_output(
        sandbox,
        SimpleNamespace(mode="custom", scorers=["numeric"], judge=None),
        case,
        {"model_id": 1, "output": "4", "scores": {}},
    )
    assert result["scores"] == {"numeric": 1.0}
    sandbox.call.assert_awaited_once_with("custom_scores", "4", "4", ["numeric"])
