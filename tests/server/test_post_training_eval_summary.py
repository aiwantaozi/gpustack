from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest

from gpustack import envs
from gpustack.server import post_training_eval_tasks as service
from gpustack.server.post_training_inference import InferenceTimeout

_TARGETS = [{"model_id": 1}, {"model_id": 2}]
_CUSTOM = {"mode": "custom", "scorers": ["text"], "judge": None}


def _arm(model_id, scores=None, **extra):
    output = extra.pop("output", None if scores is None else "answer")
    return {"model_id": model_id, "output": output, "scores": scores or {}} | extra


def _case(candidate, baseline, suite="custom", metadata=None):
    return {
        "suite": suite,
        "metadata": metadata or {},
        "results": [candidate, baseline],
    }


def _timeout(model_id):
    return _arm(model_id, error="Inference timed out", error_kind="timeout")


def _summarize(cases, config=_CUSTOM, targets=_TARGETS, threshold=0.9):
    return service.summarize_results(targets, config, cases, threshold=threshold)


def test_failed_cases_count_as_zero_in_the_primary_metric_only():
    cases = [
        _case(_arm(1, {"text": 1.0}), _arm(2, {"text": 1.0})),
        _case(_arm(1, {"text": 1.0}), _arm(2, {"text": 0.0})),
        _case(_timeout(1), _arm(2, {"text": 1.0})),
        _case(_timeout(1), _arm(2, {"text": 0.0})),
    ]
    summary = _summarize(cases)
    candidate, baseline = summary["models"]
    assert summary["planned_cases"] == candidate["planned_cases"] == 4
    assert candidate["scored_cases"] == 2
    assert candidate["coverage"] == 0.5
    assert candidate["scores"] == {"text": 1.0}
    assert candidate["primary_scores"] == {"text": 0.5}
    assert candidate["metric_coverage"] == {"text": 0.5}
    assert candidate["error_counts"] == {
        "timeout": 2,
        "inference_error": 0,
        "unscored": 0,
        "judge_error": 0,
    }
    assert baseline["primary_scores"] == baseline["scores"] == {"text": 0.5}
    assert summary["suites"][0]["models"][0]["primary_scores"] == {"text": 0.5}
    assert summary["incomplete"] is True


def test_paired_difference_uses_only_cases_both_models_scored():
    cases = [
        _case(_arm(1, {"text": 1.0}), _arm(2, {"text": 0.0})),
        _case(_arm(1, {"text": 1.0}), _arm(2, {"text": 1.0})),
        # One-sided failures leave the pair instead of counting as a loss.
        _case(_timeout(1), _arm(2, {"text": 1.0})),
        _case(_arm(1, {"text": 0.0}), _arm(2, error="Scorer failed", output="x")),
    ]
    comparison = _summarize(cases)["comparison"]
    assert (comparison["candidate_model_id"], comparison["baseline_model_id"]) == (
        1,
        2,
    )
    (text,) = comparison["metrics"]
    assert text["metric"] == "text"
    assert text["kind"] == "binary"
    assert text["method"] == "mcnemar_exact_newcombe"
    assert text["paired_cases"] == 2
    assert (text["baseline_mean"], text["candidate_mean"], text["diff"]) == (
        0.5,
        1.0,
        0.5,
    )
    assert (text["wins"], text["losses"], text["ties"]) == (1, 0, 1)
    assert text["p_value"] == 0.5
    assert text["ci95"][0] < 0.5 < text["ci95"][1]
    assert comparison["suites"] == [{"suite": "custom", "metrics": [text]}]


def test_continuous_scores_use_a_seeded_bootstrap_and_sign_test():
    config = _CUSTOM | {"scorers": [], "judge": {"name": "rubric"}}
    cases = [
        _case(
            _arm(
                1,
                {"judge_score": 4.0 + i % 2, "judge_pass": 1.0},
                judge={"passed": True},
            ),
            _arm(
                2,
                {"judge_score": 3.0, "judge_pass": float(i % 2)},
                judge={"passed": True},
            ),
        )
        for i in range(8)
    ]
    first = _summarize(cases, config)["comparison"]
    assert first == _summarize(cases, config)["comparison"]
    metrics = {entry["metric"]: entry for entry in first["metrics"]}
    score = metrics["judge_score"]
    assert (score["kind"], score["method"]) == ("continuous", "paired_bootstrap")
    assert score["diff"] == 1.5
    assert score["wins"] == 8 and score["sign_test_p_value"] == 1 / 256
    assert 1.0 <= score["ci95"][0] <= 1.5 <= score["ci95"][1] <= 2.0
    assert metrics["judge_pass"]["kind"] == "binary"
    assert first["seed"] == service.DEFAULT_BOOTSTRAP_SEED


def test_expected_metrics_are_reported_even_when_no_case_produced_them():
    cases = [_case(_timeout(1), _timeout(2))]
    summary = _summarize(cases)
    assert summary["models"][0]["primary_scores"] == {"text": 0.0}
    assert summary["models"][0]["coverage"] == 0.0
    (text,) = summary["comparison"]["metrics"]
    assert (text["paired_cases"], text["diff"], text["p_value"]) == (0, None, None)


def test_instruction_metrics_use_planned_instruction_weights_and_are_not_paired():
    config = {"mode": "baseline"}
    scores = {
        "prompt_level_strict_accuracy": 1.0,
        "instruction_level_strict_accuracy": 1.0,
    }
    cases = [
        _case(_arm(1, scores), _arm(2, scores), "ifeval", {"instruction_ids": ["a"]}),
        _case(_timeout(1), _arm(2, scores), "ifeval", {"instruction_ids": ["a", "b"]}),
    ]
    summary = _summarize(cases, config)
    candidate = summary["models"][0]
    assert candidate["planned_counts"] == {
        "instruction_level_strict_accuracy": 3,
        "prompt_level_strict_accuracy": 2,
    }
    assert candidate["primary_scores"] == {
        "instruction_level_strict_accuracy": round(1 / 3, 10),
        "prompt_level_strict_accuracy": 0.5,
    }
    assert [entry["metric"] for entry in summary["comparison"]["metrics"]] == [
        "prompt_level_strict_accuracy"
    ]


def test_metrics_only_count_suites_that_report_them():
    config = {"mode": "baseline"}
    cases = [
        _case(_arm(1, {"accuracy": 1.0}), _arm(2, {"accuracy": 0.0}), "gsm8k"),
        _case(_arm(1, {"other": 1.0}), _arm(2, {"other": 1.0}), "other"),
    ]
    candidate = _summarize(cases, config)["models"][0]
    assert candidate["planned_counts"] == {"accuracy": 1, "other": 1}
    assert candidate["primary_scores"] == {"accuracy": 1.0, "other": 1.0}


@pytest.mark.parametrize(
    "threshold, incomplete", [(0.9, True), (0.75, False), (0.0, False)]
)
def test_incomplete_follows_the_configured_coverage_threshold(threshold, incomplete):
    cases = [_case(_arm(1, {"text": 1.0}), _arm(2, {"text": 1.0})) for _ in range(3)]
    cases.append(_case(_timeout(1), _arm(2, {"text": 1.0})))
    summary = _summarize(cases, threshold=threshold)
    assert summary["models"][0]["coverage"] == 0.75
    assert summary["coverage_threshold"] == threshold
    assert summary["incomplete"] is incomplete


def test_judge_failures_lower_judge_coverage_without_dropping_rule_scores():
    config = _CUSTOM | {"judge": {"name": "rubric"}}
    judged = {"text": 1.0, "judge_score": 5.0, "judge_pass": 1.0}
    cases = [
        _case(
            _arm(1, judged, judge={"passed": True}),
            _arm(2, judged, judge={"passed": True}),
        ),
        _case(
            _arm(1, {"text": 1.0}, judge_error="bad"),
            _arm(2, judged, judge={"passed": True}),
        ),
    ]
    summary = _summarize(cases, config)
    candidate = summary["models"][0]
    assert candidate["coverage"] == 1.0
    assert candidate["metric_coverage"]["judge_score"] == 0.5
    assert candidate["judge_error_cases"] == 1
    assert candidate["error_counts"]["judge_error"] == 0
    assert summary["incomplete"] is True
    assert summary["judge_paired_cases"] == 1


@pytest.mark.parametrize(
    "result, kind",
    [
        ({"output": None, "error": "HTTP 500"}, "inference_error"),
        ({"output": "x", "error": "Scorer failed"}, "unscored"),
        ({"output": "x", "judge_error": "Judge timed out"}, "judge_error"),
        ({"output": None, "error": "slow", "error_kind": "timeout"}, "timeout"),
    ],
)
def test_error_causes_are_classified_for_results_without_a_kind(result, kind):
    arms = [{"model_id": 1, "scores": {}} | result]
    summary = service._model_summaries(_TARGETS[:1], has_judge=True)
    service._update_arm_summaries(summary, arms, 1)
    assert summary[0]["error_counts"][kind] == 1
    assert summary[0]["error_cases"] == 1


def test_legacy_summary_gains_planned_fields_while_running():
    arm = {
        "model_id": 1,
        "scored_cases": 0,
        "error_cases": 0,
        "scores": {},
        "score_counts": {},
    }
    summary = {
        "models": [dict(arm)],
        "suites": [
            {"suite": "s", "case_count": 2, "completed_cases": 0, "models": [arm]}
        ],
        "paired_cases": 0,
    }
    suites = {"s": summary["suites"][0]}
    service._apply_case(
        summary,
        suites,
        "s",
        {},
        [_timeout(1)],
        count_outputs=True,
    )
    service._derive_summary(summary, ["text"])
    model = summary["models"][0]
    assert model["planned_cases"] == 2
    assert model["error_counts"]["timeout"] == 1
    assert model["primary_scores"] == {"text": 0.0}


@pytest.mark.asyncio
@pytest.mark.parametrize("retries", [0, 2])
async def test_transient_inference_failures_are_retried_within_the_bound(
    monkeypatch, retries
):
    monkeypatch.setattr(envs, "POST_TRAINING_EVAL_RETRIES", retries)
    complete = AsyncMock(side_effect=httpx.RemoteProtocolError("dropped"))
    monkeypatch.setattr(service, "complete_case", complete)
    with pytest.raises(httpx.RemoteProtocolError):
        await service._complete_with_retry(None, None, [], None)
    assert complete.await_count == retries + 1


@pytest.mark.asyncio
async def test_stalled_generation_is_recorded_as_a_timeout(monkeypatch):
    monkeypatch.setattr(envs, "POST_TRAINING_EVAL_RETRIES", 0)
    monkeypatch.setattr(
        service,
        "complete_case",
        AsyncMock(side_effect=InferenceTimeout("Inference stalled: no new tokens")),
    )
    case = SimpleNamespace(messages=[])
    result = await service._evaluate_target(
        None, None, None, case, {"model_id": 3}, None
    )
    assert result == {
        "model_id": 3,
        "output": None,
        "scores": {},
        "error": "Inference stalled: no new tokens",
        "error_kind": "timeout",
    }
