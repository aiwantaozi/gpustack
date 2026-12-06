from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from gpustack.api.exceptions import ConflictException
from gpustack.routes import post_training_candidates as routes
from gpustack.schemas.post_training import PostTrainingDatasetCreate
from gpustack.server.post_training_candidates import HeldOutCase, case_digest
from gpustack.server.post_training_evaluation import evaluation_page


def _case(**metadata):
    return HeldOutCase([{"role": "user", "content": "What is 1 + 1?"}], "2", **metadata)


def _result(correct, **values):
    return {"output": "2" if correct else "3", "correct": correct, **values}


def test_report_compares_one_based_cases_and_keeps_unfiltered_aggregates():
    protected = _case(method="numeric", critical=True, group="arithmetic")
    ordinary = _case(method="numeric", group="arithmetic")
    legacy = _case(method="text")
    report = evaluation_page(
        [protected, ordinary, legacy],
        [
            _result(True, metrics={"answer_extracted": 1}, latency_ms=8),
            _result(False, metrics={"answer_extracted": 0}, latency_ms=20),
            _result(True),
        ],
        [
            _result(False, metrics={"answer_extracted": 1}, latency_ms=10),
            _result(True, metrics={"answer_extracted": 1}, latency_ms=30),
            _result(False),
        ],
        offset=1,
        limit=1,
        outcome="failed",
    )
    assert report.total == 2 and report.cases[0].index == 3
    assert report.cases[0].baseline.latency_ms is None
    assert report.critical_regressions == 1
    group = report.groups[0]
    assert group.name == "arithmetic"
    assert (group.total, group.regressions, group.improvements) == (2, 1, 1)
    assert group.baseline_metrics == {"answer_extracted": 0.5, "latency_p50_ms": 14}
    assert group.candidate_metrics == {"answer_extracted": 1, "latency_p50_ms": 20}
    assert [summary.name for summary in report.methods] == ["numeric", "text"]


def test_protected_loss_blocks_release_even_as_overall_score_rises():
    baseline = [_result(True)] + [_result(False)] * 29
    candidate = [_result(False)] + [_result(True)] * 29
    state = SimpleNamespace(
        baseline_evidence=dict(
            case_digest="same", results=baseline, critical_cases=[1]
        ),
        candidate_evidence=dict(
            case_digest="same", results=candidate, critical_cases=[1]
        ),
    )
    comparison = routes._comparison(state)
    assert comparison["critical_regressions"] == 1 and not comparison["passed"]
    assert (comparison["baseline_correct"], comparison["candidate_correct"]) == (1, 29)
    state.baseline_evidence.pop("critical_cases")
    state.candidate_evidence.pop("critical_cases")
    assert routes._comparison(state)["passed"]


@pytest.mark.asyncio
async def test_paired_report_can_read_prior_evidence_and_rejects_changed_cases(
    monkeypatch,
):
    cases = [_case(method="text")]
    result = _result(True)
    snapshot = dict(case_digest=case_digest(cases), results=[result])
    candidate = SimpleNamespace(
        baseline_evidence=snapshot, candidate_evidence=snapshot, version=4
    )
    monkeypatch.setattr(routes, "_visible_job", AsyncMock())
    monkeypatch.setattr(routes, "_cluster", AsyncMock())
    monkeypatch.setattr(routes, "_candidate", AsyncMock(return_value=candidate))
    monkeypatch.setattr(routes, "_cases", AsyncMock(return_value=cases))
    report = await routes.get_candidate_evaluation(1, None, None, version=4)
    assert report.total == 1
    assert report.cases[0].baseline.output == "2"
    assert report.cases[0].baseline.metrics == {}
    with pytest.raises(ConflictException) as error:
        await routes.get_candidate_evaluation(1, None, None, version=3)
    assert "Candidate changed" in error.value.message
    snapshot["case_digest"] = "different"
    with pytest.raises(ConflictException):
        await routes.get_candidate_evaluation(1, None, None)


def test_held_out_metadata_uses_the_dataset_shape():
    messages = [{"role": "user", "content": "What is 1 + 1?"}]
    dataset = PostTrainingDatasetCreate(
        name="fixture",
        rows=[{"messages": messages}],
        evaluation_rows=[
            {
                "messages": messages,
                "answer": "2",
                "evaluation_method": "numeric",
                "group": " arithmetic ",
                "critical": True,
            }
        ],
    )
    row = dataset.evaluation_rows[0]
    assert row.group == "arithmetic" and row.critical
    assert row.evaluation_method == "numeric"
