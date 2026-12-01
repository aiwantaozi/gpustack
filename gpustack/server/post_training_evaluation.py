"""Read and aggregate paired, stored post-training evaluation results."""

from collections import defaultdict
from statistics import mean, median

from gpustack.schemas.post_training_candidates import (
    CandidateEvaluationCase,
    CandidateEvaluationPublic,
    CandidateEvaluationResult,
    CandidateEvaluationSummary,
    EvaluationOutcome,
)


def _matches_outcome(case: CandidateEvaluationCase, outcome: EvaluationOutcome) -> bool:
    match outcome:
        case "regressed":
            return case.baseline.correct and not case.candidate.correct
        case "improved":
            return case.candidate.correct and not case.baseline.correct
        case "failed":
            return not case.candidate.correct
        case _:
            return True


def _arm_metrics(results: list[CandidateEvaluationResult]) -> dict[str, float]:
    values = defaultdict(list)
    latencies = []
    for result in results:
        for name, value in result.metrics.items():
            values[name].append(value)
        if result.latency_ms is not None:
            latencies.append(result.latency_ms)
    metrics = {name: mean(measurements) for name, measurements in values.items()}
    if latencies:
        metrics["latency_p50_ms"] = median(latencies)
    return metrics


def _summaries(groups) -> list[CandidateEvaluationSummary]:
    return [
        CandidateEvaluationSummary(
            name=name,
            total=len(cases),
            baseline_correct=sum(case.baseline.correct for case in cases),
            candidate_correct=sum(case.candidate.correct for case in cases),
            regressions=sum(_matches_outcome(case, "regressed") for case in cases),
            improvements=sum(_matches_outcome(case, "improved") for case in cases),
            baseline_metrics=_arm_metrics([case.baseline for case in cases]),
            candidate_metrics=_arm_metrics([case.candidate for case in cases]),
        )
        for name, cases in sorted(groups.items())
    ]


def evaluation_page(
    cases, baseline, candidate, *, offset: int, limit: int, outcome: EvaluationOutcome
) -> CandidateEvaluationPublic:
    if len(cases) != len(baseline) or len(cases) != len(candidate):
        raise ValueError("Each held-out case must have a result from both deployments")
    methods = defaultdict(list)
    groups = defaultdict(list)
    selected = []
    critical_regressions = 0
    for index, (source, first, second) in enumerate(
        zip(cases, baseline, candidate, strict=True), 1
    ):
        case = CandidateEvaluationCase(
            index=index,
            method=source.method,
            group=source.group,
            critical=source.critical,
            messages=source.messages,
            expected=source.expected,
            chosen=source.chosen,
            rejected=source.rejected,
            baseline=first,
            candidate=second,
        )
        methods[case.method].append(case)
        if case.group:
            groups[case.group].append(case)
        if _matches_outcome(case, outcome):
            selected.append(case)
        if case.critical and _matches_outcome(case, "regressed"):
            critical_regressions += 1
    return CandidateEvaluationPublic(
        total=len(selected),
        cases=selected[offset : offset + limit],
        methods=_summaries(methods),
        groups=_summaries(groups),
        critical_regressions=critical_regressions,
    )
