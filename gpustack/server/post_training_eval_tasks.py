"""Run queued post-training evaluations and commit resumable case evidence."""

import asyncio
import logging
import os
import random
from contextlib import aclosing
from collections import Counter, defaultdict
from math import ceil, isfinite
from time import perf_counter
from uuid import uuid4

import httpx
from pydantic import ValidationError
from sqlalchemy.orm import load_only
from sqlalchemy.orm.attributes import flag_modified
from sqlmodel import col, select
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack import envs
from gpustack.api.exceptions import (
    ConflictException,
    InvalidException,
    NotFoundException,
)
from gpustack.api.tenant import TenantContext
from gpustack.schemas.post_training import TrainingRecord
from gpustack.schemas.post_training_eval_tasks import (
    EvaluationJudge,
    EvaluationJudgePreview,
    EvaluationJudgeResult,
    EvaluationJudgeSample,
    EvaluationLogEvent,
    EvaluationLogLevel,
    EvaluationTaskCreate,
    PostTrainingEvaluationCase,
    PostTrainingEvaluationLog,
    PostTrainingEvaluationTask,
)
from gpustack.server.db import async_session
from gpustack.server.post_training_benchmarks import (
    baseline_catalog,
    load_baseline_cases,
    score_baseline_case,
)
from gpustack.server.post_training_candidates import (
    ScoringInstance,
    _case_inputs,
    _grade_json,
    _grade_numeric,
    _without_completion,
)
from gpustack.server.post_training_dataset_store import DatasetVersionView, iter_rows
from gpustack.server.post_training_eval_stats import (
    DEFAULT_BOOTSTRAP_SEED,
    compare_paired_scores,
)
from gpustack.server.post_training_inference import (
    InferenceTimeout,
    complete_case,
    resolve_runtime,
)
from gpustack.server.post_training_judge import JudgeError, judge_case

logger = logging.getLogger(__name__)
_POLL_INTERVAL = 1
_JUDGE_DEPLOYMENT_UNAVAILABLE = "Pinned judge deployment changed or is unavailable"
# Causes of a case an arm could not score. Their counts add up to error_cases.
_ERROR_KINDS = ("timeout", "inference_error", "unscored", "judge_error")
# Instruction-weighted metrics do not decompose into per-prompt pairs.
_INSTRUCTION_PREFIX = "instruction_level_"
# Held-out rows one custom evaluation may sample.
MAX_CUSTOM_CASES = 1000


def record_evaluation_log(
    session: AsyncSession,
    task_id: int,
    event: EvaluationLogEvent,
    *,
    level: EvaluationLogLevel = "info",
    **details,
) -> None:
    session.add(
        PostTrainingEvaluationLog(
            task_id=task_id, event=event, level=level, details=details
        )
    )


def evaluation_tasks_enabled() -> bool:
    return os.getenv("GPUSTACK_POST_TRAINING_ENABLED", "").lower() in (
        "1",
        "true",
        "yes",
    )


def selected_benchmark_versions(benchmark_ids: list[str]) -> dict[str, str]:
    if not benchmark_ids:
        return {}
    catalog = {suite["id"]: suite["version"] for suite in baseline_catalog()}
    unknown = set(benchmark_ids) - catalog.keys()
    if unknown:
        raise InvalidException(
            message=f"Unknown benchmarks: {', '.join(sorted(unknown))}"
        )
    return {suite: catalog[suite] for suite in benchmark_ids}


async def _selected_rows(view: DatasetVersionView, selected: list[int]) -> dict:
    wanted, rows = set(selected), {}
    async with aclosing(iter_rows(view, "evaluation")) as stream:
        index = 0
        async for row in stream:
            if index in wanted:
                rows[index] = row
            index += 1
            if index > selected[-1]:
                break
    return rows


async def custom_cases(
    view: DatasetVersionView, config: EvaluationTaskCreate
) -> list[dict]:
    """Sample a version's held-out rows into evaluation cases.

    Only the sampled rows are kept while the split streams by, and a sample
    larger than ``MAX_CUSTOM_CASES`` rows is refused.
    """
    total = view.row_count("evaluation")
    if not total:
        raise InvalidException(message="The dataset has no held-out evaluation rows")
    count = ceil(total * config.sample_percent / 100)
    if count > MAX_CUSTOM_CASES:
        raise InvalidException(
            message=f"One evaluation samples at most {MAX_CUSTOM_CASES} held-out "
            "rows; lower sample_percent"
        )
    selected = sorted(random.Random(config.seed).sample(range(total), count))
    rows = await _selected_rows(view, selected)
    cases = []
    for index in selected:
        row = TrainingRecord.model_validate(rows[index])
        original = [message.model_dump() for message in row.messages]
        messages = _without_completion(original)
        if not messages or messages[-1]["role"] != "user":
            raise InvalidException(
                message=f"Evaluation row {index + 1} needs a user prompt"
            )
        expected = (
            row.answer or (original[-1]["content"] if messages != original else "")
        ).strip()
        for scorer in config.scorers:
            _case_inputs({}, scorer, expected, index + 1)
        cases.append(
            {
                "id": f"dataset-{view.dataset_id}:{index + 1}",
                "suite": row.group or "custom",
                "messages": messages,
                "reference": expected,
                "metadata": {"critical": row.critical},
            }
        )
    return cases


async def reused_cases(
    session: AsyncSession, source: PostTrainingEvaluationTask, scorers: list[str]
) -> list[dict]:
    """Copy only frozen case material and generation evidence into a new run."""
    rows = (
        await session.exec(
            select(PostTrainingEvaluationCase)
            .where(PostTrainingEvaluationCase.task_id == source.id)
            .order_by(col(PostTrainingEvaluationCase.position))
        )
    ).all()
    if (
        not rows
        or len(rows) != source.case_count
        or source.completed_cases != source.case_count
    ):
        raise ConflictException(
            message="The source evaluation is missing case evidence"
        )

    cases = []
    for position, row in enumerate(rows):
        if row.position != position:
            raise ConflictException(
                message="The source evaluation is missing case evidence"
            )
        by_model = {arm["model_id"]: arm for arm in row.results or []}
        results = [
            _saved_output(target["model_id"], by_model) for target in source.targets
        ]
        if any(arm["output"] is not None for arm in results):
            for scorer in scorers:
                _case_inputs({}, scorer, row.reference, position + 1)
        cases.append(
            {
                "id": row.case_key,
                "suite": row.suite,
                "messages": row.messages,
                "reference": row.reference,
                "metadata": row.case_metadata,
                "results": results,
            }
        )
    return cases


def _saved_output(model_id: int, by_model: dict[int, dict]) -> dict:
    saved = by_model.get(model_id, {})
    output = saved.get("output")
    arm = {"model_id": model_id, "output": output, "scores": {}}
    if output is None:
        arm["error"] = saved.get("error") or "Source response is missing"
        arm["error_kind"] = (
            "timeout" if saved.get("error_kind") == "timeout" else "inference_error"
        )
    return arm


def _request_messages(messages: list[dict], system_prompt: str | None) -> list[dict]:
    if not system_prompt:
        return messages
    start = int(bool(messages) and messages[0]["role"] == "system")
    return [{"role": "system", "content": system_prompt}, *messages[start:]]


def runtime_snapshot(model_id: int, runtime: ScoringInstance) -> dict:
    """Keep deployment identity without retaining the endpoint or credentials."""
    return {
        "model_id": model_id,
        "name": runtime.served_name,
        "registry_name": runtime.registry_name,
        "generation": runtime.generation,
    }


async def preview_judge(
    payload: EvaluationJudgePreview, ctx: TenantContext
) -> EvaluationJudgeResult:
    """Check a rubric against one sample on a deployment visible to the caller."""
    model_id = payload.judge.model_id
    async with async_session() as session:
        runtime = await resolve_runtime(session, model_id, ctx=ctx)
    try:
        async with httpx.AsyncClient(trust_env=False, follow_redirects=False) as client:
            result = await judge_case(client, runtime, payload.judge, payload.sample)
    except JudgeError as exc:
        raise InvalidException(message=str(exc)) from exc
    async with async_session() as session:
        await resolve_runtime(
            session, model_id, ctx=ctx, expected=runtime_snapshot(model_id, runtime)
        )
    return result


def _model_summaries(targets: list[dict], *, has_judge: bool) -> list[dict]:
    judge_counts = {"judge_error_cases": 0} if has_judge else {}
    return [
        {
            "model_id": target["model_id"],
            "planned_cases": 0,
            "scored_cases": 0,
            "error_cases": 0,
            "error_counts": dict.fromkeys(_ERROR_KINDS, 0),
            "coverage": 0.0,
            "available_outputs": 0,
            "missing_outputs": 0,
            "primary_scores": {},
            "scores": {},
            "score_counts": {},
            "planned_counts": {},
            "metric_coverage": {},
        }
        | judge_counts
        for target in targets
    ]


def _instruction_count(metadata: dict) -> int:
    return len(metadata.get("instruction_ids", [])) or 1


def _new_summary(targets: list[dict], cases: list[dict], *, has_judge: bool) -> dict:
    """Build an empty report whose denominators are the planned cases."""
    planned: dict[str, list[int]] = {}
    for case in cases:
        counts = planned.setdefault(case["suite"], [0, 0])
        counts[0] += 1
        counts[1] += _instruction_count(case["metadata"])
    judge_counts = {"judge_paired_cases": 0} if has_judge else {}
    return {
        "models": _model_summaries(targets, has_judge=has_judge),
        "suites": [
            {
                "suite": suite,
                "case_count": count,
                "instruction_count": instructions,
                "completed_cases": 0,
                "models": _model_summaries(targets, has_judge=has_judge),
            }
            | judge_counts
            for suite, (count, instructions) in sorted(planned.items())
        ],
        "planned_cases": len(cases),
        "paired_cases": 0,
        "coverage_threshold": envs.POST_TRAINING_EVAL_MIN_COVERAGE,
    } | judge_counts


def _expected_metrics(config: dict) -> list[str]:
    """Metrics every planned case of a custom run is expected to report."""
    if config.get("mode") != "custom":
        return []
    metrics = list(config.get("scorers") or [])
    if config.get("judge") is not None:
        metrics += ["judge_score", "judge_pass"]
    return metrics


def add_cases(
    session: AsyncSession, task: PostTrainingEvaluationTask, cases: list[dict]
) -> None:
    """Persist the frozen inputs and initial report together with their parent task."""
    if not cases:
        raise InvalidException(message="No cases matched this evaluation")
    reuse = task.config.get("source_task_id") is not None
    session.add_all(
        [
            PostTrainingEvaluationCase(
                task_id=task.id,
                position=index,
                case_key=case["id"],
                suite=case["suite"],
                messages=(
                    case["messages"]
                    if reuse
                    else _request_messages(
                        case["messages"], task.config["system_prompt"]
                    )
                ),
                reference=case["reference"],
                case_metadata=case["metadata"],
                results=case.get("results"),
            )
            for index, case in enumerate(cases)
        ]
    )
    has_judge = task.config.get("judge") is not None
    task.case_count = len(cases)
    task.summary = _new_summary(task.targets, cases, has_judge=has_judge)
    if reuse:
        task.summary["generation_calls"] = 0
        suites = {suite["suite"]: suite for suite in task.summary["suites"]}
        for case in cases:
            _count_outputs(task.summary["models"], case["results"])
            _count_outputs(suites[case["suite"]]["models"], case["results"])
    _derive_summary(task.summary, _expected_metrics(task.config))


def _count_outputs(summaries: list[dict], results: list[dict]) -> None:
    for summary, result in zip(summaries, results, strict=True):
        field = (
            "available_outputs" if result["output"] is not None else "missing_outputs"
        )
        if field in summary:
            summary[field] += 1


def _error_kind(result: dict) -> str:
    kind = result.get("error_kind")
    if kind in _ERROR_KINDS:
        return kind
    if not result.get("error") and result.get("judge_error"):
        return "judge_error"
    return "inference_error" if result.get("output") is None else "unscored"


def _update_arm_summaries(
    summaries: list[dict], results: list[dict], instruction_count: int
) -> None:
    for summary, result in zip(summaries, results, strict=True):
        if result.get("judge_error"):
            summary["judge_error_cases"] += 1
        if result.get("error") or not result["scores"]:
            summary["error_cases"] += 1
            counts = summary.setdefault("error_counts", dict.fromkeys(_ERROR_KINDS, 0))
            kind = _error_kind(result)
            counts[kind] = counts.get(kind, 0) + 1
            continue
        summary["scored_cases"] += 1
        for name, score in result["scores"].items():
            weight = instruction_count if name.startswith(_INSTRUCTION_PREFIX) else 1
            count = summary["score_counts"].get(name, 0) + weight
            previous = summary["scores"].get(name, 0.0)
            summary["score_counts"][name] = count
            fraction = weight / count
            delta = score - previous
            summary["scores"][name] = (
                previous + delta * fraction
                if isfinite(delta)
                else previous * (1 - fraction) + score * fraction
            )


def _derive_arm(arm: dict, planned_cases: int, planned: dict[str, int]) -> None:
    """Fill planned-denominator fields from an arm's valid-sample aggregates.

    ``scores`` stays the mean over validly scored samples; ``primary_scores``
    divides the same score total by the planned weight, so every sample the
    arm failed to score counts as zero.
    """
    counts = arm["score_counts"]
    arm["planned_cases"] = planned_cases
    arm["coverage"] = (
        round(arm["scored_cases"] / planned_cases, 6) if planned_cases else 0.0
    )
    arm["planned_counts"] = dict(sorted(planned.items()))
    arm["primary_scores"] = {
        name: round(arm["scores"].get(name, 0.0) * counts.get(name, 0) / weight, 10)
        for name, weight in sorted(planned.items())
        if weight
    }
    arm["metric_coverage"] = {
        name: round(counts.get(name, 0) / weight, 6)
        for name, weight in sorted(planned.items())
        if weight
    }


def _derive_summary(summary: dict, expected_metrics: list[str]) -> None:
    """Recompute coverage and planned-denominator scores for every scope.

    A suite plans each metric that its cases are expected to report or that
    any arm reported in it; instruction-level metrics are weighted by the
    suite's planned instruction count.
    """
    overall: Counter = Counter()
    for suite in summary["suites"]:
        metrics = set(expected_metrics).union(
            *(arm["score_counts"] for arm in suite["models"])
        )
        planned = {
            name: (
                suite.get("instruction_count", suite["case_count"])
                if name.startswith(_INSTRUCTION_PREFIX)
                else suite["case_count"]
            )
            for name in metrics
        }
        overall.update(planned)
        for arm in suite["models"]:
            _derive_arm(arm, suite["case_count"], planned)
    planned_cases = sum(suite["case_count"] for suite in summary["suites"])
    summary["planned_cases"] = planned_cases
    for arm in summary["models"]:
        _derive_arm(arm, planned_cases, dict(overall))


def _apply_case(
    summary: dict,
    suites: dict[str, dict],
    case_suite: str,
    metadata: dict,
    arms: list[dict],
    *,
    count_outputs: bool,
) -> None:
    suite = suites[case_suite]
    suite["completed_cases"] += 1
    instruction_count = _instruction_count(metadata)
    for scope in (suite, summary):
        _update_arm_summaries(scope["models"], arms, instruction_count)
        if count_outputs:
            _count_outputs(scope["models"], arms)
    if len(arms) == 2 and all(arm["scores"] for arm in arms):
        summary["paired_cases"] += 1
    if len(arms) == 2 and all(arm.get("judge") for arm in arms):
        summary["judge_paired_cases"] += 1
        suite["judge_paired_cases"] += 1


def _paired_comparison(
    targets: list[dict], cases: list[dict], expected_metrics: list[str]
) -> dict:
    """Compare the evaluated model with the baseline on jointly scored cases.

    A metric enters a case's pair only when both arms scored that case
    without an error and both reported the metric, so one-sided failures
    shrink the paired sample instead of counting as a loss.
    """

    def buckets():
        return defaultdict(lambda: ([], []))

    overall = buckets()
    for name in expected_metrics:
        overall.setdefault(name, ([], []))
    by_suite: dict[str, dict] = defaultdict(buckets)
    for case in cases:
        arms = case["results"] or []
        if len(arms) != 2 or any(arm.get("error") for arm in arms):
            continue
        candidate, baseline = (arm["scores"] for arm in arms)
        for name in candidate.keys() & baseline.keys():
            if name.startswith(_INSTRUCTION_PREFIX):
                continue
            for pair in (overall[name], by_suite[case["suite"]][name]):
                pair[0].append(baseline[name])
                pair[1].append(candidate[name])

    def compare(metrics: dict) -> list[dict]:
        return [
            {"metric": name}
            | compare_paired_scores(base, cand, seed=DEFAULT_BOOTSTRAP_SEED)
            for name, (base, cand) in sorted(metrics.items())
        ]

    return {
        "candidate_model_id": targets[0]["model_id"],
        "baseline_model_id": targets[1]["model_id"],
        "seed": DEFAULT_BOOTSTRAP_SEED,
        "metrics": compare(overall),
        "suites": [
            {"suite": suite, "metrics": compare(metrics)}
            for suite, metrics in sorted(by_suite.items())
        ],
    }


def summarize_results(
    targets: list[dict], config: dict, cases: list[dict], *, threshold: float
) -> dict:
    """Rebuild a finished run's report from its committed case evidence.

    Args:
        targets: Pinned targets; the first is evaluated, the second is the
            baseline.
        config: Stored task configuration.
        cases: Every planned case as ``suite``, ``metadata`` and ``results``.
        threshold: Minimum coverage every arm and metric needs for the run to
            count as complete.

    Returns:
        The summary with planned denominators, coverage, error causes, the
        ``incomplete`` flag and, for two targets, the paired comparison.
    """
    has_judge = config.get("judge") is not None
    expected = _expected_metrics(config)
    summary = _new_summary(targets, cases, has_judge=has_judge)
    summary["coverage_threshold"] = threshold
    suites = {suite["suite"]: suite for suite in summary["suites"]}
    for case in cases:
        if case["results"] is not None:
            _apply_case(
                summary,
                suites,
                case["suite"],
                case["metadata"],
                case["results"],
                count_outputs=True,
            )
    _derive_summary(summary, expected)
    summary["incomplete"] = any(
        arm["coverage"] < threshold
        or any(value < threshold for value in arm["metric_coverage"].values())
        for arm in summary["models"]
    )
    if len(targets) == 2:
        summary["comparison"] = _paired_comparison(targets, cases, expected)
    return summary


def _custom_scores(output: str, reference: str, scorers: list[str]) -> dict[str, float]:
    scores = {}
    for scorer in scorers:
        if scorer == "text":
            scores[scorer] = float(output.strip() == reference)
        elif scorer == "numeric":
            scores[scorer] = float(_grade_numeric(output, reference)["correct"])
        else:
            scores[scorer] = float(_grade_json(output, reference)["correct"])
    return scores


async def _complete_with_retry(client, runtime, messages, config) -> str:
    retries = envs.POST_TRAINING_EVAL_RETRIES
    for attempt in range(retries + 1):
        try:
            return await complete_case(client, runtime, messages, config)
        except (TimeoutError, httpx.TransportError):
            # A ready model may still compile its first generation request, and
            # a worker proxy may drop a long-lived stream.
            if attempt >= retries:
                raise
    raise AssertionError("unreachable")


async def _evaluate_target(client, config, case, target, runtime) -> dict:
    result = {"model_id": target["model_id"], "output": None, "scores": {}}
    try:
        result["output"] = await _complete_with_retry(
            client, runtime, case.messages, config
        )
    except InferenceTimeout as exc:
        return result | {"error": str(exc), "error_kind": "timeout"}
    except (TimeoutError, httpx.TimeoutException):
        return result | {"error": "Inference timed out", "error_kind": "timeout"}
    except httpx.HTTPStatusError as exc:
        return result | {
            "error": f"Inference returned HTTP {exc.response.status_code}",
            "error_kind": "inference_error",
        }
    except (httpx.HTTPError, IndexError, KeyError, TypeError, ValueError):
        return result | {
            "error": "Inference failed or returned an invalid response",
            "error_kind": "inference_error",
        }

    return await _score_output(config, case, result)


async def _score_output(config, case, result) -> dict:
    try:
        output = result["output"]
        if config.mode == "baseline":
            scores = await asyncio.to_thread(
                score_baseline_case,
                {
                    "id": case.case_key,
                    "suite": case.suite,
                    "messages": case.messages,
                    "reference": case.reference,
                    "metadata": case.case_metadata,
                },
                output,
            )
        else:
            scores = _custom_scores(output, case.reference, config.scorers)
        if (not scores and config.judge is None) or not all(
            isfinite(score) for score in scores.values()
        ):
            raise ValueError("Invalid scores")
    except Exception as exc:
        logger.warning(
            "Scoring failed for evaluation case %s (%s)", case.id, type(exc).__name__
        )
        return result | {
            "error": "Scorer failed for this case",
            "error_kind": "unscored",
        }
    return result | {"scores": scores}


async def _grade_with_judge(
    client: httpx.AsyncClient,
    judge: EvaluationJudge,
    case: PostTrainingEvaluationCase,
    arm: dict,
    runtime: ScoringInstance | None,
) -> None:
    if arm.get("error"):
        return
    if runtime is None:
        arm["judge_error"] = _JUDGE_DEPLOYMENT_UNAVAILABLE
        return
    try:
        sample = EvaluationJudgeSample(
            messages=case.messages, reference=case.reference, output=arm["output"]
        )
    except ValidationError:
        arm["judge_error"] = "Case does not meet the judge sample limits"
        return
    try:
        result = await judge_case(client, runtime, judge, sample)
    except JudgeError as exc:
        arm["judge_error"] = str(exc)
        return
    arm["judge"] = result.model_dump(mode="json")
    arm["scores"].update(judge_score=result.score, judge_pass=float(result.passed))


def _discard_judge_results(results: list[list[dict]]) -> None:
    for arms in results:
        for arm in arms:
            if arm.pop("judge", None) is not None:
                del arm["scores"]["judge_score"], arm["scores"]["judge_pass"]
                arm["judge_error"] = _JUDGE_DEPLOYMENT_UNAVAILABLE


def _outcome(arm: dict) -> dict:
    """Keep only what aggregation reads from one arm's evidence."""
    outcome = {
        key: arm[key]
        for key in ("model_id", "error", "error_kind", "judge_error")
        if arm.get(key) is not None
    }
    return outcome | {
        "output": None if arm.get("output") is None else "",
        "scores": dict(arm.get("scores") or {}),
        "judge": bool(arm.get("judge")),
    }


class EvaluationInterrupted(Exception):
    """The task is cancelled or claimed by a different execution."""


class EvaluationTaskController:
    """Single leader service with fenced writes and restart-safe progress."""

    async def start(self) -> None:
        """Process queued and interrupted runs in submission order."""
        while True:
            try:
                if await self.run_next():
                    continue
            except Exception as exc:
                logger.error(
                    "Evaluation queue processing failed (%s)", type(exc).__name__
                )
            await asyncio.sleep(_POLL_INTERVAL)

    async def run_next(self) -> bool:
        """Run one claim, returning whether a task was found."""
        task = await self._claim()
        if task is None:
            return False
        try:
            await self._execute(task)
        except EvaluationInterrupted:
            pass
        except (ConflictException, InvalidException, NotFoundException) as exc:
            await self._fail(task, exc.message)
        except Exception as exc:
            logger.error("Evaluation task %s failed (%s)", task.id, type(exc).__name__)
            await self._fail(task, "Evaluation could not be completed")
        return True

    async def _claim(self) -> PostTrainingEvaluationTask | None:
        async with async_session() as session:
            task = (
                await session.exec(
                    select(PostTrainingEvaluationTask)
                    .where(
                        col(PostTrainingEvaluationTask.state).in_(
                            ("queued", "running")
                        ),
                        col(PostTrainingEvaluationTask.deleted_at).is_(None),
                    )
                    .order_by(col(PostTrainingEvaluationTask.id))
                    .limit(1)
                    .with_for_update()
                )
            ).first()
            if task is not None:
                event = "task_resumed" if task.state == "running" else "task_started"
                task.state = "running"
                task.run_token = uuid4().hex
                record_evaluation_log(
                    session,
                    task.id,
                    event,
                    completed=task.completed_cases,
                    total=task.case_count,
                )
                await session.commit()
            return task

    async def _active_task(self, session, claim, *, lock=False):
        statement = select(PostTrainingEvaluationTask).where(
            PostTrainingEvaluationTask.id == claim.id,
            PostTrainingEvaluationTask.state == "running",
            PostTrainingEvaluationTask.run_token == claim.run_token,
        )
        if lock:
            statement = statement.with_for_update()
        task = (await session.exec(statement)).first()
        if task is None:
            raise EvaluationInterrupted()
        return task

    async def _interruptible(self, claim, operation):
        pending = asyncio.ensure_future(operation)
        try:
            while True:
                done, _ = await asyncio.wait((pending,), timeout=_POLL_INTERVAL)
                if done:
                    return pending.result()
                async with async_session() as session:
                    await self._active_task(session, claim)
        finally:
            if not pending.done():
                pending.cancel()
            await asyncio.gather(pending, return_exceptions=True)

    async def _log_stage(
        self, claim: PostTrainingEvaluationTask, event: EvaluationLogEvent, **details
    ) -> None:
        async with async_session() as session:
            task = await self._active_task(session, claim, lock=True)
            record_evaluation_log(session, task.id, event, **details)
            await session.commit()

    async def _execute(self, task: PostTrainingEvaluationTask) -> None:
        config = EvaluationTaskCreate.model_validate(
            {
                name: task.config[name]
                for name in EvaluationTaskCreate.model_fields
                if name in task.config
            }
        )
        await self._prepare_cases(task)
        stage = (
            "scoring_started"
            if config.source_task_id is not None
            else "inference_started"
        )
        limits = httpx.Limits(max_connections=config.concurrency)
        # Each completion sets its own token-progress timeouts.
        async with httpx.AsyncClient(
            limits=limits, trust_env=False, follow_redirects=False
        ) as client:
            while cases := await self._pending_cases(task, config.concurrency):
                runtimes, judge_runtime = await self._runtimes(task)
                window = {
                    "from": task.completed_cases + 1,
                    "to": task.completed_cases + len(cases),
                    "total": task.case_count,
                }
                started = perf_counter()
                await self._log_stage(task, stage, **window)
                results = await self._interruptible(
                    task,
                    self._evaluate_batch(client, config, cases, task.targets, runtimes),
                )
                if config.judge is not None:
                    await self._log_stage(task, "judging_started", **window)
                    await self._interruptible(
                        task,
                        self._judge_batch(
                            client, config.judge, cases, results, judge_runtime
                        ),
                    )
                _, checked_judge = await self._runtimes(task)
                if judge_runtime and checked_judge is None:
                    _discard_judge_results(results)
                await self._save_results(
                    task,
                    cases,
                    results,
                    elapsed_ms=round((perf_counter() - started) * 1000),
                )
        await self._finish(task)

    async def _prepare_cases(self, claim: PostTrainingEvaluationTask) -> None:
        if claim.mode == "custom" or (
            claim.case_count and claim.completed_cases == claim.case_count
        ):
            return
        config = claim.config
        if (
            selected_benchmark_versions(config["benchmark_ids"])
            != config["benchmark_versions"]
        ):
            raise ConflictException(message="A selected benchmark version changed")
        if claim.case_count:
            return
        await self._log_stage(claim, "loading_benchmarks")
        try:
            cases = await self._interruptible(
                claim,
                load_baseline_cases(
                    config["benchmark_ids"], config["sample_percent"], config["seed"]
                ),
            )
        except (OSError, ValueError) as exc:
            raise InvalidException(
                message="Could not load the selected benchmarks"
            ) from exc
        async with async_session() as session:
            task = await self._active_task(session, claim, lock=True)
            add_cases(session, task, cases)
            record_evaluation_log(
                session, task.id, "cases_prepared", total=task.case_count
            )
            await session.commit()
            claim.case_count = task.case_count

    async def _runtimes(
        self, claim: PostTrainingEvaluationTask
    ) -> tuple[list[ScoringInstance], ScoringInstance | None]:
        async with async_session() as session:
            await self._active_task(session, claim)
            runtimes = []
            if claim.config.get("source_task_id") is None:
                runtimes = [
                    await resolve_runtime(session, target["model_id"], expected=target)
                    for target in claim.targets
                ]
            pin = claim.config.get("judge_runtime")
            judge = None
            if pin is not None:
                try:
                    judge = await resolve_runtime(
                        session, pin["model_id"], expected=pin
                    )
                except (ConflictException, NotFoundException):
                    pass
            return runtimes, judge

    @staticmethod
    async def _evaluate_batch(
        client, config, cases, targets, runtimes
    ) -> list[list[dict]]:
        async def evaluate(case):
            if config.source_task_id is not None:
                return [
                    (
                        await _score_output(config, case, arm)
                        if arm["output"] is not None
                        else arm
                    )
                    for arm in case.results
                ]
            return [
                await _evaluate_target(client, config, case, target, runtime)
                for target, runtime in zip(targets, runtimes, strict=True)
            ]

        async with asyncio.TaskGroup() as group:
            pending = [group.create_task(evaluate(case)) for case in cases]
        return [task.result() for task in pending]

    @staticmethod
    async def _judge_batch(client, judge, cases, results, runtime) -> None:
        async def grade(case, arms):
            for arm in arms:
                await _grade_with_judge(client, judge, case, arm, runtime)

        async with asyncio.TaskGroup() as group:
            for case, arms in zip(cases, results, strict=True):
                group.create_task(grade(case, arms))

    async def _pending_cases(
        self, claim: PostTrainingEvaluationTask, limit: int
    ) -> list[PostTrainingEvaluationCase]:
        async with async_session() as session:
            return (
                await session.exec(
                    select(PostTrainingEvaluationCase)
                    .where(
                        PostTrainingEvaluationCase.task_id == claim.id,
                        PostTrainingEvaluationCase.position >= claim.completed_cases,
                    )
                    .order_by(col(PostTrainingEvaluationCase.position))
                    .limit(limit)
                )
            ).all()

    async def _save_results(
        self, claim, cases, results, *, elapsed_ms: int = 0
    ) -> None:
        async with async_session() as session:
            task = await self._active_task(session, claim, lock=True)
            if task.completed_cases != claim.completed_cases:
                raise EvaluationInterrupted()
            summary = task.summary
            reuse = task.config.get("source_task_id") is not None
            suites = {entry["suite"]: entry for entry in summary["suites"]}
            for case, arms in zip(cases, results, strict=True):
                case.results = arms
                session.add(case)
                _apply_case(
                    summary,
                    suites,
                    case.suite,
                    case.case_metadata,
                    arms,
                    count_outputs=not reuse,
                )
            _derive_summary(summary, _expected_metrics(task.config))
            task.completed_cases += len(cases)
            flag_modified(task, "summary")
            arms = [arm for outcomes in results for arm in outcomes]
            errors = Counter(
                arm[key]
                for arm in arms
                for key in ("error", "judge_error")
                if arm.get(key)
            )
            missing = sum(arm["output"] is None for arm in arms)
            record_evaluation_log(
                session,
                task.id,
                "batch_completed",
                level="warning" if errors else "info",
                completed=task.completed_cases,
                total=task.case_count,
                inference_errors=0 if reuse else missing,
                timeouts=sum(arm.get("error_kind") == "timeout" for arm in arms),
                scoring_errors=sum(
                    bool(arm.get("error")) and arm.get("output") is not None
                    for arm in arms
                ),
                judge_errors=sum(bool(arm.get("judge_error")) for arm in arms),
                error_counts=dict(errors.most_common(8)),
                elapsed_ms=elapsed_ms,
                **({"missing_outputs": missing} if reuse else {}),
            )
            await session.commit()
            claim.completed_cases = task.completed_cases

    async def _case_outcomes(self, claim) -> list[dict]:
        """Load the committed evidence needed to rebuild the report."""
        async with async_session() as session:
            await self._active_task(session, claim)
            rows = await session.stream_scalars(
                select(PostTrainingEvaluationCase)
                .options(
                    load_only(
                        PostTrainingEvaluationCase.position,
                        PostTrainingEvaluationCase.suite,
                        PostTrainingEvaluationCase.case_metadata,
                        PostTrainingEvaluationCase.results,
                    )
                )
                .where(PostTrainingEvaluationCase.task_id == claim.id)
                .order_by(col(PostTrainingEvaluationCase.position))
                .execution_options(yield_per=64)
            )
            cases = []
            try:
                async for row in rows:
                    cases.append(
                        {
                            "suite": row.suite,
                            "metadata": row.case_metadata,
                            "results": (
                                None
                                if row.results is None
                                else [_outcome(arm) for arm in row.results]
                            ),
                        }
                    )
            finally:
                await rows.close()
            return cases

    async def _finish(self, claim) -> None:
        cases = await self._case_outcomes(claim)
        threshold = envs.POST_TRAINING_EVAL_MIN_COVERAGE
        summary = await asyncio.to_thread(
            summarize_results,
            claim.targets,
            claim.config,
            cases,
            threshold=threshold,
        )
        async with async_session() as session:
            task = await self._active_task(session, claim, lock=True)
            if task.completed_cases != task.case_count or len(cases) != task.case_count:
                raise ConflictException(message="Evaluation is missing case evidence")
            if "generation_calls" in task.summary:
                summary["generation_calls"] = task.summary["generation_calls"]
            task.summary = summary
            unscored = [
                str(arm["model_id"])
                for arm in task.summary["models"]
                if not arm["scored_cases"]
            ]
            if unscored:
                task.state = "failed"
                task.error = (
                    f"No cases scored successfully for model(s) {', '.join(unscored)}"
                )
            else:
                task.state = "succeeded"
            task.run_token = None
            if task.error:
                record_evaluation_log(
                    session, task.id, "failed", level="error", message=task.error
                )
            else:
                record_evaluation_log(
                    session,
                    task.id,
                    "finished",
                    level="warning" if summary["incomplete"] else "info",
                    completed=task.completed_cases,
                    total=task.case_count,
                    incomplete=summary["incomplete"],
                    coverage={
                        str(arm["model_id"]): arm["coverage"]
                        for arm in summary["models"]
                    },
                    coverage_threshold=threshold,
                )
            await session.commit()

    async def _fail(self, claim, message: str) -> None:
        async with async_session() as session:
            try:
                task = await self._active_task(session, claim, lock=True)
            except EvaluationInterrupted:
                return
            task.state = "failed"
            task.error = message
            task.run_token = None
            record_evaluation_log(
                session, task.id, "failed", level="error", message=message
            )
            await session.commit()
