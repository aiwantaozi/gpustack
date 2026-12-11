"""Platform administrator API for standalone post-training evaluations."""

import json
from collections.abc import AsyncIterator
from dataclasses import replace
from typing import Annotated

from fastapi import APIRouter, Depends, Query
from fastapi.responses import Response, StreamingResponse
from pydantic import ValidationError
from sqlalchemy import ColumnElement, LargeBinary, cast, func, literal, or_
from sqlalchemy.orm import load_only
from sqlmodel import col, select

from gpustack.api.exceptions import (
    ConflictException,
    InvalidException,
    NotFoundException,
)
from gpustack.api.tenant import tenant_list_conditions
from gpustack.routes.post_training import (
    _DATASET_BYTES,
    _require_enabled,
    _require_user,
    require_active_training_dataset,
)
from gpustack.schemas.common import PaginatedList
from gpustack.schemas.post_training import TrainingRecord
from gpustack.schemas.post_training_eval_tasks import (
    BaselineBenchmarkPublic,
    EvaluationCaseDownloadFormat,
    EvaluationCaseOutcome,
    EvaluationCasePage,
    EvaluationCasePublic,
    EvaluationJudgePreview,
    EvaluationJudgeResult,
    EvaluationLogPage,
    EvaluationLogPublic,
    EvaluationMode,
    EvaluationState,
    EvaluationTaskCreate,
    EvaluationTaskPublic,
    PostTrainingEvaluationCase,
    PostTrainingEvaluationLog,
    PostTrainingEvaluationTask,
)
from gpustack.server.deps import SessionDep, TenantContextDep
from gpustack.server.post_training_dataset_store import require_ready, resolve_version
from gpustack.server import post_training_eval_tasks as evaluations
from gpustack.server.post_training_eval_tasks import (
    add_cases,
    baseline_catalog,
    custom_cases,
    record_evaluation_log,
    selected_benchmark_versions,
)

router = APIRouter(dependencies=[Depends(_require_enabled), Depends(_require_user)])

_FROZEN_GENERATION_FIELDS = (
    "model_id",
    "baseline_model_id",
    "dataset_id",
    "sample_percent",
    "seed",
    "system_prompt",
    "temperature",
    "max_tokens",
)


@router.get("/catalog", response_model=list[BaselineBenchmarkPublic])
async def get_evaluation_catalog():
    return baseline_catalog()


@router.get("", response_model=PaginatedList[EvaluationTaskPublic])
async def list_evaluations(
    session: SessionDep,
    ctx: TenantContextDep,
    page: Annotated[int, Query(ge=1)] = 1,
    perPage: Annotated[int, Query(ge=1, le=100)] = 20,
    search: Annotated[str, Query(max_length=120)] = "",
    mode: EvaluationMode | None = None,
    state: EvaluationState | None = None,
):
    conditions = _task_conditions(ctx)
    if search.strip():
        conditions.append(
            col(PostTrainingEvaluationTask.name).icontains(
                search.strip(), autoescape=True
            )
        )
    page_result = await PostTrainingEvaluationTask.paginated_by_query(
        session,
        fields={
            name: value
            for name, value in {"mode": mode, "state": state}.items()
            if value is not None
        },
        extra_conditions=conditions,
        page=page,
        per_page=perPage,
        order_by=[("id", "desc")],
    )
    return PaginatedList[EvaluationTaskPublic](
        items=[EvaluationTaskPublic.from_task(task) for task in page_result.items],
        pagination=page_result.pagination,
    )


@router.post("", response_model=EvaluationTaskPublic, status_code=201)
async def create_evaluation(
    payload: EvaluationTaskCreate, session: SessionDep, ctx: TenantContextDep
):
    config = payload.model_dump(mode="json") | {
        "benchmark_versions": selected_benchmark_versions(payload.benchmark_ids)
    }
    if payload.source_task_id is not None:
        source = await _task(payload.source_task_id, session, ctx, lock=True)
        if source.mode != "custom" or source.state != "succeeded":
            raise ConflictException(message="Select a completed custom evaluation")
        for field in _FROZEN_GENERATION_FIELDS:
            frozen = source.config.get(
                field, EvaluationTaskCreate.model_fields[field].default
            )
            if field in payload.model_fields_set and config[field] != frozen:
                raise InvalidException(
                    message=f"The source evaluation has frozen {field}"
                )
            config[field] = frozen
        cases = await evaluations.reused_cases(session, source, payload.scorers)
        targets = source.targets
        ctx = replace(ctx, current_principal_id=source.owner_principal_id)
    else:
        cases = await _custom_cases(payload, session, ctx, config)
        targets = []
        for model_id in (payload.model_id, payload.baseline_model_id):
            if model_id is not None:
                target = await evaluations.resolve_runtime(session, model_id, ctx=ctx)
                targets.append(evaluations.runtime_snapshot(model_id, target))
    if payload.judge is not None:
        judge_id = payload.judge.model_id
        judge = await evaluations.resolve_runtime(session, judge_id, ctx=ctx)
        config["judge_runtime"] = evaluations.runtime_snapshot(judge_id, judge)
    task = PostTrainingEvaluationTask(
        owner_principal_id=ctx.current_principal_id,
        name=payload.name,
        mode=payload.mode,
        config=config,
        targets=targets,
    )
    session.add(task)
    await session.flush()
    reuse = (
        {"source_task_id": payload.source_task_id, "generation_calls": 0}
        if payload.source_task_id is not None
        else {}
    )
    record_evaluation_log(session, task.id, "task_submitted", mode=task.mode, **reuse)
    if cases is not None:
        add_cases(session, task, cases)
    await session.commit()
    await session.refresh(task)
    return EvaluationTaskPublic.from_task(task)


async def _custom_cases(
    payload: EvaluationTaskCreate,
    session: SessionDep,
    ctx: TenantContextDep,
    config: dict,
):
    if payload.dataset_id is not None:
        dataset = await require_active_training_dataset(
            session, ctx, payload.dataset_id
        )
        view = await resolve_version(session, dataset.id, None, dataset=dataset)
        require_ready(view)
        # Recorded so deleting this version waits for the evaluation.
        config["dataset_version_id"] = view.version_id
        return await custom_cases(view, payload)
    return None


@router.post("/judge/preview", response_model=EvaluationJudgeResult)
async def preview_evaluation_judge(
    payload: EvaluationJudgePreview, ctx: TenantContextDep
):
    return await evaluations.preview_judge(payload, ctx)


def _task_conditions(ctx):
    return [
        col(PostTrainingEvaluationTask.deleted_at).is_(None),
        *tenant_list_conditions(ctx, PostTrainingEvaluationTask),
    ]


async def _task(
    task_id: int, session: SessionDep, ctx: TenantContextDep, *, lock=False
) -> PostTrainingEvaluationTask:
    statement = select(PostTrainingEvaluationTask).where(
        PostTrainingEvaluationTask.id == task_id, *_task_conditions(ctx)
    )
    if lock:
        statement = statement.with_for_update()
    task = (await session.exec(statement)).first()
    if task is None:
        raise NotFoundException(message="Evaluation task not found")
    return task


@router.get("/{task_id}", response_model=EvaluationTaskPublic)
async def get_evaluation(task_id: int, session: SessionDep, ctx: TenantContextDep):
    return EvaluationTaskPublic.from_task(await _task(task_id, session, ctx))


@router.post("/{task_id}/cancel", response_model=EvaluationTaskPublic)
async def cancel_evaluation(task_id: int, session: SessionDep, ctx: TenantContextDep):
    task = await _task(task_id, session, ctx, lock=True)
    if task.state == "cancelled":
        return EvaluationTaskPublic.from_task(task)
    if task.state not in ("queued", "running"):
        raise ConflictException(
            message="Only queued or running evaluations can be cancelled"
        )
    task.state = "cancelled"
    task.run_token = None
    task.runner_id = None
    task.lease_expires_at = None
    record_evaluation_log(
        session,
        task.id,
        "cancelled",
        completed=task.completed_cases,
        total=task.case_count,
    )
    await session.commit()
    await session.refresh(task)
    return EvaluationTaskPublic.from_task(task)


@router.get("/{task_id}/logs", response_model=EvaluationLogPage)
async def get_evaluation_logs(
    task_id: int,
    session: SessionDep,
    ctx: TenantContextDep,
    before: Annotated[int | None, Query(gt=0)] = None,
    limit: Annotated[int, Query(ge=1, le=200)] = 100,
):
    await _task(task_id, session, ctx)
    statement = select(PostTrainingEvaluationLog).where(
        PostTrainingEvaluationLog.task_id == task_id
    )
    if before is not None:
        statement = statement.where(col(PostTrainingEvaluationLog.id) < before)
    rows = (
        await session.exec(
            statement.order_by(col(PostTrainingEvaluationLog.id).desc()).limit(
                limit + 1
            )
        )
    ).all()
    page = rows[:limit]
    return EvaluationLogPage(
        items=[EvaluationLogPublic.model_validate(row) for row in reversed(page)],
        next_before=page[-1].id if len(rows) > limit else None,
    )


@router.get("/{task_id}/cases", response_model=EvaluationCasePage)
async def get_evaluation_cases(
    task_id: int,
    session: SessionDep,
    ctx: TenantContextDep,
    offset: Annotated[int, Query(ge=0)] = 0,
    limit: Annotated[int, Query(ge=1, le=100)] = 50,
    suite: Annotated[str | None, Query(min_length=1, max_length=128)] = None,
    outcome: EvaluationCaseOutcome | None = None,
) -> EvaluationCasePage:
    task = await _task(task_id, session, ctx)
    conditions = _case_conditions(task, session, suite, outcome)
    total = task.case_count
    if suite is not None or outcome is not None:
        total = (
            await session.exec(
                select(func.count())
                .select_from(PostTrainingEvaluationCase)
                .where(*conditions)
            )
        ).one()
    cases = (
        await session.exec(
            select(PostTrainingEvaluationCase)
            .where(*conditions)
            .order_by(col(PostTrainingEvaluationCase.position))
            .offset(offset)
            .limit(limit)
        )
    ).all()
    return EvaluationCasePage(
        items=[EvaluationCasePublic.from_case(case) for case in cases],
        total=total,
    )


def _case_conditions(
    task: PostTrainingEvaluationTask,
    session: SessionDep,
    suite: str | None,
    outcome: EvaluationCaseOutcome | None,
) -> list[ColumnElement[bool]]:
    conditions = [
        col(PostTrainingEvaluationCase.task_id) == task.id,
        col(PostTrainingEvaluationCase.position) < task.case_count,
    ]
    if suite is not None:
        column = col(PostTrainingEvaluationCase.suite)
        if session.get_bind().dialect.name == "mysql":
            # Match dataset groups exactly on case-insensitive collations.
            conditions.append(
                cast(column, LargeBinary) == cast(literal(suite), LargeBinary)
            )
        else:
            conditions.append(column == suite)
    if outcome is not None:
        # Reuse seeds stored outputs before any cases have been rescored.
        conditions.append(
            col(PostTrainingEvaluationCase.position) < task.completed_cases
        )
        if outcome != "completed":
            results = col(PostTrainingEvaluationCase.results)
            conditions.append(
                or_(
                    *(
                        _arm_outcome(results[index], outcome)
                        for index in range(len(task.targets))
                    )
                )
            )
    return conditions


def _arm_outcome(
    arm: ColumnElement, outcome: EvaluationCaseOutcome
) -> ColumnElement[bool]:
    if outcome == "judge_error":
        return arm["judge_error"].as_string() != ""
    if outcome == "judge_failed":
        passed = arm["judge"]["passed"]
        # MySQL's JSON boolean cast can return false for an absent path.
        return passed.as_string().is_not(None) & passed.as_boolean().is_(False)
    error = arm["error"].as_string() != ""
    output = arm["output"].as_string()
    if outcome == "timeout":
        return arm["error_kind"].as_string() == "timeout"
    if outcome == "inference_error":
        return error & output.is_(None)
    return error & output.is_not(None)


async def _stream_case_evidence(
    task: PostTrainingEvaluationTask,
    session: SessionDep,
    conditions: list[ColumnElement[bool]],
) -> AsyncIterator[str]:
    dataset_id = task.config.get("dataset_id")
    provenance = {
        "task_id": task.id,
        "source_task_id": task.config.get("source_task_id"),
        "dataset_id": dataset_id,
        "dataset_version_id": task.config.get("dataset_version_id"),
        "dataset_split": "evaluation_rows" if dataset_id is not None else None,
    }
    rows = await session.stream(
        select(
            PostTrainingEvaluationCase,
            col(PostTrainingEvaluationCase.position)
            < col(PostTrainingEvaluationTask.completed_cases),
        )
        .join(
            PostTrainingEvaluationTask,
            col(PostTrainingEvaluationCase.task_id)
            == col(PostTrainingEvaluationTask.id),
        )
        .where(*conditions)
        .order_by(col(PostTrainingEvaluationCase.position))
        .execution_options(yield_per=32)
    )
    try:
        async for case, completed in rows:
            evidence = EvaluationCasePublic.from_case(case).model_dump(mode="json")
            evidence.update(
                provenance,
                completed=bool(completed),
                metadata=case.case_metadata,
            )
            yield json.dumps(evidence, ensure_ascii=False, separators=(",", ":")) + "\n"
    finally:
        await rows.close()


def _case_dataset_record(case: PostTrainingEvaluationCase) -> TrainingRecord:
    if not isinstance(case.reference, str) or not case.reference.strip():
        raise InvalidException(
            message=f"Case {case.position + 1} needs a saved text reference"
        )
    values = {"messages": case.messages, "answer": case.reference}
    group = case.suite.strip()
    if 0 < len(group) <= 80:
        values["group"] = group
    if case.case_metadata.get("critical") is True:
        values["critical"] = True
    error_message = f"Case {case.position + 1} is not a valid held-out dataset row"
    try:
        record = TrainingRecord.model_validate(values)
    except ValidationError:
        raise InvalidException(message=error_message) from None
    if record.messages[-1].role != "user":
        raise InvalidException(message=error_message)
    return record


async def _export_case_dataset(
    session: SessionDep, conditions: list[ColumnElement[bool]]
) -> bytes:
    rows = await session.stream_scalars(
        select(PostTrainingEvaluationCase)
        .options(
            load_only(
                PostTrainingEvaluationCase.position,
                PostTrainingEvaluationCase.suite,
                PostTrainingEvaluationCase.messages,
                PostTrainingEvaluationCase.reference,
                PostTrainingEvaluationCase.case_metadata,
            )
        )
        .where(*conditions)
        .order_by(col(PostTrainingEvaluationCase.position))
        .execution_options(yield_per=32)
    )
    # Validate the entire selection before sending the attachment.
    content = bytearray()
    try:
        async for case in rows:
            record = _case_dataset_record(case)
            line = record.model_dump_json(exclude_unset=True).encode("utf-8") + b"\n"
            if len(content) + len(line) > _DATASET_BYTES:
                raise InvalidException(
                    message="Held-out JSONL exceeds the 1 MiB import limit. Filter to fewer cases."
                )
            content.extend(line)
    finally:
        await rows.close()
    if not content:
        raise InvalidException(message="No cases match the held-out dataset filters")
    return bytes(content)


@router.get("/{task_id}/cases/download", response_class=StreamingResponse)
async def download_evaluation_cases(
    task_id: int,
    session: SessionDep,
    ctx: TenantContextDep,
    suite: Annotated[str | None, Query(min_length=1, max_length=128)] = None,
    outcome: EvaluationCaseOutcome | None = None,
    format: EvaluationCaseDownloadFormat = "evidence",
) -> Response:
    task = await _task(task_id, session, ctx)
    conditions = _case_conditions(task, session, suite, outcome)
    suffix = "held-out" if format == "dataset" else "cases"
    filename = f"evaluation-{task_id}-{suffix}.jsonl"
    headers = {
        "Content-Disposition": f'attachment; filename="{filename}"',
        "Cache-Control": "private, no-store",
    }
    if format == "dataset":
        if task.mode != "custom":
            raise InvalidException(
                message="Held-out dataset export is available for custom evaluations only"
            )
        return Response(
            await _export_case_dataset(session, conditions),
            media_type="application/x-ndjson",
            headers=headers,
        )
    return StreamingResponse(
        _stream_case_evidence(task, session, conditions),
        media_type="application/x-ndjson",
        headers=headers,
    )
