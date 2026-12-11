"""Configuration, progress and case evidence for standalone evaluations."""

from datetime import datetime, timezone
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field as InputField, model_validator
from sqlalchemy import Column, Index, JSON, Text, UniqueConstraint
from sqlmodel import Field, SQLModel

from gpustack.api.exceptions import ClientFacingValidationError
from gpustack.mixins import BaseModelMixin
from gpustack.schemas.common import UTCDateTime

EvaluationMode = Literal["baseline", "custom"]
EvaluationState = Literal["queued", "running", "succeeded", "failed", "cancelled"]
EvaluationScorer = Literal["text", "json", "numeric"]
EvaluationCaseDownloadFormat = Literal["evidence", "dataset"]
EvaluationCaseOutcome = Literal[
    "completed",
    "inference_error",
    "timeout",
    "scoring_error",
    "judge_error",
    "judge_failed",
]
EvaluationErrorKind = Literal["timeout", "inference_error", "unscored"]
EvaluationLogLevel = Literal["info", "warning", "error"]
EvaluationLogEvent = Literal[
    "task_submitted",
    "task_started",
    "task_resumed",
    "loading_benchmarks",
    "cases_prepared",
    "inference_started",
    "scoring_started",
    "judging_started",
    "batch_completed",
    "failed",
    "finished",
    "cancelled",
]


class EvaluationJudge(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)

    name: str = InputField(min_length=1, max_length=120)
    model_id: int = InputField(gt=0)
    prompt: str = InputField(min_length=1, max_length=16384)
    min_score: float = InputField(allow_inf_nan=False)
    max_score: float = InputField(allow_inf_nan=False)
    pass_threshold: float = InputField(allow_inf_nan=False)

    @model_validator(mode="after")
    def validate_scale(self) -> "EvaluationJudge":
        if self.min_score >= self.max_score:
            raise ClientFacingValidationError("Judge minimum must be less than maximum")
        if not self.min_score <= self.pass_threshold <= self.max_score:
            raise ClientFacingValidationError(
                "Judge threshold must be within the score range"
            )
        return self


class EvaluationJudgeMessage(BaseModel):
    model_config = ConfigDict(extra="forbid")

    role: Literal["system", "user", "assistant"]
    content: str = InputField(max_length=16384)


class EvaluationJudgeSample(BaseModel):
    model_config = ConfigDict(extra="forbid")

    messages: list[EvaluationJudgeMessage] = InputField(max_length=64)
    reference: str = InputField(max_length=16384)
    output: str = InputField(max_length=32768)


class EvaluationJudgePreview(BaseModel):
    model_config = ConfigDict(extra="forbid")

    judge: EvaluationJudge
    sample: EvaluationJudgeSample


class EvaluationJudgeResult(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)

    score: float = InputField(allow_inf_nan=False)
    passed: bool
    reason: str = InputField(min_length=1, max_length=1024)


class EvaluationTaskCreate(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    name: str = InputField(min_length=1, max_length=120)
    mode: EvaluationMode
    model_id: int | None = InputField(None, gt=0)
    baseline_model_id: int | None = InputField(None, gt=0)
    benchmark_ids: list[Annotated[str, InputField(min_length=1, max_length=80)]] = (
        InputField(default_factory=list, max_length=50)
    )
    dataset_id: int | None = InputField(None, gt=0)
    source_task_id: int | None = InputField(None, gt=0)
    sample_percent: float = InputField(100, ge=1, le=100)
    seed: int = InputField(0, ge=0, le=2**31 - 1)
    scorers: list[EvaluationScorer] = InputField(default_factory=list, max_length=3)
    judge: EvaluationJudge | None = None
    concurrency: int = InputField(4, ge=1, le=16)
    system_prompt: str | None = InputField(None, max_length=16384)
    temperature: float = InputField(0, ge=0, le=2)
    max_tokens: int = InputField(1024, ge=1, le=8192)

    @model_validator(mode="after")
    def validate_mode(self):
        if self.source_task_id is None and self.model_id is None:
            raise ValueError("Select a target model")
        if self.model_id is not None and self.model_id == self.baseline_model_id:
            raise ValueError("The evaluated model and baseline must be different")
        if len(set(self.benchmark_ids)) != len(self.benchmark_ids):
            raise ValueError("Select each benchmark at most once")
        if len(set(self.scorers)) != len(self.scorers):
            raise ValueError("Select each scorer at most once")
        if self.mode == "baseline":
            if self.source_task_id is not None:
                raise ValueError(
                    "Saved responses are supported in custom evaluations only"
                )
            if self.judge is not None:
                raise ClientFacingValidationError(
                    "Judges are supported in custom evaluations only"
                )
            if not self.benchmark_ids or self.dataset_id is not None or self.scorers:
                raise ValueError(
                    "Baseline evaluations require benchmarks and use their built-in scorers"
                )
        elif self.benchmark_ids or (
            self.dataset_id is None and self.source_task_id is None
        ):
            raise ValueError(
                "Custom evaluations require a dataset or a source evaluation"
            )
        elif not self.scorers and self.judge is None:
            self.scorers = ["text"]
        return self


class PostTrainingEvaluationTask(SQLModel, BaseModelMixin, table=True):
    __tablename__ = "post_training_evaluation_tasks"

    id: int | None = Field(default=None, primary_key=True)
    owner_principal_id: int | None = Field(
        default=None, foreign_key="principals.id", ondelete="SET NULL", index=True
    )
    name: str = Field(max_length=120)
    mode: str = Field(max_length=16)
    state: str = Field(default="queued", max_length=16, index=True)
    config: dict = Field(sa_column=Column(JSON, nullable=False))
    targets: list[dict] = Field(sa_column=Column(JSON, nullable=False))
    case_count: int = 0
    completed_cases: int = 0
    error: str | None = Field(default=None, sa_column=Column(Text))
    summary: dict = Field(default_factory=dict, sa_column=Column(JSON, nullable=False))
    run_token: str | None = Field(default=None, max_length=32)
    runner_id: str | None = Field(default=None, max_length=64)
    lease_expires_at: datetime | None = Field(
        default=None, sa_type=UTCDateTime, index=True
    )


class PostTrainingEvaluationCase(SQLModel, table=True):
    __tablename__ = "post_training_evaluation_cases"
    __table_args__ = (
        UniqueConstraint(
            "task_id", "position", name="uq_post_training_eval_case_position"
        ),
    )

    id: int | None = Field(default=None, primary_key=True)
    task_id: int = Field(
        foreign_key="post_training_evaluation_tasks.id", ondelete="CASCADE"
    )
    position: int
    case_key: str = Field(max_length=256)
    suite: str = Field(max_length=128)
    messages: list[dict] = Field(sa_column=Column(JSON, nullable=False))
    reference: Any = Field(sa_column=Column(JSON, nullable=False))
    case_metadata: dict = Field(sa_column=Column(JSON, nullable=False))
    results: list[dict] | None = Field(
        default=None, sa_column=Column(JSON(none_as_null=True))
    )


class PostTrainingEvaluationLog(SQLModel, table=True):
    __tablename__ = "post_training_evaluation_logs"
    __table_args__ = (Index("ix_post_training_eval_logs_task_id", "task_id", "id"),)

    id: int | None = Field(default=None, primary_key=True)
    task_id: int = Field(
        foreign_key="post_training_evaluation_tasks.id", ondelete="CASCADE"
    )
    created_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc), sa_type=UTCDateTime
    )
    level: str = Field(max_length=8)
    event: str = Field(max_length=32)
    details: dict = Field(default_factory=dict, sa_column=Column(JSON, nullable=False))


class EvaluationLogPublic(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    created_at: datetime
    level: EvaluationLogLevel
    event: EvaluationLogEvent
    details: dict


class EvaluationLogPage(BaseModel):
    items: list[EvaluationLogPublic]
    next_before: int | None = None


class EvaluationTaskPublic(EvaluationTaskCreate):
    id: int
    model_id: int = InputField(gt=0)
    # Dataset version whose held-out rows were sampled into the cases.
    dataset_version_id: int | None = None
    state: EvaluationState
    case_count: int
    completed_cases: int
    error: str | None
    summary: dict
    model_name: str
    baseline_model_name: str | None
    benchmark_versions: dict[str, str]
    created_at: datetime
    updated_at: datetime

    @classmethod
    def from_task(cls, task: PostTrainingEvaluationTask) -> "EvaluationTaskPublic":
        config = task.config.copy()
        versions = config.pop("benchmark_versions", {})
        config.pop("judge_runtime", None)
        return cls(
            **config,
            id=task.id,
            state=task.state,
            case_count=task.case_count,
            completed_cases=task.completed_cases,
            error=task.error,
            summary=task.summary,
            model_name=task.targets[0]["name"],
            baseline_model_name=(
                task.targets[1]["name"] if len(task.targets) > 1 else None
            ),
            benchmark_versions=versions,
            created_at=task.created_at,
            updated_at=task.updated_at,
        )


class BaselineBenchmarkPublic(BaseModel):
    id: str
    name: str
    category: str
    count: int
    description: str
    version: str


class EvaluationCaseResult(BaseModel):
    model_id: int
    output: str | None
    scores: dict[str, float]
    error: str | None = None
    error_kind: EvaluationErrorKind | None = InputField(
        None, exclude_if=lambda value: value is None
    )
    judge: EvaluationJudgeResult | None = InputField(
        None, exclude_if=lambda value: value is None
    )
    judge_error: str | None = InputField(None, exclude_if=lambda value: value is None)


class EvaluationMessage(BaseModel):
    role: str
    content: str


class EvaluationCasePublic(BaseModel):
    id: str
    suite: str
    input: list[EvaluationMessage]
    reference: Any
    results: list[EvaluationCaseResult]

    @classmethod
    def from_case(cls, case: PostTrainingEvaluationCase) -> "EvaluationCasePublic":
        return cls(
            id=case.case_key,
            suite=case.suite,
            input=case.messages,
            reference=case.reference,
            results=case.results or [],
        )


class EvaluationCasePage(BaseModel):
    items: list[EvaluationCasePublic]
    total: int
