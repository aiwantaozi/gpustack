"""Persistence and API contracts for post-training candidate promotion."""

from typing import Literal, Optional, Union

from pydantic import BaseModel, Field as InputField, FiniteFloat
from sqlalchemy import Column, JSON
from sqlmodel import Field, SQLModel

from gpustack.mixins import BaseModelMixin
from gpustack.schemas.post_training import EvaluationMethod, TrainingMessage


class PostTrainingCandidate(SQLModel, BaseModelMixin, table=True):
    __tablename__ = "post_training_candidates"

    id: Optional[int] = Field(default=None, primary_key=True)
    job_id: int = Field(
        foreign_key="post_training_jobs.id", ondelete="CASCADE", unique=True
    )
    attempt: int
    owner_principal_id: int
    model_id: int
    model_name: str = Field(max_length=120)
    baseline_model_id: int
    route_id: int
    route_target_id: int
    artifact_sha256: str = Field(max_length=64)
    adapter_path: str = Field(max_length=1024)
    adapter_sha256: str = Field(max_length=64)
    baseline_revision: Optional[str] = Field(default=None, max_length=64)
    model_version: str = Field(max_length=64)
    version: int = 1
    state: str = Field(default="bound", max_length=16)
    created_by: int
    compared_by: Optional[int] = None
    published_by: Optional[int] = None
    rolled_back_by: Optional[int] = None
    baseline_evidence: Optional[dict] = Field(default=None, sa_column=Column(JSON))
    candidate_evidence: Optional[dict] = Field(default=None, sa_column=Column(JSON))
    published_contract: Optional[str] = Field(default=None, max_length=64)


class CandidateBind(BaseModel):
    baseline_model_id: int = InputField(gt=0)
    route_target_id: int = InputField(gt=0)


class CandidateCompare(BaseModel):
    stage: Literal["baseline", "candidate"]
    version: int = InputField(ge=1)


class CandidateRouteChange(BaseModel):
    version: int = InputField(ge=1)
    route_version: str = InputField(pattern=r"^[a-f0-9]{64}$")


class CandidateGateReason(BaseModel):
    code: str
    message: str
    params: dict[str, Union[int, float, str, None]] = InputField(default_factory=dict)


class CandidateComparisonPublic(BaseModel):
    """Paired held-out comparison and the release gate decided from it.

    ``baseline_correct`` and ``candidate_correct`` count the cases scored on
    both sides; ``b`` counts cases only the baseline answered correctly and
    ``c`` cases only the candidate answered correctly.
    """

    evaluated: int
    baseline_correct: int
    candidate_correct: int
    minimum_cases: int
    critical_regressions: int = 0
    passed: bool
    policy: Optional[str] = None
    paired: Optional[int] = None
    invalid: int = 0
    invalid_ratio: Optional[float] = None
    b: Optional[int] = None
    c: Optional[int] = None
    p_value: Optional[float] = None
    diff: Optional[float] = None
    ci95: Optional[list[float]] = None
    alpha: Optional[float] = None
    max_invalid_ratio: Optional[float] = None
    critical_incomplete: int = 0
    reasons: list[CandidateGateReason] = InputField(default_factory=list)


class CandidateGateThresholds(BaseModel):
    policy: str
    minimum_pairs: int
    alpha: float
    max_invalid_ratio: float


class CandidatePublic(BaseModel):
    id: int
    job_id: int
    model_id: int
    model_name: str
    baseline_model_id: int
    route_id: int
    route_target_id: int
    state: Literal["bound", "evaluated", "published", "rolled_back"]
    version: int
    route_version: Optional[str]
    route_name: Optional[str]
    artifact_sha256: str
    ready: bool
    baseline_ready: bool
    baseline_evaluated: bool
    comparison: Optional[CandidateComparisonPublic]
    blocker: Optional[str]
    can_publish: bool
    can_rollback: bool


EvaluationOutcome = Literal["all", "regressed", "improved", "failed"]


class CandidateEvaluationResult(BaseModel):
    output: str
    correct: bool
    valid: bool = True
    error: Optional[str] = None
    metrics: dict[str, FiniteFloat] = InputField(default_factory=dict)
    detail: dict = InputField(default_factory=dict)
    latency_ms: Optional[FiniteFloat] = None


class CandidateEvaluationCase(BaseModel):
    index: int
    method: EvaluationMethod
    group: Optional[str]
    critical: bool
    messages: list[TrainingMessage]
    expected: str
    chosen: Optional[str] = None
    rejected: Optional[str] = None
    baseline: CandidateEvaluationResult
    candidate: CandidateEvaluationResult


class CandidateEvaluationSummary(BaseModel):
    name: str
    total: int
    baseline_correct: int
    candidate_correct: int
    regressions: int
    improvements: int
    baseline_metrics: dict[str, FiniteFloat]
    candidate_metrics: dict[str, FiniteFloat]


class CandidateEvaluationPublic(BaseModel):
    total: int
    cases: list[CandidateEvaluationCase]
    methods: list[CandidateEvaluationSummary]
    groups: list[CandidateEvaluationSummary]
    critical_regressions: int
