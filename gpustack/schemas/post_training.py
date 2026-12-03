import re
from datetime import datetime
from pathlib import PurePosixPath
from typing import Annotated, Literal, Optional

from pydantic import (
    BaseModel,
    ConfigDict,
    Field as InputField,
    FiniteFloat,
    field_validator,
    model_validator,
)
from sqlalchemy import Column, Double, Index, JSON, String, Text, UniqueConstraint
from sqlmodel import Field, SQLModel

from gpustack.mixins import BaseModelMixin
from gpustack.schemas.common import UTCDateTime
from gpustack.schemas.post_training_calibration import TrainingCalibrationRuntime

RecipeName = Literal["sft-lora", "grpo", "opd", "dpo", "agentic-grpo"]
ReportState = Literal["running", "succeeded", "failed", "cancelled"]
EvaluationMethod = Literal["text", "json", "numeric", "preference", "tool"]
TrainingModelSource = Literal["huggingface", "modelscope", "local_path"]
TrainingQueueReason = Literal[
    "no_training_worker",
    "worker_unavailable",
    "no_cuda_worker",
    "gpu_pinning_unavailable",
    "insufficient_gpu_memory",
    "inference_busy",
    "training_busy",
    "waiting_for_assignment",
]
TRAINING_LOG_LIMIT = 65536

_MODEL_REPOSITORY = re.compile(
    r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,95}/[A-Za-z0-9_][A-Za-z0-9_.-]{0,95}"
)


class TrainingMessage(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str = InputField(min_length=1, max_length=16384)

    @field_validator("content")
    @classmethod
    def nonblank_content(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Message content must not be blank")
        return value


class TrainingRecord(BaseModel):
    messages: list[TrainingMessage] = InputField(min_length=1, max_length=64)
    answer: Optional[str] = InputField(None, max_length=16384)
    chosen: Optional[str] = InputField(None, max_length=16384)
    rejected: Optional[str] = InputField(None, max_length=16384)
    facts: Optional[
        dict[
            Annotated[str, InputField(min_length=1, max_length=128)],
            Annotated[str, InputField(min_length=1, max_length=4096)],
        ]
    ] = InputField(None, min_length=1, max_length=32)

    evaluation_method: Optional[EvaluationMethod] = None
    group: Optional[str] = InputField(None, min_length=1, max_length=80)
    critical: bool = False

    @field_validator("group")
    @classmethod
    def nonblank_group(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        if not value.strip():
            raise ValueError("Evaluation group must not be blank")
        return value.strip()

    @field_validator("facts")
    @classmethod
    def nonblank_facts(
        cls, value: Optional[dict[str, str]]
    ) -> Optional[dict[str, str]]:
        if value and any(
            not key.strip() or not text.strip() for key, text in value.items()
        ):
            raise ValueError("Fact names and values must not be blank")
        return value

    @field_validator("messages")
    @classmethod
    def has_user_turn(cls, value: list[TrainingMessage]) -> list[TrainingMessage]:
        if not any(message.role == "user" for message in value):
            raise ValueError("A record must include a user message")
        return value


DatasetSplit = Literal["rows", "validation_rows", "evaluation_rows"]
DatasetStatusFilter = Literal["active", "archived", "all"]
DatasetSourceProvider = Literal["huggingface", "modelscope"]
DatasetSourceSort = Literal["trending", "likes", "downloads", "updated"]


class DatasetSourceSearch(BaseModel):
    provider: DatasetSourceProvider
    query: str = InputField(min_length=1, max_length=80)


class DatasetSourceBrowse(BaseModel):
    provider: DatasetSourceProvider
    query: Optional[str] = InputField(None, max_length=120)
    sort: DatasetSourceSort = "trending"


class DatasetSourceBrowseResult(BaseModel):
    repository: str
    likes: Optional[int] = None
    downloads: Optional[int] = None
    updated_at: Optional[str] = None


class DatasetRepositoryRequest(BaseModel):
    provider: DatasetSourceProvider
    repository: str = InputField(
        min_length=1, max_length=192, pattern=r"^[\w.-]+(?:/[\w.-]+)?$"
    )
    revision: Optional[str] = InputField(None, min_length=1, max_length=128)


class DatasetSourceDirectoryRequest(DatasetRepositoryRequest):
    provider: Literal["modelscope"]
    revision: str = InputField(pattern=r"^[a-fA-F0-9]{40}$")
    directory: str = InputField("", max_length=512)
    page: int = InputField(1, ge=1)


class DatasetFileRequest(DatasetRepositoryRequest):
    revision: str = InputField(min_length=1, max_length=128)
    path: str = InputField(min_length=1, max_length=512)


class DatasetSourcePart(BaseModel):
    path: str = InputField(min_length=1, max_length=512)
    sha256: str = InputField(pattern=r"^[a-f0-9]{64}$")


class DatasetSource(DatasetFileRequest):
    sha256: str = InputField(pattern=r"^[a-f0-9]{64}$")
    config: Optional[str] = InputField(
        None, min_length=1, max_length=128, exclude_if=lambda v: v is None
    )
    split: Optional[str] = InputField(
        None, min_length=1, max_length=128, exclude_if=lambda v: v is None
    )
    files: Optional[list[DatasetSourcePart]] = InputField(
        None, min_length=1, max_length=64, exclude_if=lambda v: v is None
    )

    @model_validator(mode="after")
    def validate_manifest(self):
        if self.files:
            if (self.path, self.sha256) != (self.files[0].path, self.files[0].sha256):
                raise ValueError(
                    "The first dataset file must match the source path and digest"
                )
            if len({part.path for part in self.files}) != len(self.files):
                raise ValueError("A dataset source cannot include the same file twice")
        return self

    def source_parts(self) -> list[DatasetSourcePart]:
        return self.files or [DatasetSourcePart(path=self.path, sha256=self.sha256)]


class DatasetSourceFiles(BaseModel):
    revision: str
    files: list[str]


class DatasetCatalogSplit(BaseModel):
    name: str
    files: list[str]
    unavailable: bool = False


class DatasetCatalogConfig(BaseModel):
    name: str
    splits: list[DatasetCatalogSplit]


class DatasetSourceDirectory(BaseModel):
    directories: list[str]
    files: list[str]
    file_sizes: dict[str, int]
    page: int
    total_pages: int


class DatasetSourceCatalog(DatasetSourceFiles):
    readme: Optional[str] = None
    configs: list[DatasetCatalogConfig] = InputField(default_factory=list)
    file_sizes: dict[str, int] = InputField(default_factory=dict)
    directory: Optional[DatasetSourceDirectory] = InputField(
        None, exclude_if=lambda v: v is None
    )


class DatasetSourceFile(BaseModel):
    revision: str
    content: str
    sha256: str


class DatasetPreview(BaseModel):
    total: int
    rows: list[TrainingRecord]
    source: Optional[DatasetSource] = None


class PostTrainingDatasetCreate(BaseModel):
    name: str = InputField(min_length=1, max_length=120)
    rows: list[TrainingRecord] = InputField(min_length=1, max_length=1000)
    validation_rows: list[TrainingRecord] = InputField(
        default_factory=list, max_length=1000
    )
    evaluation_rows: list[TrainingRecord] = InputField(
        default_factory=list, max_length=1000
    )
    sources: Optional[dict[DatasetSplit, DatasetSource]] = None


class PostTrainingDatasetUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: Optional[str] = InputField(default=None, min_length=1, max_length=120)
    archived: Optional[bool] = InputField(default=None, strict=True)

    @field_validator("name")
    @classmethod
    def nonblank_name(cls, name: Optional[str]) -> Optional[str]:
        if name is None:
            return None
        if not name.strip():
            raise ValueError("Dataset name must not be blank")
        return name.strip()

    @model_validator(mode="after")
    def require_change(self):
        if self.name is None and self.archived is None:
            raise ValueError("Specify a dataset name or archive state")
        return self


class PostTrainingDataset(SQLModel, BaseModelMixin, table=True):
    __tablename__ = "post_training_datasets"

    id: Optional[int] = Field(default=None, primary_key=True)
    owner_principal_id: Optional[int] = Field(
        default=None, foreign_key="principals.id", ondelete="SET NULL"
    )
    name: str = Field(max_length=120)
    archived_at: Optional[datetime] = Field(default=None, sa_type=UTCDateTime)
    sources: Optional[dict] = Field(default=None, sa_column=Column(JSON))
    row_count: int
    validation_row_count: int
    evaluation_row_count: int
    rows: list[dict] = Field(sa_column=Column(JSON, nullable=False))
    validation_rows: list[dict] = Field(sa_column=Column(JSON, nullable=False))
    evaluation_rows: list[dict] = Field(sa_column=Column(JSON, nullable=False))


class PostTrainingDatasetPublic(BaseModel):
    id: int
    name: str
    row_count: int
    validation_row_count: int
    evaluation_row_count: int
    created_at: datetime
    archived_at: Optional[datetime] = None

    sources: Optional[dict[DatasetSplit, DatasetSource]] = None


class PostTrainingDatasetInput(BaseModel):
    id: int
    rows: list[TrainingRecord]
    validation_rows: list[TrainingRecord]


class LoraTrainingOptions(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    learning_rate: FiniteFloat = InputField(0.0002, ge=1e-7, le=0.01)
    per_device_train_batch_size: int = InputField(1, ge=1, le=4)
    gradient_accumulation_steps: int = InputField(1, ge=1, le=32)
    lora_rank: int = InputField(8, ge=1, le=64)
    lora_alpha: int = InputField(16, ge=1, le=128)


class OpdOptions(LoraTrainingOptions):
    max_completion_length: int = InputField(96, ge=1, le=512)
    temperature: FiniteFloat = InputField(1.0, ge=0.1, le=2)
    top_p: FiniteFloat = InputField(1.0, ge=0.05, le=1)
    beta: FiniteFloat = InputField(0.5, ge=0, le=1)


class DpoOptions(LoraTrainingOptions):
    max_length: int = InputField(1024, ge=64, le=4096)
    beta: FiniteFloat = InputField(0.1, ge=0.0001, le=1)


class PostTrainingRecipe(BaseModel):
    id: RecipeName
    name: str
    model_id: str
    model_ids: list[str] = InputField(default_factory=list)
    teacher_model_id: Optional[str] = InputField(
        None, exclude_if=lambda value: value is None
    )
    opd_options: Optional[OpdOptions] = InputField(
        None, exclude_if=lambda value: value is None
    )
    dpo_options: Optional[DpoOptions] = InputField(
        None, exclude_if=lambda value: value is None
    )


def _validate_model_reference(
    field: str, model_id: Optional[str], source: TrainingModelSource
) -> None:
    if model_id is None:
        raise ValueError(f"{field}_id is required with {field}_source")
    if source == "local_path":
        parts = model_id.removesuffix("/").split("/")[1:]
        if (
            not model_id.startswith("/")
            or not parts
            or {"", ".", ".."}.intersection(parts)
            or "\\" in model_id
            or "%" in model_id
            or any(
                ord(char) < 32 or ord(char) == 127 or 0xD800 <= ord(char) <= 0xDFFF
                for char in model_id
            )
        ):
            raise ValueError(f"{field}_id must be an absolute model directory path")
    elif not _MODEL_REPOSITORY.fullmatch(model_id):
        raise ValueError(f"{field}_id must be a repository ID in owner/name form")


class PostTrainingJobCreate(BaseModel):
    name: str = InputField(min_length=1, max_length=120)
    dataset_id: int = InputField(gt=0)
    recipe: RecipeName
    model_id: Optional[str] = InputField(None, min_length=1, max_length=512)
    model_source: Optional[TrainingModelSource] = None
    teacher_model_id: Optional[str] = InputField(None, min_length=1, max_length=512)
    teacher_model_source: Optional[TrainingModelSource] = None
    cluster_id: Optional[int] = InputField(None, gt=0)
    max_steps: int = InputField(default=5, ge=1, le=200)
    min_gpu_memory_gib: Optional[int] = InputField(None, strict=True, ge=1, le=1024)
    opd_options: Optional[OpdOptions] = None
    dpo_options: Optional[DpoOptions] = None

    @model_validator(mode="after")
    def validate_model_selections(self):
        if self.model_source is not None:
            _validate_model_reference("model", self.model_id, self.model_source)

        if self.teacher_model_id is None and self.teacher_model_source is None:
            return self
        if self.recipe != "opd":
            raise ValueError("Teacher models require the OPD recipe")
        if self.teacher_model_source is None:
            raise ValueError("teacher_model_source is required with teacher_model_id")
        _validate_model_reference(
            "teacher_model", self.teacher_model_id, self.teacher_model_source
        )
        return self

    @model_validator(mode="after")
    def validate_recipe_options(self):
        if self.opd_options is not None and self.recipe != "opd":
            raise ValueError("OPD options require the OPD recipe")
        if self.dpo_options is not None and self.recipe != "dpo":
            raise ValueError("DPO options require the DPO recipe")
        return self


class TrainingGPUAssignment(BaseModel):
    index: int
    uuid: str
    name: str
    memory_bytes: Optional[int]
    required_memory_gib: Optional[int] = InputField(
        None, exclude_if=lambda v: v is None
    )


class TrainingResourceEstimate(BaseModel):
    schema_version: Optional[int] = None
    estimator_version: Optional[str] = None
    evidence: Optional[dict] = None
    breakdown: Optional[dict] = None
    method: Literal["static_v1", "unavailable"]
    bf16_gib: Optional[int] = None
    fp32_gib: Optional[int] = None
    bf16_peak_phase: Optional[str] = None
    fp32_peak_phase: Optional[str] = None
    prompt_tokens: Optional[int] = None
    prompt_tokens_assumed: bool = False
    assumptions: list[str] = InputField(default_factory=list)


class PostTrainingJob(SQLModel, BaseModelMixin, table=True):
    __tablename__ = "post_training_jobs"
    __table_args__ = (
        Index("ix_post_training_jobs_queue", "cluster_id", "state", "id"),
    )

    id: Optional[int] = Field(default=None, primary_key=True)
    owner_principal_id: Optional[int] = Field(
        default=None, foreign_key="principals.id", ondelete="SET NULL", index=True
    )
    cluster_id: Optional[int] = Field(
        default=None, foreign_key="clusters.id", ondelete="SET NULL", index=True
    )
    dataset_id: int = Field(foreign_key="post_training_datasets.id")
    worker_id: Optional[int] = Field(
        default=None, foreign_key="workers.id", ondelete="SET NULL", index=True
    )
    name: str = Field(max_length=120)
    recipe: str = Field(max_length=32)
    model_id: str = Field(max_length=512)
    model_source: Optional[TrainingModelSource] = Field(
        default=None, sa_column=Column(String(16))
    )
    teacher_model_id: Optional[str] = Field(default=None, max_length=512)
    teacher_model_source: Optional[TrainingModelSource] = Field(
        default=None, sa_column=Column(String(16))
    )
    opd_options: Optional[dict[str, float | int]] = Field(
        default=None, sa_column=Column(JSON(none_as_null=True))
    )
    dpo_options: Optional[dict[str, float | int]] = Field(
        default=None, sa_column=Column(JSON(none_as_null=True))
    )
    max_steps: int
    min_gpu_memory_gib: Optional[int] = None
    resource_estimate: Optional[dict] = Field(
        default=None, sa_column=Column(JSON(none_as_null=True))
    )
    assigned_gpu: Optional[dict] = Field(
        default=None, sa_column=Column(JSON(none_as_null=True))
    )
    state: str = Field(default="queued", max_length=16, index=True)
    attempt: int = 0
    error: Optional[str] = Field(default=None, sa_column=Column(Text))
    artifact: Optional[str] = Field(default=None, max_length=256)
    checkpoint: Optional[str] = Field(default=None, max_length=256)


class TrainingMetricInput(BaseModel):
    seq: Optional[int] = InputField(None, ge=1)
    step: int = InputField(ge=0)
    name: str = InputField(min_length=1, max_length=96, pattern=r"^[a-zA-Z0-9/_\-.]+$")
    value: FiniteFloat


class TrainingMetricPublic(BaseModel):
    attempt: int
    seq: int
    step: int
    name: str
    value: float


class PostTrainingMetric(SQLModel, table=True):
    __tablename__ = "post_training_metrics"
    __table_args__ = (
        UniqueConstraint(
            "job_id", "attempt", "seq", name="uq_post_training_metric_seq"
        ),
    )

    id: Optional[int] = Field(default=None, primary_key=True)
    job_id: int = Field(
        foreign_key="post_training_jobs.id", ondelete="CASCADE", index=True
    )
    attempt: int
    seq: int
    step: int
    name: str = Field(sa_column=Column(String(96), nullable=False))
    value: float = Field(sa_column=Column(Double, nullable=False))


class PostTrainingJobPublic(BaseModel):
    id: int
    name: str
    dataset_id: int
    evaluation_row_count: Optional[int] = None
    queue_reason: Optional[TrainingQueueReason] = None
    cluster_id: Optional[int]
    recipe: RecipeName
    model_id: str
    model_source: Optional[TrainingModelSource] = None
    teacher_model_id: Optional[str]
    teacher_model_source: Optional[TrainingModelSource] = None
    opd_options: Optional[OpdOptions] = InputField(
        None, exclude_if=lambda value: value is None
    )
    dpo_options: Optional[DpoOptions] = InputField(
        None, exclude_if=lambda value: value is None
    )
    max_steps: int
    min_gpu_memory_gib: Optional[int] = None
    resource_estimate: Optional[TrainingResourceEstimate] = None
    assigned_gpu: Optional[TrainingGPUAssignment] = None
    state: str
    attempt: int
    worker_id: Optional[int]
    error: Optional[str]
    artifact: Optional[str]
    checkpoint: Optional[str]
    created_at: datetime
    updated_at: datetime


class PostTrainingClaim(PostTrainingJobPublic):
    model_revision: Optional[str] = None
    teacher_model_revision: Optional[str] = None
    dataset: PostTrainingDatasetInput


class PostTrainingClaimRequest(BaseModel):
    worker_id: int = InputField(gt=0)


class PostTrainingJobClaimRequest(PostTrainingClaimRequest):
    supports_gpu_pinning: bool = False


RelativeOutput = Annotated[
    str, InputField(min_length=1, max_length=256, pattern=r"^[a-zA-Z0-9/_\-.]+$")
]


MAX_TRAJECTORY_EVENTS = 512
MAX_TRAJECTORY_LINE_BYTES = 8192

TraceLabel = Annotated[
    str, InputField(min_length=1, max_length=96, pattern=r"^[a-zA-Z0-9/_\-.]+$")
]


class TrainingTrajectoryEvent(BaseModel):
    attempt: int = InputField(gt=0)
    sequence: int = InputField(ge=1, le=MAX_TRAJECTORY_EVENTS)
    event: TraceLabel
    rollout_id: TraceLabel
    step: Optional[int] = InputField(None, ge=0)
    detail: dict[
        TraceLabel,
        Annotated[str, InputField(max_length=4096)] | bool | int | FiniteFloat | None,
    ] = InputField(default_factory=dict, max_length=12)


class PostTrainingWorkerReport(PostTrainingClaimRequest):
    calibration_runtime: Optional[TrainingCalibrationRuntime] = None
    job_id: int = InputField(gt=0)
    attempt: int = InputField(gt=0)
    state: ReportState
    metrics: list[TrainingMetricInput] = InputField(
        default_factory=list, max_length=10000
    )
    trajectories: list[TrainingTrajectoryEvent] = InputField(
        default_factory=list, max_length=MAX_TRAJECTORY_EVENTS
    )
    logs: Optional[str] = InputField(None, max_length=TRAINING_LOG_LIMIT)
    artifact: Optional[RelativeOutput] = None
    checkpoint: Optional[RelativeOutput] = None
    error: Optional[str] = InputField(None, max_length=2000)

    @field_validator("artifact", "checkpoint")
    @classmethod
    def in_output_directory(cls, value: Optional[str]) -> Optional[str]:
        if value is not None:
            path = PurePosixPath(value)
            if path.is_absolute() or ".." in path.parts or not path.parts:
                raise ValueError("An output path must be relative to the job directory")
            if path.as_posix() != value:
                raise ValueError("An output path must be normalized")
        return value
