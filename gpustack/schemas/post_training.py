import math
import re
from datetime import datetime, timezone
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
from sqlalchemy import (
    BigInteger,
    Column,
    Double,
    Index,
    Integer,
    JSON,
    String,
    Text,
    UniqueConstraint,
)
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
    "no_vllm_training_worker",
    "gpu_pinning_unavailable",
    "insufficient_gpu_memory",
    "insufficient_gpu_count",
    "insufficient_free_gpus",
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
    # Newest ready version; ``None`` for an inline dataset read as virtual v1.
    latest_version_id: Optional[int] = None


DatasetStorage = Literal["s3", "inline"]
DatasetVersionState = Literal["ready", "deleted"]
DatasetVersionSplit = Literal["train", "validation", "evaluation"]
DatasetTrainingSplit = Literal["train", "validation"]
DATASET_VERSION_SPLITS: tuple[DatasetVersionSplit, ...] = (
    "train",
    "validation",
    "evaluation",
)
# Version split names and the inline columns holding the same rows.
SPLIT_COLUMNS: dict[str, DatasetSplit] = {
    "train": "rows",
    "validation": "validation_rows",
    "evaluation": "evaluation_rows",
}
COLUMN_SPLITS: dict[str, DatasetVersionSplit] = {
    column: split for split, column in SPLIT_COLUMNS.items()
}


class PostTrainingDatasetVersion(SQLModel, table=True):
    """One immutable snapshot of a dataset's splits.

    ``splits`` maps a split name to ``{"key", "sha256", "size_bytes",
    "row_count"}``; an inline version has no ``key`` and reads the dataset's
    row columns. ``facts`` holds per-recipe validation computed at upload.
    """

    __tablename__ = "post_training_dataset_versions"
    __table_args__ = (
        UniqueConstraint(
            "dataset_id", "version", name="uq_post_training_dataset_version"
        ),
    )

    id: Optional[int] = Field(default=None, primary_key=True)
    dataset_id: int = Field(foreign_key="post_training_datasets.id", index=True)
    version: int
    storage: str = Field(sa_column=Column(String(16), nullable=False))
    state: str = Field(
        default="ready", sa_column=Column(String(16), nullable=False, index=True)
    )
    splits: dict = Field(sa_column=Column(JSON, nullable=False))
    facts: Optional[dict] = Field(
        default=None, sa_column=Column(JSON(none_as_null=True))
    )
    source: Optional[dict] = Field(
        default=None, sa_column=Column(JSON(none_as_null=True))
    )
    created_by: Optional[int] = Field(
        default=None, foreign_key="principals.id", ondelete="SET NULL"
    )
    created_at: Optional[datetime] = Field(
        default_factory=lambda: datetime.now(timezone.utc), sa_type=UTCDateTime
    )


class DatasetSplitPublic(BaseModel):
    row_count: int
    size_bytes: Optional[int] = None
    sha256: Optional[str] = None


class DatasetRecipeFact(BaseModel):
    ok: bool
    error: Optional[str] = InputField(None, exclude_if=lambda v: v is None)


class DatasetVersionFacts(BaseModel):
    recipes: dict[RecipeName, DatasetRecipeFact] = InputField(default_factory=dict)
    max_chars: int = 0


class PostTrainingDatasetVersionPublic(BaseModel):
    # ``None`` for the virtual v1 of an inline dataset that has no version rows.
    id: Optional[int] = None
    dataset_id: int
    version: int
    storage: DatasetStorage
    state: DatasetVersionState
    splits: dict[DatasetVersionSplit, DatasetSplitPublic]
    facts: Optional[DatasetVersionFacts] = None
    source: Optional[dict] = None
    created_by: Optional[int] = None
    created_at: Optional[datetime] = None
    latest: bool = False
    # Training jobs pinned to this version, and those not yet finished.
    job_count: int = 0
    active_job_count: int = 0


class DatasetVersionPreview(DatasetPreview):
    version: int
    split: DatasetVersionSplit
    offset: int


class PostTrainingStorage(BaseModel):
    backend: DatasetStorage
    max_bytes: int


class PostTrainingDatasetPublic(BaseModel):
    id: int
    name: str
    row_count: int
    validation_row_count: int
    evaluation_row_count: int
    created_at: datetime
    archived_at: Optional[datetime] = None

    sources: Optional[dict[DatasetSplit, DatasetSource]] = None
    latest_version_id: Optional[int] = None
    latest_version: int = 1
    storage: DatasetStorage = "inline"
    splits: dict[DatasetVersionSplit, DatasetSplitPublic] = InputField(
        default_factory=dict
    )

    @model_validator(mode="after")
    def fill_inline_splits(self):
        """Describe an inline dataset's splits from its stored row counts."""
        if not self.splits and self.storage == "inline":
            counts = (
                ("train", self.row_count),
                ("validation", self.validation_row_count),
                ("evaluation", self.evaluation_row_count),
            )
            self.splits = {
                split: DatasetSplitPublic(row_count=count)
                for split, count in counts
                if count
            }
        return self


class PostTrainingDatasetInput(BaseModel):
    id: int
    rows: list[TrainingRecord]
    validation_rows: list[TrainingRecord]


class DatasetSplitObject(BaseModel):
    url: str
    sha256: str
    size_bytes: int
    row_count: int


class PostTrainingDatasetObjects(BaseModel):
    """Training splits a Worker downloads from object storage before it starts.

    The held-out evaluation split is never part of a training payload.
    """

    id: int
    version: int
    storage: Literal["s3"] = "s3"
    splits: dict[DatasetTrainingSplit, DatasetSplitObject]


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


TrainingErrorCategory = Literal[
    "oom",
    "device",
    "model_load",
    "input",
    "network",
    "executor",
    "worker_lost",
    "timeout",
    "unknown",
]
TrainingDistributedBackend = Literal["ddp", "zero2", "zero3"]
MAX_TRAINING_GPUS = 8
TRAINING_EXECUTOR_NAME = "ms-swift"
DEFAULT_MAX_STEPS = 5
TargetModule = Annotated[
    str, InputField(min_length=1, max_length=128, pattern=r"^[A-Za-z0-9_.]+$")
]


class CommonTrainingOptions(BaseModel):
    """Executor parameters shared by every recipe; unknown keys are rejected."""

    model_config = ConfigDict(extra="forbid", strict=True)

    num_train_epochs: Optional[FiniteFloat] = InputField(None, ge=0.01, le=100)
    learning_rate: FiniteFloat = InputField(1e-4, ge=1e-7, le=0.01)
    per_device_train_batch_size: int = InputField(1, ge=1, le=64)
    gradient_accumulation_steps: int = InputField(1, ge=1, le=256)
    max_length: int = InputField(2048, ge=64, le=32768)
    lora_rank: int = InputField(8, ge=1, le=256)
    lora_alpha: int = InputField(32, ge=1, le=512)
    lora_dropout: FiniteFloat = InputField(0.05, ge=0, le=0.5)
    target_modules: Literal["all-linear"] | list[TargetModule] = InputField(
        "all-linear"
    )
    gradient_checkpointing: bool = True
    distributed: TrainingDistributedBackend = "ddp"
    save_steps: int = InputField(50, ge=1, le=100000)
    eval_steps: Optional[int] = InputField(None, ge=1, le=100000)
    seed: int = InputField(42, ge=0, le=2**31 - 1)
    warmup_ratio: FiniteFloat = InputField(0.05, ge=0, le=0.5)
    lr_scheduler_type: Literal["cosine", "linear", "constant"] = "cosine"

    @field_validator("target_modules")
    @classmethod
    def bounded_modules(cls, value):
        if isinstance(value, list):
            if not 1 <= len(value) <= 32:
                raise ValueError("Specify between 1 and 32 target modules")
            if len(set(value)) != len(value):
                raise ValueError("Target modules must not repeat")
        return value


class SftTrainingOptions(CommonTrainingOptions):
    pass


class DpoTrainingOptions(CommonTrainingOptions):
    beta: FiniteFloat = InputField(0.1, ge=0.0001, le=1)
    loss_type: Literal["sigmoid", "ipo", "hinge"] = "sigmoid"


class GrpoTrainingOptions(CommonTrainingOptions):
    learning_rate: FiniteFloat = InputField(1e-5, ge=1e-7, le=0.01)
    num_generations: int = InputField(8, ge=2, le=64)
    max_completion_length: int = InputField(512, ge=16, le=8192)
    temperature: FiniteFloat = InputField(1.0, ge=0.1, le=2)
    top_p: FiniteFloat = InputField(1.0, ge=0.05, le=1)
    beta: FiniteFloat = InputField(0.04, ge=0, le=1)
    use_vllm: bool = False
    vllm_gpu_memory_utilization: FiniteFloat = InputField(0.4, ge=0.1, le=0.9)


class AgenticGrpoTrainingOptions(GrpoTrainingOptions):
    max_turns: int = InputField(4, ge=1, le=16)


class OpdTrainingOptions(CommonTrainingOptions):
    learning_rate: FiniteFloat = InputField(1e-5, ge=1e-7, le=0.01)
    lmbda: FiniteFloat = InputField(1.0, ge=0, le=1)
    beta: FiniteFloat = InputField(0.5, ge=0, le=1)
    temperature: FiniteFloat = InputField(0.9, ge=0.1, le=2)
    max_completion_length: int = InputField(512, ge=16, le=8192)


TrainingOptions = (
    SftTrainingOptions
    | DpoTrainingOptions
    | GrpoTrainingOptions
    | AgenticGrpoTrainingOptions
    | OpdTrainingOptions
)
TRAINING_OPTIONS_MODELS: dict[str, type[CommonTrainingOptions]] = {
    "sft-lora": SftTrainingOptions,
    "dpo": DpoTrainingOptions,
    "grpo": GrpoTrainingOptions,
    "agentic-grpo": AgenticGrpoTrainingOptions,
    "opd": OpdTrainingOptions,
}


def legacy_training_options(recipe: str, legacy: Optional[dict]) -> dict:
    """Keep the legacy per-recipe options that the unified schema still accepts.

    Args:
        recipe: The job recipe that selects the target options model.
        legacy: ``dpo_options`` or ``opd_options`` as submitted or stored.

    Returns:
        The subset of keys understood by the recipe's options model.
    """
    fields = TRAINING_OPTIONS_MODELS[recipe].model_fields
    return {key: value for key, value in (legacy or {}).items() if key in fields}


def _grpo_accumulation(options: GrpoTrainingOptions, gpu_count: int) -> None:
    group = options.per_device_train_batch_size * gpu_count
    if "gradient_accumulation_steps" not in options.model_fields_set:
        # Default to the smallest accumulation that forms whole generation groups.
        options.gradient_accumulation_steps = options.num_generations // math.gcd(
            group, options.num_generations
        )
    if (group * options.gradient_accumulation_steps) % options.num_generations:
        raise ValueError(
            "per_device_train_batch_size * gradient_accumulation_steps * gpu_count "
            "must be divisible by num_generations"
        )


def resolve_training_options(
    recipe: str,
    options: Optional[CommonTrainingOptions | dict],
    legacy: Optional[dict] = None,
    gpu_count: int = 1,
) -> CommonTrainingOptions:
    """Return the recipe's complete options with defaults filled in.

    Args:
        recipe: The job recipe.
        options: Unified ``training_options``; it wins over ``legacy``.
        legacy: Legacy ``dpo_options``/``opd_options`` used when ``options`` is
            absent.
        gpu_count: Whole GPUs requested, needed by the GRPO batch rule.

    Returns:
        A validated options model for the recipe.
    """
    model = TRAINING_OPTIONS_MODELS[recipe]
    if isinstance(options, CommonTrainingOptions):
        resolved = options.model_copy()
    elif options is not None:
        resolved = model.model_validate(options)
    else:
        resolved = model.model_validate(legacy_training_options(recipe, legacy))
    if isinstance(resolved, GrpoTrainingOptions):
        _grpo_accumulation(resolved, gpu_count)
    return resolved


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
    training_options: Optional[dict] = None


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


# Automatic requeues on a larger GPU after an out-of-memory failure.
DEFAULT_OOM_RETRY_LIMIT = 1
MAX_OOM_RETRY_LIMIT = 3


class PostTrainingJobCreate(BaseModel):
    name: str = InputField(min_length=1, max_length=120)
    dataset_id: int = InputField(gt=0)
    # Defaults to the dataset's newest ready version.
    dataset_version_id: Optional[int] = InputField(None, gt=0)
    recipe: RecipeName
    model_id: Optional[str] = InputField(None, min_length=1, max_length=512)
    model_source: Optional[TrainingModelSource] = None
    teacher_model_id: Optional[str] = InputField(None, min_length=1, max_length=512)
    teacher_model_source: Optional[TrainingModelSource] = None
    cluster_id: Optional[int] = InputField(None, gt=0)
    max_steps: Optional[int] = InputField(default=None, ge=1, le=100000)
    min_gpu_memory_gib: Optional[int] = InputField(None, strict=True, ge=1, le=1024)
    gpu_count: int = InputField(1, strict=True, ge=1, le=MAX_TRAINING_GPUS)
    oom_retry_limit: int = InputField(
        DEFAULT_OOM_RETRY_LIMIT, strict=True, ge=0, le=MAX_OOM_RETRY_LIMIT
    )
    training_options: Optional[TrainingOptions] = None
    opd_options: Optional[OpdOptions] = None
    dpo_options: Optional[DpoOptions] = None

    @field_validator("training_options", mode="before")
    @classmethod
    def recipe_training_options(cls, value, info):
        model = TRAINING_OPTIONS_MODELS.get(info.data.get("recipe"))
        if value is None or model is None or isinstance(value, BaseModel):
            return value
        return model.model_validate(value)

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
        if (
            self.training_options is not None
            and type(self.training_options) is not TRAINING_OPTIONS_MODELS[self.recipe]
        ):
            raise ValueError("Training options do not match the recipe")
        legacy = self.opd_options or self.dpo_options
        self.training_options = resolve_training_options(
            self.recipe,
            self.training_options,
            legacy.model_dump(exclude_unset=True) if legacy else None,
            self.gpu_count,
        )
        if self.training_options.num_train_epochs is not None:
            if self.max_steps is not None:
                raise ValueError(
                    "Set either max_steps or training_options.num_train_epochs"
                )
        elif self.max_steps is None:
            self.max_steps = DEFAULT_MAX_STEPS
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
        Index("ix_post_training_jobs_lease", "state", "heartbeat_at"),
    )

    id: Optional[int] = Field(default=None, primary_key=True)
    owner_principal_id: Optional[int] = Field(
        default=None, foreign_key="principals.id", ondelete="SET NULL", index=True
    )
    cluster_id: Optional[int] = Field(
        default=None, foreign_key="clusters.id", ondelete="SET NULL", index=True
    )
    dataset_id: int = Field(foreign_key="post_training_datasets.id")
    # Frozen dataset version; ``None`` reads the dataset's inline rows (v1).
    dataset_version_id: Optional[int] = Field(
        default=None, foreign_key="post_training_dataset_versions.id", index=True
    )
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
    training_options: Optional[dict] = Field(
        default=None, sa_column=Column(JSON(none_as_null=True))
    )
    max_steps: Optional[int] = None
    gpu_count: int = Field(
        default=1, sa_column=Column(Integer, nullable=False, server_default="1")
    )
    min_gpu_memory_gib: Optional[int] = None
    resource_estimate: Optional[dict] = Field(
        default=None, sa_column=Column(JSON(none_as_null=True))
    )
    assigned_gpu: Optional[dict] = Field(
        default=None, sa_column=Column(JSON(none_as_null=True))
    )
    assigned_gpus: Optional[list[dict]] = Field(
        default=None, sa_column=Column(JSON(none_as_null=True))
    )
    executor: Optional[dict] = Field(
        default=None, sa_column=Column(JSON(none_as_null=True))
    )
    state: str = Field(default="queued", max_length=16, index=True)
    attempt: int = 0
    started_at: Optional[datetime] = Field(default=None, sa_type=UTCDateTime)
    heartbeat_at: Optional[datetime] = Field(default=None, sa_type=UTCDateTime)
    error_category: Optional[str] = Field(default=None, sa_column=Column(String(32)))
    error: Optional[str] = Field(default=None, sa_column=Column(Text))
    oom_retry_limit: int = Field(
        default=DEFAULT_OOM_RETRY_LIMIT,
        sa_column=Column(
            Integer, nullable=False, server_default=str(DEFAULT_OOM_RETRY_LIMIT)
        ),
    )
    oom_retries: int = Field(
        default=0, sa_column=Column(Integer, nullable=False, server_default="0")
    )
    retry_note: Optional[str] = Field(default=None, sa_column=Column(Text))
    # Largest per-GPU capacity (whole GiB, rounded up) on which this job's
    # configuration ran out of memory; feeds later estimates of the same setup.
    oom_gpu_memory_gib: Optional[int] = None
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


OutputKind = Literal["checkpoint", "artifact"]
OutputState = Literal["uploading", "ready"]
OUTPUT_FILE_LIMIT = 1000
OUTPUT_PATH_LENGTH = 512
# S3 allows at most 10000 parts in one multipart upload.
OUTPUT_MAX_PARTS = 10000


class PostTrainingOutput(SQLModel, table=True):
    """A checkpoint or trained artifact a Worker stored in S3-compatible storage.

    ``files`` lists ``{"path", "size_bytes", "sha256"}`` relative to
    ``key_prefix``; the object key of a file is ``{key_prefix}/{path}``.
    ``multipart`` maps a path to the upload id of a multipart upload that is
    still in flight. Only ``ready`` rows are read by consumers.
    """

    __tablename__ = "post_training_outputs"
    __table_args__ = (
        Index("ix_post_training_outputs_job_kind_state", "job_id", "kind", "state"),
    )

    id: Optional[int] = Field(default=None, primary_key=True)
    job_id: int = Field(
        foreign_key="post_training_jobs.id", ondelete="CASCADE", index=True
    )
    attempt: int
    # The uploading Worker; kept after the Worker is deleted, so no foreign key.
    worker_id: Optional[int] = None
    kind: str = Field(sa_column=Column(String(16), nullable=False))
    name: str = Field(sa_column=Column(String(256), nullable=False))
    step: Optional[int] = None
    state: str = Field(
        default="uploading", sa_column=Column(String(16), nullable=False)
    )
    storage: str = Field(default="s3", sa_column=Column(String(16), nullable=False))
    key_prefix: str = Field(default="", sa_column=Column(String(512), nullable=False))
    files: list[dict] = Field(
        default_factory=list, sa_column=Column(JSON, nullable=False)
    )
    multipart: Optional[dict] = Field(
        default=None, sa_column=Column(JSON(none_as_null=True))
    )
    size_bytes: int = Field(default=0, sa_column=Column(BigInteger, nullable=False))
    manifest_sha256: Optional[str] = Field(default=None, sa_column=Column(String(64)))
    created_at: Optional[datetime] = Field(
        default_factory=lambda: datetime.now(timezone.utc), sa_type=UTCDateTime
    )
    completed_at: Optional[datetime] = Field(default=None, sa_type=UTCDateTime)


class OutputFileManifest(BaseModel):
    path: str = InputField(min_length=1, max_length=OUTPUT_PATH_LENGTH)
    size_bytes: int = InputField(ge=0)
    sha256: str = InputField(pattern=r"^[0-9a-f]{64}$")


class PostTrainingOutputRegister(BaseModel):
    worker_id: int = InputField(gt=0)
    job_id: int = InputField(gt=0)
    attempt: int = InputField(gt=0)
    kind: OutputKind
    name: str = InputField(min_length=1, max_length=256)
    step: Optional[int] = InputField(None, ge=1)
    files: list[OutputFileManifest] = InputField(
        min_length=1, max_length=OUTPUT_FILE_LIMIT
    )


class OutputUploadPart(BaseModel):
    number: int
    url: str


class OutputFileUpload(BaseModel):
    """How a Worker uploads one file: one presigned PUT, or presigned parts.

    The URLs are credentials: never log or persist them.
    """

    path: str
    method: Literal["PUT", "MULTIPART"]
    url: Optional[str] = InputField(None, exclude_if=lambda value: value is None)
    part_size: Optional[int] = InputField(None, exclude_if=lambda value: value is None)
    parts: Optional[list[OutputUploadPart]] = InputField(
        None, exclude_if=lambda value: value is None
    )


class PostTrainingOutputUploads(BaseModel):
    id: int
    uploads: list[OutputFileUpload]


class OutputPartEtags(BaseModel):
    path: str = InputField(min_length=1, max_length=OUTPUT_PATH_LENGTH)
    etags: list[Annotated[str, InputField(min_length=1, max_length=256)]] = InputField(
        min_length=1, max_length=OUTPUT_MAX_PARTS
    )


class PostTrainingOutputComplete(BaseModel):
    worker_id: int = InputField(gt=0)
    job_id: int = InputField(gt=0)
    attempt: int = InputField(gt=0)
    parts: list[OutputPartEtags] = InputField(
        default_factory=list, max_length=OUTPUT_FILE_LIMIT
    )


class PostTrainingOutputPublic(BaseModel):
    id: int
    attempt: int
    kind: OutputKind
    name: str
    step: Optional[int] = None
    state: OutputState
    storage: Literal["s3"] = "s3"
    size_bytes: int
    file_count: int
    manifest_sha256: Optional[str] = None
    # The job's resume checkpoint, or the artifact of its succeeded attempt.
    current: bool = False
    created_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None


class CheckpointSourceFile(OutputFileManifest):
    url: str


class PostTrainingCheckpointSource(BaseModel):
    """The stored checkpoint a claimed attempt resumes from.

    URLs are presigned again for every claim and must never be persisted.
    """

    output_id: int
    name: str
    step: Optional[int] = None
    manifest_sha256: Optional[str] = None
    files: list[CheckpointSourceFile]


class PostTrainingJobPublic(BaseModel):
    id: int
    name: str
    dataset_id: int
    dataset_version_id: Optional[int] = None
    # Version number of the frozen dataset; inline rows are version 1.
    dataset_version: Optional[int] = None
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
    max_steps: Optional[int] = None
    gpu_count: int = 1
    training_options: Optional[dict] = None
    min_gpu_memory_gib: Optional[int] = None
    resource_estimate: Optional[TrainingResourceEstimate] = None
    assigned_gpu: Optional[TrainingGPUAssignment] = None
    assigned_gpus: list[TrainingGPUAssignment] = InputField(default_factory=list)
    executor: Optional[dict] = None
    state: str
    attempt: int
    worker_id: Optional[int]
    error: Optional[str]
    error_category: Optional[TrainingErrorCategory] = None
    oom_retry_limit: int = DEFAULT_OOM_RETRY_LIMIT
    oom_retries: int = 0
    retry_note: Optional[str] = None
    heartbeat_at: Optional[datetime] = None
    started_at: Optional[datetime] = None
    artifact: Optional[str]
    checkpoint: Optional[str]
    created_at: datetime
    updated_at: datetime

    @field_validator("gpu_count", mode="before")
    @classmethod
    def stored_gpu_count(cls, value):
        return 1 if value is None else value

    @field_validator("oom_retry_limit", mode="before")
    @classmethod
    def stored_oom_retry_limit(cls, value):
        return DEFAULT_OOM_RETRY_LIMIT if value is None else value

    @field_validator("oom_retries", mode="before")
    @classmethod
    def stored_oom_retries(cls, value):
        return 0 if value is None else value

    @field_validator("assigned_gpus", mode="before")
    @classmethod
    def stored_assignments(cls, value):
        return [] if value is None else value

    @model_validator(mode="after")
    def fill_legacy_fields(self):
        """Present jobs stored before multi-GPU training in the unified shape."""
        if not self.assigned_gpus and self.assigned_gpu is not None:
            self.assigned_gpus = [self.assigned_gpu]
        if self.assigned_gpu is None and self.assigned_gpus:
            self.assigned_gpu = self.assigned_gpus[0]
        if self.training_options is None:
            legacy = self.opd_options or self.dpo_options
            try:
                resolved = resolve_training_options(
                    self.recipe,
                    None,
                    legacy.model_dump() if legacy else None,
                    self.gpu_count,
                )
            except ValueError:
                # Older runners accepted values outside today's ranges (e.g. an
                # 8-token OPD completion). Show what the job actually ran with
                # over the recipe defaults instead of hiding its options; a
                # resume of such a job fails the runner's own validation.
                defaults = TRAINING_OPTIONS_MODELS[self.recipe]().model_dump(
                    mode="json"
                )
                legacy_values = legacy_training_options(
                    self.recipe, legacy.model_dump() if legacy else None
                )
                self.training_options = {**defaults, **legacy_values}
                return self
            self.training_options = resolved.model_dump(mode="json")
        return self


class PostTrainingClaim(PostTrainingJobPublic):
    model_revision: Optional[str] = None
    teacher_model_revision: Optional[str] = None
    dataset: PostTrainingDatasetObjects | PostTrainingDatasetInput
    # "s3" when checkpoints and the artifact go to shared object storage.
    output_storage: Optional[Literal["s3"]] = None
    checkpoint_source: Optional[PostTrainingCheckpointSource] = None


class PostTrainingClaimRequest(BaseModel):
    worker_id: int = InputField(gt=0)


class PostTrainingJobClaimRequest(PostTrainingClaimRequest):
    supports_gpu_pinning: bool = False


class PostTrainingClaimsRequest(PostTrainingJobClaimRequest):
    max_new: int = InputField(1, ge=0, le=MAX_TRAINING_GPUS)
    # Whether the Worker's training image ships vLLM for GRPO rollouts.
    vllm_rollout: bool = False


class PostTrainingClaims(BaseModel):
    attempts: list[PostTrainingClaim]


RelativeOutput = Annotated[
    str, InputField(min_length=1, max_length=256, pattern=r"^[a-zA-Z0-9/_\-.]+$")
]


# Workers may resend every point of an attempt; seq deduplicates the overlap.
MAX_REPORTED_METRICS = 50000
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
        default_factory=list, max_length=MAX_REPORTED_METRICS
    )
    trajectories: list[TrainingTrajectoryEvent] = InputField(
        default_factory=list, max_length=MAX_TRAJECTORY_EVENTS
    )
    logs: Optional[str] = InputField(None, max_length=TRAINING_LOG_LIMIT)
    artifact: Optional[RelativeOutput] = None
    checkpoint: Optional[RelativeOutput] = None
    error: Optional[str] = InputField(None, max_length=2000)
    error_category: Optional[TrainingErrorCategory] = None
    image_digest: Optional[str] = InputField(
        None, min_length=1, max_length=128, pattern=r"^[A-Za-z0-9_+.:@/-]+$"
    )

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
