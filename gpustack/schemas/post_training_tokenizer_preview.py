from datetime import datetime
from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field as InputField,
    field_validator,
    model_validator,
)
from sqlalchemy import Column, JSON, Index
from sqlmodel import Field, SQLModel

from gpustack.mixins import BaseModelMixin
from gpustack.schemas.common import UTCDateTime
from gpustack.schemas.post_training import (
    TRAINING_OPTIONS_MODELS,
    DpoOptions,
    DpoTrainingOptions,
    PostTrainingClaimRequest,
    PostTrainingDatasetInput,
    SftTrainingOptions,
    TrainingModelSource,
    _validate_model_reference,
)

MAX_TOKENIZER_PREVIEW_ROWS = 10
# Matches the ``max_length`` bound of the unified training options.
MAX_PREVIEW_SEQUENCE_LENGTH = 32768
DEFAULT_PREVIEW_SEQUENCE_LENGTH = 1024
PreviewRecipe = Literal["sft-lora", "dpo"]
PreviewState = Literal["queued", "running", "succeeded", "failed"]
PreviewRowError = Literal[
    "Each dataset row needs a nonempty messages list.",
    "Messages need a supported role and nonempty content.",
    "SFT requires a user prompt and a final assistant reply.",
    "DPO requires a final user prompt.",
    "DPO requires nonempty, distinct chosen and rejected answers.",
    "An SFT row has no trainable answer tokens after truncation.",
    "A DPO prompt fills the context before its answers.",
    "A DPO answer pair has no distinct targets after truncation.",
    "The selected tokenizer or chat template could not process this row.",
]


class PreviewDpoOptions(DpoOptions):
    """Legacy DPO options with the unified training sequence-length bound."""

    max_length: int = InputField(
        DEFAULT_PREVIEW_SEQUENCE_LENGTH, ge=64, le=MAX_PREVIEW_SEQUENCE_LENGTH
    )


class TokenizerPreviewCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    recipe: PreviewRecipe
    dataset_id: int = InputField(gt=0)
    cluster_id: int | None = InputField(default=None, gt=0)
    model_id: str | None = InputField(default=None, min_length=1, max_length=512)
    model_source: TrainingModelSource | None = None
    dpo_options: PreviewDpoOptions | None = None
    training_options: SftTrainingOptions | DpoTrainingOptions | None = None

    @field_validator("training_options", mode="before")
    @classmethod
    def recipe_training_options(cls, value, info):
        model = TRAINING_OPTIONS_MODELS.get(info.data.get("recipe"))
        if value is None or model is None or isinstance(value, BaseModel):
            return value
        return model.model_validate(value)

    @model_validator(mode="after")
    def validate_options(self):
        if self.model_source is not None:
            _validate_model_reference("model", self.model_id, self.model_source)
        if self.recipe != "dpo" and self.dpo_options is not None:
            raise ValueError("DPO options require the DPO recipe")
        return self

    def stored_options(self) -> dict | None:
        """Return the options the preview runner must apply.

        ``training_options.max_length`` wins over ``dpo_options.max_length``;
        without either, a DPO preview keeps the legacy defaults and an SFT
        preview stores nothing.
        """
        options = None
        if self.recipe == "dpo":
            options = (self.dpo_options or PreviewDpoOptions()).model_dump()
        if self.training_options is not None:
            options = (options or {}) | {"max_length": self.training_options.max_length}
        return options


class TokenizerPreviewSequence(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    input_tokens: int = InputField(ge=0)
    retained_tokens: int = InputField(ge=0)
    target_tokens: int = InputField(ge=0)

    @model_validator(mode="after")
    def validate_lengths(self):
        if not self.target_tokens <= self.retained_tokens <= self.input_tokens:
            raise ValueError("Inconsistent preview token counts")
        return self


class TokenizerPreviewRow(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    split: Literal["train", "validation"]
    row_number: int = InputField(ge=1, le=MAX_TOKENIZER_PREVIEW_ROWS)
    prompt_tokens: int | None = InputField(ge=0)
    sequences: dict[
        Literal["completion", "chosen", "rejected"], TokenizerPreviewSequence
    ]
    error: PreviewRowError | None


class TokenizerPreviewResult(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    recipe: PreviewRecipe
    model_revision: str | None = InputField(pattern=r"^[a-f0-9]{40}$")
    max_length: int = InputField(ge=64, le=MAX_PREVIEW_SEQUENCE_LENGTH)
    rows: list[TokenizerPreviewRow] = InputField(
        min_length=1, max_length=MAX_TOKENIZER_PREVIEW_ROWS
    )

    @model_validator(mode="after")
    def validate_preview_rows(self):
        expected = (
            {"completion"} if self.recipe == "sft-lora" else {"chosen", "rejected"}
        )
        for row in self.rows:
            if row.prompt_tokens is not None:
                if set(row.sequences) != expected:
                    raise ValueError("Preview sequences do not match the recipe")
            elif row.error is None or row.sequences:
                raise ValueError("A preview row needs consistent counts or a row error")
        return self


class TokenizerPreviewReport(PostTrainingClaimRequest):
    model_config = ConfigDict(extra="forbid")

    state: Literal["succeeded", "failed"]
    result: TokenizerPreviewResult | None = None
    error: str | None = InputField(default=None, max_length=500)

    @model_validator(mode="after")
    def validate_report(self):
        if (self.result is not None) != (self.state == "succeeded"):
            raise ValueError("A successful preview must include its token counts")
        return self


class TokenizerPreviewClaim(BaseModel):
    id: int
    recipe: PreviewRecipe
    model_id: str
    model_source: Literal["local_path"] = "local_path"
    dpo_options: PreviewDpoOptions | None
    max_length: int = DEFAULT_PREVIEW_SEQUENCE_LENGTH
    expires_at: datetime
    dataset: PostTrainingDatasetInput


class TokenizerPreviewPublic(BaseModel):
    id: int
    state: PreviewState
    result: TokenizerPreviewResult | None
    error: str | None


class PostTrainingTokenizerPreview(SQLModel, BaseModelMixin, table=True):
    __tablename__ = "post_training_tokenizer_previews"
    __table_args__ = (
        Index("ix_training_preview_queue", "cluster_id", "state", "expires_at"),
        Index("ix_training_preview_lease", "worker_id", "state", "expires_at"),
    )

    id: int | None = Field(default=None, primary_key=True)
    requested_by: int = Field(
        foreign_key="principals.id", ondelete="CASCADE", index=True
    )
    owner_principal_id: int = Field(foreign_key="principals.id", ondelete="CASCADE")
    cluster_id: int = Field(foreign_key="clusters.id", ondelete="CASCADE")
    dataset_id: int = Field(foreign_key="post_training_datasets.id", ondelete="CASCADE")
    worker_id: int | None = Field(
        default=None, foreign_key="workers.id", ondelete="SET NULL"
    )
    recipe: str = Field(max_length=16)
    model_id: str = Field(max_length=512)
    dpo_options: dict | None = Field(
        default=None, sa_column=Column(JSON(none_as_null=True))
    )
    state: str = Field(default="queued", max_length=16)
    expires_at: datetime = Field(sa_type=UTCDateTime)
    result: dict | None = Field(default=None, sa_column=Column(JSON(none_as_null=True)))
    error: str | None = Field(default=None, max_length=500)
