"""Internal, bounded input for CPU measurement in the training image."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from gpustack.schemas.post_training import TrainingMessage, _validate_model_reference

MAX_PROMPT_ROWS = 32
MAX_PROMPT_BYTES = 512 * 1024
_MAX_TOKENS = 1 << 20


class PromptMeasurementRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    recipe: Literal["grpo", "agentic-grpo", "opd"]
    model_id: str = Field(max_length=512)
    model_source: Literal["local_path", "huggingface"]
    model_revision: str | None = Field(None, pattern=r"^[0-9a-f]{40}$")
    prompts: list[
        Annotated[list[TrainingMessage], Field(min_length=1, max_length=64)]
    ] = Field(min_length=1, max_length=MAX_PROMPT_ROWS)

    @model_validator(mode="after")
    def validate_source_and_size(self):
        _validate_model_reference("model", self.model_id, self.model_source)
        if (self.model_source == "huggingface") != bool(self.model_revision):
            raise ValueError("A Hub tokenizer requires a pinned revision")
        if any(messages[-1].role != "user" for messages in self.prompts):
            raise ValueError("Online prompts must end with a user turn")
        if len(self.model_dump_json().encode()) > MAX_PROMPT_BYTES:
            raise ValueError("Prompt measurement input exceeds the byte limit")
        return self


class PromptTokenCounts(BaseModel):
    counts: list[Annotated[int, Field(strict=True, ge=1, le=_MAX_TOKENS)]] = Field(
        min_length=1, max_length=MAX_PROMPT_ROWS
    )
