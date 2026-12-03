"""Bounded Safetensors checkpoint inventory for a training estimate."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class TrainingWeightMetadata(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")

    source: Literal[
        "local_safetensors", "huggingface_safetensors", "modelscope_safetensors"
    ]
    revision: str | None = Field(default=None, pattern=r"^[0-9a-f]{40}$")
    stored_elements: int = Field(gt=0, le=2**63 - 1)
    stored_bytes: int = Field(gt=0, le=2**63 - 1)
    dtype_elements: dict[str, int] = Field(min_length=1, max_length=64)
    tensor_count: int = Field(gt=0, le=65536)
    lora_elements_per_rank: int | None = Field(default=None, gt=0, le=2**63 - 1)
    embedding_elements: int | None = Field(default=None, ge=0, le=2**63 - 1)
    output_head_elements: int | None = Field(default=None, ge=0, le=2**63 - 1)

    @model_validator(mode="after")
    def validate_totals(self):
        counts = self.dtype_elements.values()
        if min(counts) < 0 or sum(counts) != self.stored_elements:
            raise ValueError("Invalid element counts")
        return self
