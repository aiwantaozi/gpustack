"""Immutable runtime evidence for a successful single-GPU training attempt."""

from typing import Annotated, Literal

from pydantic import BaseModel, Field

_Revision = Annotated[str, Field(pattern=r"^[0-9a-f]{40}$")]
_Signature = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]


class TrainingCalibrationRuntime(BaseModel):
    precision: Literal["bf16", "fp32"]
    signature: _Signature | None = None
    model_revision: _Revision | None = None
    teacher_model_revision: _Revision | None = None
