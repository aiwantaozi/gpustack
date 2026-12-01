from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, field_validator

from gpustack.schemas.model_routes import validate_model_route_name


class PostTrainingDeploymentReadiness(BaseModel):
    deployable: bool
    reason: str | None
    default_name: str
    cluster_id: int | None
    cluster_name: str | None
    base_model: str
    backend: Literal["vLLM"] = "vLLM"


class PostTrainingDeploymentCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    backend_version: str | None = Field(default=None, min_length=1)
    gpu_memory_utilization: FiniteFloat | None = Field(default=None, ge=0.05, le=0.95)

    @field_validator("name")
    @classmethod
    def validate_name(cls, name: str) -> str:
        return validate_model_route_name(name)


class PostTrainingDeploymentPublic(BaseModel):
    model_id: int
    model_name: str
    route_name: str | None
