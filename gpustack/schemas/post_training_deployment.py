from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, field_validator

from gpustack.schemas.model_routes import validate_model_route_name
from gpustack.schemas.models import ModelCreate
from gpustack.schemas.post_training_candidates import CandidateComparisonPublic

# Key in ``Model.meta`` that records the training artifact a deployment serves.
ARTIFACT_META_KEY = "post_training_artifact"


def is_isolated_training_deployment(model) -> bool:
    """Whether a deployment serves a training artifact that never passed the
    release gate, and so must not be reachable through any model route."""
    artifact = (getattr(model, "meta", None) or {}).get(ARTIFACT_META_KEY)
    return isinstance(artifact, dict) and artifact.get("isolated") is True


class PostTrainingRouteGate(BaseModel):
    """Whether a deployment of the current artifact may serve a model route."""

    passed: bool
    reason: str | None = None
    candidate_id: int | None = None
    candidate_version: int | None = None
    comparison: CandidateComparisonPublic | None = None


class PostTrainingDeploymentReadiness(BaseModel):
    deployable: bool
    reason: str | None
    default_name: str
    cluster_id: int | None
    cluster_name: str | None
    base_model: str
    backend: Literal["vLLM"] = "vLLM"
    attempt: int
    worker_selector: dict[str, str]
    route_gate: PostTrainingRouteGate


class PostTrainingDeploymentCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    backend_version: str | None = Field(default=None, min_length=1)
    gpu_memory_utilization: FiniteFloat | None = Field(default=None, ge=0.05, le=0.95)
    # Routing traffic to the artifact requires a passed release gate.
    enable_model_route: bool = False

    @field_validator("name")
    @classmethod
    def validate_name(cls, name: str) -> str:
        return validate_model_route_name(name)


class PostTrainingDeploymentFormCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    attempt: int = Field(gt=0)
    deployment: ModelCreate

    @field_validator("deployment", mode="before")
    @classmethod
    def default_single_worker(cls, spec):
        if (
            isinstance(spec, dict)
            and spec.get("distributed_inference_across_workers") is None
        ):
            return {**spec, "distributed_inference_across_workers": False}
        return spec


class PostTrainingDeploymentPublic(BaseModel):
    model_id: int
    model_name: str
    route_name: str | None
