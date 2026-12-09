"""Gather authorized training inputs and call the independently released estimator."""

import asyncio
import logging
from typing import Optional

from gpustack import envs
from gpustack.schemas.post_training import TRAINING_EXECUTOR_NAME
from gpustack.server.post_training_calibration import collect_training_observations
from gpustack.server.post_training_model_metadata import load_training_model_config
from gpustack.server.post_training_prompt_measure import measure_training_prompts
from gpustack.server.post_training_weight_metadata import load_training_weight_metadata

logger = logging.getLogger(__name__)

# Estimator protocol 2 sizes one rank of the ms-swift executor (all-linear LoRA,
# gradient checkpointing, DDP/ZeRO per-GPU floors). Protocol 1 described the
# retired single-GPU TRL runner and is no longer used.
ESTIMATOR_PROTOCOL = 2


class EstimatorUnavailable(Exception):
    """The estimator cannot plan this job; ``reason`` is a stable assumption key."""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


def unavailable_estimate(*reasons: str) -> dict:
    """Return an ``unavailable`` estimate that records why sizing was skipped.

    Args:
        reasons: Stable assumption keys explaining the outcome.

    Returns:
        A ``TrainingResourceEstimate``-shaped dict.
    """
    return {"method": "unavailable", "assumptions": list(reasons)}


def estimator_api():
    """Return the estimator's ``estimate`` callable for protocol 2.

    Raises:
        EstimatorUnavailable: The package is missing, or predates the ms-swift
            executor profile (protocol 1 only).
    """
    try:
        from gpustack_training_estimator import api
    except ImportError as error:
        raise EstimatorUnavailable("estimator_not_installed") from error
    supported = getattr(api, "SUPPORTED_SCHEMA_VERSIONS", (api.SCHEMA_VERSION,))
    if ESTIMATOR_PROTOCOL not in supported:
        raise EstimatorUnavailable("estimator_protocol_mismatch")
    return api.estimate


def _estimator_option_names(recipe: str) -> Optional[frozenset]:
    try:
        from gpustack_training_estimator.api import training_option_names
    except ImportError:
        return None
    try:
        return training_option_names(recipe)
    except KeyError:
        return None


def estimator_options(
    recipe: str, options: dict, gpu_count: int = 1
) -> tuple[Optional[dict], list[str]]:
    """Select the resolved training options the estimator sizes per GPU.

    The estimator models every rank of the ms-swift executor: DDP and ZeRO-2
    keep a full model replica per GPU, ZeRO-3 shards weights across
    ``gpu_count`` GPUs. vLLM rollout reserves GPU memory outside PyTorch,
    which no estimate covers, so those jobs need a manual per-GPU floor.

    Args:
        recipe: The job recipe.
        options: Resolved ``training_options``.
        gpu_count: Whole GPUs requested by the job.

    Returns:
        ``(estimator options, assumptions)``; options are ``None`` when the job
        is outside what the estimator can size and the assumptions name why.
    """
    if options.get("use_vllm"):
        return None, ["unsupported_use_vllm"]
    accepted = _estimator_option_names(recipe)
    sized = {
        key: value
        for key, value in options.items()
        if accepted is None or key in accepted
    }
    assumptions = ["per_gpu_floor"]
    if gpu_count > 1:
        assumptions.append(f"{options.get('distributed', 'ddp')}_gpu_count_{gpu_count}")
    return sized, assumptions


def _issue_assumptions(result: dict) -> list[str]:
    """Stable assumption keys for an ``unavailable`` estimator response."""
    keys = []
    for issue in result.get("issues") or []:
        if isinstance(issue, dict) and isinstance(issue.get("code"), str):
            role = issue.get("role")
            keys.append(
                issue["code"] if role in (None, "job") else f"{role}_{issue['code']}"
            )
    return keys or ["estimator_unavailable"]


async def _model_inputs(model_id, source, workers):
    if source == "local_path" or (source is None and model_id.startswith("/")):
        config, weights = await asyncio.gather(
            load_training_model_config(model_id, source, workers),
            load_training_weight_metadata(model_id, source, workers),
        )
        return config, weights.model_dump(exclude_none=True) if weights else None, None
    try:
        from gpustack_training_estimator.hub import inspect_hub_model
    except ImportError as error:
        raise EstimatorUnavailable("estimator_hub_not_installed") from error
    config, weights = await inspect_hub_model(model_id, source or "huggingface")
    revision = (
        (weights or {}).get("revision") if source in (None, "huggingface") else None
    )
    return config, weights, revision


async def compute_job_estimate(
    session,
    *,
    payload,
    model,
    teacher,
    options,
    workers,
    rows,
    validation_rows,
    owner_id,
    cluster_id,
    total_rows=None,
):
    """Estimate the per-GPU memory floor of a job, or explain why it cannot.

    A missing or incompatible estimator, or options outside its profile,
    produce an ``unavailable`` estimate instead of blocking job creation.
    ``rows`` and ``validation_rows`` may be a sample of a larger dataset whose
    size is ``total_rows``.
    """
    try:
        calculate = estimator_api()
    except EstimatorUnavailable as error:
        logger.info("Automatic training sizing is unavailable: %s", error.reason)
        return unavailable_estimate(error.reason)
    sized_options, assumptions = estimator_options(
        payload.recipe, options or {}, payload.gpu_count
    )
    if sized_options is None:
        return unavailable_estimate(*assumptions)
    inputs = [_model_inputs(model, payload.model_source, workers)]
    if teacher:
        inputs.append(_model_inputs(teacher, payload.teacher_model_source, workers))
    try:
        base, *others = await asyncio.gather(*inputs)
    except EstimatorUnavailable as error:
        return unavailable_estimate(error.reason)
    teacher_config, teacher_weights, teacher_revision = (
        others[0] if others else (None, None, None)
    )
    config, weights, revision = base
    sample = await measure_training_prompts(
        payload.recipe,
        model,
        payload.model_source,
        rows,
        validation_rows,
        workers,
        model_revision=revision,
        total_rows=total_rows,
    )
    observations = await collect_training_observations(
        session,
        owner_id=owner_id,
        cluster_id=cluster_id,
        dataset_id=payload.dataset_id,
        recipe=payload.recipe,
        model_id=model,
        model_source=payload.model_source,
        teacher_model_id=teacher,
        teacher_model_source=payload.teacher_model_source,
        options=options,
        max_steps=payload.max_steps,
        model_revision=revision,
        teacher_model_revision=teacher_revision,
        gpu_count=payload.gpu_count,
        executor={
            "name": TRAINING_EXECUTOR_NAME,
            "version": envs.POST_TRAINING_EXECUTOR_VERSION,
        },
    )
    try:
        result = calculate(
            {
                "schema_version": ESTIMATOR_PROTOCOL,
                "recipe": payload.recipe,
                "gpu_count": payload.gpu_count,
                "model_config": config,
                "teacher_config": teacher_config,
                "model_weights": weights,
                "teacher_weights": teacher_weights,
                "options": sized_options,
                "prompt_measurement": sample,
                "observations": observations,
            }
        )
    except ValueError as error:
        logger.info("Automatic training sizing rejected the job: %s", error)
        return unavailable_estimate("estimator_rejected_options", *assumptions)
    if result.get("method") == "unavailable":
        result["assumptions"] = list(
            dict.fromkeys([*_issue_assumptions(result), *assumptions])
        )
    else:
        result["assumptions"] = list(
            dict.fromkeys([*result.get("assumptions", []), *assumptions])
        )
    return result
