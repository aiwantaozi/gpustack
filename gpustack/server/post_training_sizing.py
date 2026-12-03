"""Gather authorized training inputs and call the independently released estimator."""

import asyncio

from gpustack.api.exceptions import ServiceUnavailableException
from gpustack.server.post_training_calibration import collect_training_observations
from gpustack.server.post_training_model_metadata import load_training_model_config
from gpustack.server.post_training_prompt_measure import measure_training_prompts
from gpustack.server.post_training_weight_metadata import load_training_weight_metadata


def estimator_api():
    try:
        from gpustack_training_estimator.api import SCHEMA_VERSION, estimate
    except ImportError as error:
        raise ServiceUnavailableException(
            message="Automatic training sizing requires gpustack-training-estimator "
            "with protocol 1 installed on the server."
        ) from error
    if SCHEMA_VERSION != 1:
        raise ServiceUnavailableException(
            message="Incompatible training estimator protocol; expected 1."
        )
    return estimate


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
        raise ServiceUnavailableException(
            message="Install gpustack-training-estimator with the hub extra for public model sizing."
        ) from error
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
):
    calculate = estimator_api()
    inputs = [_model_inputs(model, payload.model_source, workers)]
    if teacher:
        inputs.append(_model_inputs(teacher, payload.teacher_model_source, workers))
    base, *others = await asyncio.gather(*inputs)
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
    )
    return calculate(
        {
            "schema_version": 1,
            "recipe": payload.recipe,
            "model_config": config,
            "teacher_config": teacher_config,
            "model_weights": weights,
            "teacher_weights": teacher_weights,
            "options": options,
            "prompt_measurement": sample,
            "observations": observations,
        }
    )
