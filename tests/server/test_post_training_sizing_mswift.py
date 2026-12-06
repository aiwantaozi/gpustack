"""Server sizing against estimator protocol 2 (the ms-swift executor profile)."""

import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from gpustack.schemas.post_training import (
    PostTrainingJobCreate,
    TrainingResourceEstimate,
)
from gpustack.server import post_training_sizing

_COMMON = {
    "learning_rate",
    "per_device_train_batch_size",
    "gradient_accumulation_steps",
    "max_length",
    "lora_rank",
    "lora_alpha",
    "lora_dropout",
    "target_modules",
    "gradient_checkpointing",
    "distributed",
    "save_steps",
    "eval_steps",
    "seed",
    "warmup_ratio",
    "lr_scheduler_type",
    "num_train_epochs",
}
_GRPO = _COMMON | {
    "num_generations",
    "max_completion_length",
    "temperature",
    "top_p",
    "beta",
    "use_vllm",
    "vllm_gpu_memory_utilization",
}


def _install_estimator(monkeypatch, versions=(1, 2), names=True):
    """Register a stand-in estimator package exposing the protocol-2 API."""
    package = ModuleType("gpustack_training_estimator")
    api = ModuleType("gpustack_training_estimator.api")
    api.SCHEMA_VERSION = max(versions)
    api.SUPPORTED_SCHEMA_VERSIONS = tuple(versions)
    api.estimate = Mock(name="estimate")
    if names:
        api.training_option_names = lambda recipe: frozenset(
            {"sft-lora": _COMMON, "grpo": _GRPO}[recipe]
        )
    package.api = api
    monkeypatch.setitem(sys.modules, "gpustack_training_estimator", package)
    monkeypatch.setitem(sys.modules, "gpustack_training_estimator.api", api)
    return api


def test_estimator_api_requires_protocol_two(monkeypatch):
    api = _install_estimator(monkeypatch)
    assert post_training_sizing.estimator_api() is api.estimate
    _install_estimator(monkeypatch, versions=(1,))
    with pytest.raises(post_training_sizing.EstimatorUnavailable) as error:
        post_training_sizing.estimator_api()
    assert error.value.reason == "estimator_protocol_mismatch"


def test_resolved_options_pass_through_without_fixed_profiles(monkeypatch):
    _install_estimator(monkeypatch)
    options = {
        "max_length": 8192,
        "per_device_train_batch_size": 4,
        "gradient_accumulation_steps": 8,
        "gradient_checkpointing": False,
        "target_modules": "all-linear",
        "distributed": "zero3",
        "lora_rank": 64,
        "num_generations": 8,
        "max_completion_length": 2048,
        "use_vllm": False,
        "max_turns": 4,
        "future_option": 1,
    }
    sized, assumptions = post_training_sizing.estimator_options("grpo", options, 4)
    # Every resolved option the estimator understands reaches it unchanged.
    assert sized == {key: options[key] for key in options if key in _GRPO}
    assert assumptions == ["per_gpu_floor", "zero3_gpu_count_4"]


def test_vllm_rollout_stays_unavailable(monkeypatch):
    _install_estimator(monkeypatch)
    sized, assumptions = post_training_sizing.estimator_options(
        "grpo", {"use_vllm": True}, 1
    )
    assert sized is None and assumptions == ["unsupported_use_vllm"]


def _payload(**fields):
    return PostTrainingJobCreate.model_validate(
        {"name": "Job", "dataset_id": 3, "recipe": "sft-lora", "gpu_count": 2} | fields
    )


async def _estimate(monkeypatch, response, options, **fields):
    api = _install_estimator(monkeypatch)
    api.estimate.side_effect = response if isinstance(response, Exception) else None
    api.estimate.return_value = response
    monkeypatch.setattr(
        post_training_sizing,
        "_model_inputs",
        AsyncMock(return_value=({"model_type": "qwen2"}, None, None)),
    )
    monkeypatch.setattr(
        post_training_sizing, "measure_training_prompts", AsyncMock(return_value=None)
    )
    monkeypatch.setattr(
        post_training_sizing,
        "collect_training_observations",
        AsyncMock(return_value=[]),
    )
    result = await post_training_sizing.compute_job_estimate(
        None,
        payload=_payload(**fields),
        model="owner/model",
        teacher=None,
        options=options,
        workers=[],
        rows=[],
        validation_rows=[],
        owner_id=1,
        cluster_id=2,
    )
    return api, result


@pytest.mark.asyncio
async def test_protocol_two_request_carries_gpu_count_and_options(monkeypatch):
    estimate = {
        "method": "static_v1",
        "profile": "ms-swift-4.6.1",
        "bf16_gib": 9,
        "fp32_gib": 13,
        "schema_version": 2,
        "estimator_version": "0.3.0",
        "assumptions": [
            "per_gpu_floor",
            "all_linear_lora",
            "gradient_checkpointing_layer_recompute",
        ],
        "breakdown": {
            "bf16": {
                "per_gpu": True,
                "gpu_count": 2,
                "lora_target_modules": "all-linear",
                "gradient_checkpointing": True,
            }
        },
    }
    options = {"max_length": 4096, "distributed": "ddp", "gradient_checkpointing": True}
    api, result = await _estimate(monkeypatch, estimate, options)
    sent = api.estimate.call_args.args[0]
    assert sent["schema_version"] == 2 and sent["gpu_count"] == 2
    assert sent["options"] == options
    assert result["assumptions"] == [
        "per_gpu_floor",
        "all_linear_lora",
        "gradient_checkpointing_layer_recompute",
        "ddp_gpu_count_2",
    ]
    public = TrainingResourceEstimate.model_validate(result)
    assert public.bf16_gib == 9 and public.breakdown["bf16"]["per_gpu"]


@pytest.mark.asyncio
async def test_estimator_issues_become_unavailable_assumptions(monkeypatch):
    unavailable = {
        "method": "unavailable",
        "issues": [
            {"code": "unsupported_zero3_online_recipe", "role": "job"},
            {"code": "unsupported_architecture", "role": "model"},
        ],
        "schema_version": 2,
    }
    _, result = await _estimate(
        monkeypatch, unavailable, {"distributed": "zero3"}, recipe="grpo"
    )
    assert result["method"] == "unavailable"
    assert result["assumptions"] == [
        "unsupported_zero3_online_recipe",
        "model_unsupported_architecture",
        "per_gpu_floor",
        "zero3_gpu_count_2",
    ]
    TrainingResourceEstimate.model_validate(result)


@pytest.mark.asyncio
async def test_rejected_options_do_not_block_job_creation(monkeypatch):
    _, result = await _estimate(
        monkeypatch, ValueError("invalid max_length"), {"max_length": 10**6}
    )
    assert result == {
        "method": "unavailable",
        "assumptions": [
            "estimator_rejected_options",
            "per_gpu_floor",
            "ddp_gpu_count_2",
        ],
    }


def _real_estimator():
    try:
        from gpustack_training_estimator import api
    except ImportError:
        return None
    return api if 2 in getattr(api, "SUPPORTED_SCHEMA_VERSIONS", ()) else None


@pytest.mark.skipif(
    _real_estimator() is None, reason="gpustack-training-estimator>=0.3 not installed"
)
@pytest.mark.asyncio
async def test_installed_estimator_sizes_default_ms_swift_options(monkeypatch):
    monkeypatch.setattr(
        post_training_sizing,
        "_model_inputs",
        AsyncMock(
            return_value=(
                {
                    "architectures": ["Qwen2ForCausalLM"],
                    "model_type": "qwen2",
                    "hidden_size": 896,
                    "intermediate_size": 4864,
                    "num_hidden_layers": 24,
                    "num_attention_heads": 14,
                    "num_key_value_heads": 2,
                    "vocab_size": 151936,
                    "tie_word_embeddings": True,
                },
                None,
                None,
            )
        ),
    )
    monkeypatch.setattr(
        post_training_sizing, "measure_training_prompts", AsyncMock(return_value=None)
    )
    monkeypatch.setattr(
        post_training_sizing,
        "collect_training_observations",
        AsyncMock(return_value=[]),
    )
    from gpustack.schemas.post_training import resolve_training_options

    options = resolve_training_options("sft-lora", None, None, 2).model_dump(
        mode="json"
    )
    result = await post_training_sizing.compute_job_estimate(
        SimpleNamespace(),
        payload=_payload(),
        model="owner/model",
        teacher=None,
        options=options,
        workers=[],
        rows=[],
        validation_rows=[],
        owner_id=1,
        cluster_id=2,
    )
    assert result["method"] == "static_v1" and result["profile"] == "ms-swift-4.6.1"
    assert {"per_gpu_floor", "all_linear_lora"} <= set(result["assumptions"])
    TrainingResourceEstimate.model_validate(result)
