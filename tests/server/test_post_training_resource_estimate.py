import json
from pathlib import Path

import pytest

from gpustack.server.post_training_resource_estimate import (
    _decoder,
    estimate_training_gpu_memory,
)

_FIXTURES = Path(__file__).resolve().parents[1] / "fixtures/model_configs"
_QWEN = json.loads((_FIXTURES / "qwen2.json").read_text())


def test_qwen_geometry_matches_weight_header_and_q_v_adapter_counts():
    decoder = _decoder(_QWEN)
    assert decoder.parameters == 494_032_768
    assert decoder.lora_parameters(8) == 540_672
    untied = _decoder({**_QWEN, "tie_word_embeddings": False})
    assert untied.parameters - decoder.parameters == 896 * 151_936


def test_qwen3_includes_attention_norms_and_respects_decoupled_head_size():
    # Qwen/Qwen3-0.6B@c1899de2 stores 751,632,384 tensor elements in
    # safetensors, including separate [151936,1024] input and output tensors.
    # The runtime geometry uses the tying declared in config.json.
    config = {
        "model_type": "qwen3",
        "architectures": ["Qwen3ForCausalLM"],
        "num_hidden_layers": 28,
        "num_attention_heads": 16,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "hidden_size": 1024,
        "intermediate_size": 3072,
        "vocab_size": 151936,
        "attention_bias": False,
        "tie_word_embeddings": True,
    }
    decoder = _decoder(config)
    assert decoder.queries == 2048 and decoder.kv == 1024
    assert decoder.parameters == 751_632_384 - 151_936 * 1024
    biased = _decoder({**config, "attention_bias": True})
    assert biased.parameters - decoder.parameters == 28 * (2048 + 2 * 1024 + 1024)


@pytest.mark.parametrize("family", ["llama", "mistral", "qwen2", "qwen3"])
def test_reports_distinct_precision_scenarios_for_supported_configs(family):
    config = json.loads((_FIXTURES / f"{family}.json").read_text())
    result = estimate_training_gpu_memory("sft-lora", config)
    assert result["method"] == "static_v1"
    assert result["fp32_gib"] > result["bf16_gib"] > 0
    assert result["bf16_peak_phase"] == "training_update"
    assert result["prompt_tokens"] is None
    assert not result["prompt_tokens_assumed"]


@pytest.mark.parametrize(
    "overrides",
    [
        {"num_key_value_heads": 3},
        {"quantization_config": {}},
        {"num_experts": 8},
        {"hidden_size": False},
        {"num_hidden_layers": -7},
        {"hidden_size": 10**100},
        {"model_type": "bert"},
        {"model_type": "qwen3_next"},
        {"model_type": "qwen3_moe"},
        {"architectures": ["MistralForCausalLM"]},
        {"vision_config": {}},
        {"_attn_implementation": "eager"},
        {"auto_map": {"AutoModel": "custom.Model"}},
    ],
)
def test_incomplete_or_unsupported_geometry_has_no_static_estimate(overrides):
    assert estimate_training_gpu_memory("sft-lora", {**_QWEN, **overrides}) is None


def test_dpo_sizes_pairs_at_the_update_microbatch():
    def estimate(**options):
        return estimate_training_gpu_memory("dpo", _QWEN, options=options)

    dpo = estimate()
    assert dpo["bf16_gib"] > estimate_training_gpu_memory("sft-lora", _QWEN)["bf16_gib"]
    assert dpo["bf16_peak_phase"] == "reference_scoring"
    assert estimate(gradient_accumulation_steps=32) == dpo
    assert estimate(max_length=2048)["bf16_gib"] > dpo["bf16_gib"]
    assert estimate(per_device_train_batch_size=2)["bf16_gib"] > dpo["bf16_gib"]


def test_online_tasks_expose_prompt_length_and_tool_assumptions():
    grpo = estimate_training_gpu_memory("grpo", _QWEN)
    agentic = estimate_training_gpu_memory("agentic-grpo", _QWEN)
    longer = estimate_training_gpu_memory("grpo", _QWEN, prompt_tokens=1600)
    assert grpo["prompt_tokens"] == 1024 and grpo["prompt_tokens_assumed"]
    assert "assumed_prompt_length" in grpo["assumptions"]
    assert "tool_context_growth" in agentic["assumptions"]
    assert agentic["bf16_gib"] > grpo["bf16_gib"]
    assert longer["prompt_tokens"] == 1600 and not longer["prompt_tokens_assumed"]
    assert longer["bf16_gib"] > grpo["bf16_gib"]


def test_opd_shares_gpu_with_teacher_and_generates_accumulated_batch():
    assert estimate_training_gpu_memory("opd", _QWEN) is None
    assert estimate_training_gpu_memory("opd", _QWEN, teacher_config={}) is None
    base = estimate_training_gpu_memory("opd", _QWEN, teacher_config=_QWEN)
    large_teacher = estimate_training_gpu_memory(
        "opd", _QWEN, teacher_config={**_QWEN, "intermediate_size": 32_768}
    )
    accumulated = estimate_training_gpu_memory(
        "opd", _QWEN, teacher_config=_QWEN, options={"gradient_accumulation_steps": 32}
    )
    assert large_teacher["bf16_peak_phase"] == "teacher_scoring"
    assert large_teacher["bf16_gib"] > base["bf16_gib"]
    assert accumulated["bf16_peak_phase"] == "rollout"
    assert accumulated["bf16_gib"] > base["bf16_gib"]
