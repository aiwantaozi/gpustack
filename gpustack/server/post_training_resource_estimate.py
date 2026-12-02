"""Static single-GPU planning estimates for the bundled LoRA training image.

Geometry determines the parameter and KV counts. Activation, fused vocabulary
loss workspace and allocator overhead are heuristics for dense decoder models
with memory-efficient attention. The result is a planning estimate, not an OOM
bound. Revisit the phase lifetimes when changing the pinned TRL runner.
"""

from dataclasses import dataclass
from typing import TypedDict

_GIB = 1024**3
_FAMILIES = {
    "qwen2": "Qwen2ForCausalLM",
    "qwen3": "Qwen3ForCausalLM",
    "mistral": "MistralForCausalLM",
    "llama": "LlamaForCausalLM",
}
_ONLINE = {"grpo", "agentic-grpo", "opd"}


class TrainingMemoryEstimate(TypedDict):
    method: str
    bf16_gib: int
    fp32_gib: int
    bf16_peak_phase: str
    fp32_peak_phase: str
    prompt_tokens: int | None
    prompt_tokens_assumed: bool
    assumptions: list[str]


def _integer(value: object, maximum: int) -> int:
    if type(value) is not int or not 1 <= value <= maximum:
        raise ValueError("Unsupported integer dimension")
    return value


def _flag(config: dict, key: str, default: bool) -> bool:
    value = config.get(key, default)
    if type(value) is not bool:
        raise ValueError("Unsupported model flag")
    return value


@dataclass(frozen=True)
class _Decoder:
    layers: int
    hidden: int
    intermediate: int
    queries: int
    kv: int
    vocab: int
    parameters: int

    def lora_parameters(self, rank: int) -> int:
        # Each q_proj/v_proj adapter has an input-by-rank and rank-by-output matrix.
        return self.layers * rank * (2 * self.hidden + self.queries + self.kv)

    def layer_elements(self, tokens: int) -> int:
        # Residual and norm buffers, Q/K/V, SwiGLU gate/up/product.
        return tokens * (
            6 * self.hidden + 2 * self.queries + 2 * self.kv + 3 * self.intermediate
        )

    def forward_workspace(self, tokens: int, width: int) -> int:
        # Allow a tile of FP32 vocabulary scores for the pinned TRL fused head.
        head = min(tokens, 256) * self.vocab * 4
        return self.layer_elements(tokens) * width + head


def _supported_config(config: dict) -> bool:
    if not isinstance(config, dict) or not isinstance(config.get("model_type"), str):
        return False
    architecture = _FAMILIES.get(config["model_type"])
    if not architecture or config.get("architectures", [architecture]) != [
        architecture
    ]:
        return False
    unsupported = (
        "quantization_config",
        "compression_config",
        "vision_config",
        "text_config",
        "num_local_experts",
        "num_experts",
    )
    return (
        config.get("hidden_act", "silu") in ("silu", "swish")
        and config.get("_attn_implementation") in (None, "sdpa", "flash_attention_2")
        and not config.get("auto_map")
        and not any(config.get(key) is not None for key in unsupported)
    )


def _decoder(config: dict) -> _Decoder:
    if not _supported_config(config):
        raise ValueError("Unsupported model family or configuration")
    hidden = _integer(config.get("hidden_size"), 1 << 16)
    heads = _integer(config.get("num_attention_heads"), 1024)
    kv_heads = _integer(
        config.get(
            "num_key_value_heads", heads if config["model_type"] == "llama" else None
        ),
        heads,
    )
    if heads % kv_heads or ("head_dim" not in config and hidden % heads):
        raise ValueError("Invalid attention geometry")
    default_head_dim = 128 if config["model_type"] == "qwen3" else hidden // heads
    head_dim = _integer(config.get("head_dim", default_head_dim), 1024)
    queries, kv = heads * head_dim, kv_heads * head_dim
    layers = _integer(config.get("num_hidden_layers"), 1024)
    intermediate = _integer(config.get("intermediate_size"), 1 << 20)
    vocab = _integer(config.get("vocab_size"), 1 << 20)
    # q, k, v, o weights plus three SwiGLU matrices and two layer norms.
    block = 2 * hidden * (queries + kv) + 3 * hidden * intermediate + 2 * hidden
    if config["model_type"] == "qwen2":
        block += queries + 2 * kv
    elif _flag(config, "attention_bias", False):
        block += queries + 2 * kv + hidden
    if config["model_type"] == "qwen3":
        block += 2 * head_dim  # Per-head Q/K RMSNorm weights shared across heads.
    if _flag(config, "mlp_bias", False):
        block += 2 * intermediate + hidden
    embeddings = (
        hidden * vocab * (1 if _flag(config, "tie_word_embeddings", False) else 2)
    )
    return _Decoder(
        layers,
        hidden,
        intermediate,
        queries,
        kv,
        vocab,
        layers * block + embeddings + hidden,
    )


@dataclass(frozen=True)
class _Workload:
    recipe: str
    rank: int
    batch: int
    rollout_batch: int
    length: int
    prompt: int | None


def _workload(recipe: str, options: dict, prompt_tokens: int | None) -> _Workload:
    if recipe not in ("dpo", "opd"):
        options = {}
    batch = _integer(
        options.get(
            "per_device_train_batch_size",
            4 if recipe in ("grpo", "agentic-grpo") else 1,
        ),
        4,
    )
    rank = _integer(options.get("lora_rank", 8), 64)
    if recipe not in _ONLINE:
        length = _integer(options.get("max_length", 1024), 4096)
        return _Workload(
            recipe, rank, batch * (2 if recipe == "dpo" else 1), 0, length, None
        )
    prompt = 1024 if prompt_tokens is None else _integer(prompt_tokens, 1 << 20)
    completion = _integer(
        options.get("max_completion_length", 512 if recipe == "agentic-grpo" else 96),
        512,
    )
    # Agentic samples may insert tool output across turns. Allow an extra
    # completion-length of context as a disclosed planning assumption.
    length = prompt + completion * (2 if recipe == "agentic-grpo" else 1)
    # In OPD the student generates the accumulated batch before splitting it
    # into optimizer microbatches. GRPO's batch of four already includes repeats.
    rollout_batch = batch * _integer(options.get("gradient_accumulation_steps", 1), 32)
    return _Workload(recipe, rank, batch, rollout_batch, length, prompt)


def _peak(
    width: int, student: _Decoder, teacher: _Decoder | None, job: _Workload
) -> tuple[str, int]:
    resident = width * (student.parameters + (teacher.parameters if teacher else 0))
    # FP32 adapter weights, gradients and two Adam moments on one GPU.
    resident += 16 * student.lora_parameters(job.rank)
    tokens = job.batch * job.length
    saved = student.layers * student.layer_elements(tokens) * width
    student_workspace = student.forward_workspace(tokens, width)
    phases = {}
    if job.recipe == "dpo":
        # Combined policy/reference training phase. TRL runs the reference
        # forward on the same base while the paired policy graph is still live.
        phases["reference_scoring"] = saved + student_workspace + 4 * tokens
    else:
        phases["training_update"] = saved + student_workspace
    if teacher:
        phases["teacher_scoring"] = saved + teacher.forward_workspace(tokens, width)
    if job.rollout_batch:
        decode_tokens = job.rollout_batch * job.length
        kv_cache = 2 * student.layers * student.kv * decode_tokens * width
        phases["rollout"] = kv_cache + student.forward_workspace(decode_tokens, width)
    phase = max(phases, key=phases.get)
    # A fixed GiB of CUDA/runtime workspace plus 15% for allocator headroom.
    numerator = (resident + phases[phase] + _GIB) * 115
    return phase, (numerator + 100 * _GIB - 1) // (100 * _GIB)


def estimate_training_gpu_memory(
    recipe: str,
    model_config: dict,
    *,
    teacher_config: dict | None = None,
    options: dict | None = None,
    prompt_tokens: int | None = None,
) -> TrainingMemoryEstimate | None:
    """Estimate two precision scenarios from config JSON without loading weights.

    For online recipes, prompt_tokens is the caller's longest rendered prompt
    length including chat templating. Omit it to use the stated assumption.
    """
    if recipe not in ("sft-lora", "dpo", "grpo", "agentic-grpo", "opd"):
        return None
    if options is not None and not isinstance(options, dict):
        return None
    try:
        student = _decoder(model_config)
        teacher = _decoder(teacher_config) if recipe == "opd" else None
        job = _workload(recipe, options or {}, prompt_tokens)
    except ValueError:
        return None
    bf16_phase, bf16_gib = _peak(2, student, teacher, job)
    fp32_phase, fp32_gib = _peak(4, student, teacher, job)
    assumed_prompt = job.prompt is not None and prompt_tokens is None
    assumptions = [
        "single_gpu_lora",
        "no_gradient_checkpointing",
        "heuristic_workspace",
    ]
    if assumed_prompt:
        assumptions.append("assumed_prompt_length")
    if recipe == "agentic-grpo":
        assumptions.append("tool_context_growth")
    return {
        "method": "static_v1",
        "bf16_gib": bf16_gib,
        "fp32_gib": fp32_gib,
        "bf16_peak_phase": bf16_phase,
        "fp32_peak_phase": fp32_phase,
        "prompt_tokens": job.prompt,
        "prompt_tokens_assumed": assumed_prompt,
        "assumptions": assumptions,
    }
