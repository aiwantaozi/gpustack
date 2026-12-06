"""Render the ms-swift 4.6.1 command line for a validated job.

Every flag below is a field of ms-swift's argument dataclasses at tag v4.6.1
(``swift/arguments/sft_args.py``, ``swift/arguments/rlhf_args.py``,
``swift/rlhf_trainers/args_mixin.py``, ``swift/trainers/arguments.py`` and the
Hugging Face ``TrainingArguments`` they extend). ms-swift parses them with
``HfArgumentParser``, which rejects unknown flags, so a typo fails fast.

The command is ``python -m swift.cli.main sft|rlhf ...``, the module behind the
``swift`` console script. With ``NPROC_PER_NODE`` set it starts
``python -m torch.distributed.run --nproc_per_node N`` itself
(https://github.com/modelscope/ms-swift/blob/v4.6.1/swift/cli/main.py#L30-L102).
"""

import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

from runner_plugin import (
    CALLBACK_NAME,
    EXACT_REWARD_NAME,
    GROUNDED_REWARD_NAME,
    SCHEDULER_NAME,
)
from training_job import job_gpu_count, training_length

SWIFT_VERSION = "4.6.1"
SAVE_TOTAL_LIMIT = 2
DDP_TIMEOUT_SECONDS = 3600
PLUGIN = Path(__file__).with_name("swift_plugin.py")
# GPUStack's "constant" keeps the requested warmup, which Hugging Face's
# plain "constant" schedule would ignore.
LR_SCHEDULERS = {
    "cosine": "cosine",
    "linear": "linear",
    "constant": "constant_with_warmup",
}


@dataclass
class LaunchPaths:
    output: Path
    train_dataset: Path
    validation_dataset: Optional[Path]
    model: Path
    teacher_model: Optional[Path] = None
    resume: Optional[Path] = None


def _flag(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def _pairs(values: Dict[str, Any]) -> List[str]:
    args = []
    for key, value in values.items():
        if value is None:
            continue
        args.append(f"--{key}")
        if isinstance(value, list):
            args.extend(_flag(item) for item in value)
        else:
            args.append(_flag(value))
    return args


def common_args(job, options, paths: LaunchPaths, bf16: bool) -> Dict[str, Any]:
    has_validation = paths.validation_dataset is not None
    target_modules = options["target_modules"]
    values: Dict[str, Any] = {
        "model": str(paths.model),
        "tuner_type": "lora",
        "torch_dtype": "bfloat16" if bf16 else "float32",
        "attn_impl": "sdpa",
        "output_dir": str(paths.output / "checkpoints"),
        # A fixed directory lets a new attempt find the previous checkpoints.
        "add_version": False,
        # check_model=True calls ModelScope with trainer metadata on start.
        "check_model": False,
        "dataset": str(paths.train_dataset),
        "val_dataset": str(paths.validation_dataset) if has_validation else None,
        "split_dataset_ratio": 0,
        "dataset_num_proc": 1,
        "load_from_cache_file": False,
        "dataloader_num_workers": 0,
        "max_length": options["max_length"],
        "learning_rate": options["learning_rate"],
        "per_device_train_batch_size": options["per_device_train_batch_size"],
        "per_device_eval_batch_size": options["per_device_train_batch_size"],
        "gradient_accumulation_steps": options["gradient_accumulation_steps"],
        "lora_rank": options["lora_rank"],
        "lora_alpha": options["lora_alpha"],
        "lora_dropout": options["lora_dropout"],
        "target_modules": (
            [target_modules] if isinstance(target_modules, str) else target_modules
        ),
        "gradient_checkpointing": options["gradient_checkpointing"],
        "seed": options["seed"],
        "data_seed": options["seed"],
        "warmup_ratio": options["warmup_ratio"],
        "lr_scheduler_type": LR_SCHEDULERS[options["lr_scheduler_type"]],
        **training_length(job, options),
        "save_strategy": "steps",
        "save_steps": options["save_steps"],
        "save_total_limit": SAVE_TOTAL_LIMIT,
        "save_only_model": False,
        "eval_strategy": "steps" if has_validation else "no",
        "eval_steps": (
            (options["eval_steps"] or options["save_steps"]) if has_validation else None
        ),
        "logging_steps": 1,
        "logging_first_step": True,
        "report_to": "none",
        "disable_tqdm": True,
        "ddp_timeout": DDP_TIMEOUT_SECONDS,
        "external_plugins": str(PLUGIN),
        "callbacks": CALLBACK_NAME,
    }
    if options["distributed"] != "ddp":
        values["deepspeed"] = options["distributed"]
    if paths.resume is not None:
        values["resume_from_checkpoint"] = str(paths.resume)
    return values


def _grpo_args(options) -> Dict[str, Any]:
    values = {
        "rlhf_type": "grpo",
        "num_generations": options["num_generations"],
        "max_completion_length": options["max_completion_length"],
        "temperature": options["temperature"],
        "top_p": options["top_p"],
        "beta": options["beta"],
        # Evaluation samples num_generations completions per prompt; this keeps
        # the global eval batch divisible by it for any GPU count.
        "per_device_eval_batch_size": options["num_generations"],
        "log_completions": False,
        "use_vllm": options["use_vllm"],
    }
    if options["use_vllm"]:
        values["vllm_mode"] = "colocate"
        values["vllm_gpu_memory_utilization"] = options["vllm_gpu_memory_utilization"]
    return values


def recipe_args(job, options, paths: LaunchPaths) -> Dict[str, Any]:
    recipe = job["recipe"]
    # Overlong SFT/DPO rows keep their first max_length tokens, as the
    # tokenizer preview reports, instead of ms-swift's default of dropping
    # the row. Online recipes keep ms-swift's left truncation of prompts.
    if recipe == "sft-lora":
        # Train the final assistant reply only, as the job contract states.
        return {"loss_scale": "last_round", "truncation_strategy": "right"}
    if recipe == "dpo":
        return {
            "rlhf_type": "dpo",
            "beta": options["beta"],
            "loss_type": options["loss_type"],
            "truncation_strategy": "right",
        }
    if recipe == "grpo":
        return {**_grpo_args(options), "reward_funcs": EXACT_REWARD_NAME}
    if recipe == "agentic-grpo":
        return {
            **_grpo_args(options),
            "reward_funcs": GROUNDED_REWARD_NAME,
            "multi_turn_scheduler": SCHEDULER_NAME,
            "max_turns": options["max_turns"],
        }
    # OPD uses GKD with a frozen in-process teacher; ``seq_kd`` stays at its
    # default False (deprecated and rejected in 4.6.1).
    return {
        "rlhf_type": "gkd",
        "teacher_model": str(paths.teacher_model),
        "lmbda": options["lmbda"],
        "beta": options["beta"],
        "temperature": options["temperature"],
        "max_completion_length": options["max_completion_length"],
        "use_vllm": False,
    }


def swift_command(job, options, paths: LaunchPaths, bf16: bool) -> List[str]:
    """Return the full argv for the executor process."""
    subcommand = "sft" if job["recipe"] == "sft-lora" else "rlhf"
    values = common_args(job, options, paths, bf16)
    values.update(recipe_args(job, options, paths))
    return [sys.executable, "-u", "-m", "swift.cli.main", subcommand, *_pairs(values)]


def swift_environment(
    job,
    options,
    output: Path,
    scratch: Path,
    stop_file: Path,
    probe_started_at: Optional[float],
) -> Dict[str, str]:
    """Environment for the executor and every rank it starts.

    The container may only write to the scratch directory (``HOME``/``TMPDIR``),
    the output directory and the model caches, so compiler caches and the
    datasets cache are placed in scratch. The datasets cache also keeps
    Arrow copies of private rows out of the shared ``HF_HOME``.
    """
    env = dict(os.environ)
    env.update(
        {
            "NPROC_PER_NODE": str(job_gpu_count(job)),
            "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
            "HF_HUB_DISABLE_TELEMETRY": "1",
            # vLLM (in the vLLM image) otherwise reports usage statistics.
            "VLLM_NO_USAGE_STATS": "1",
            "DO_NOT_TRACK": "1",
            "HF_HUB_OFFLINE": "1",
            "HF_DATASETS_CACHE": str(scratch / "datasets"),
            "TRITON_CACHE_DIR": str(scratch / "triton"),
            "TORCHINDUCTOR_CACHE_DIR": str(scratch / "torchinductor"),
            "TORCH_EXTENSIONS_DIR": str(scratch / "torch_extensions"),
            "XDG_CACHE_HOME": str(scratch / "cache"),
            "MPLCONFIGDIR": str(scratch / "matplotlib"),
            "TOKENIZERS_PARALLELISM": "false",
            "PYTHONUNBUFFERED": "1",
            "GPUSTACK_TRAINING_OUTPUT": str(output),
            "GPUSTACK_TRAINING_ATTEMPT": str(job["attempt"]),
            "GPUSTACK_TRAINING_STOP_FILE": str(stop_file),
            "GPUSTACK_TRAINING_DISTRIBUTED": options["distributed"],
        }
    )
    # The trainer runs as the Worker's uid, which has no passwd entry in the
    # image; getpass.getuser() (torch inductor, among others) reads these first.
    for name in ("USER", "LOGNAME"):
        env.setdefault(name, "gpustack-training")
    # ms-swift skips logging.jsonl on PAI and switches other behavior.
    env.pop("PAI_TRAINING_JOB_ID", None)
    # A checkpoint's args.json must never import plugins on its own.
    env.pop("SWIFT_TRUST_REMOTE_PLUGINS", None)
    env.pop("GPUSTACK_TRAINING_PROBE_STARTED_AT", None)
    if probe_started_at is not None:
        env["GPUSTACK_TRAINING_PROBE_STARTED_AT"] = repr(probe_started_at)
    return env
