"""Entry point for a single post-training job in an isolated GPU workload."""

import argparse
import hashlib
import json
import math
import os
import re
import signal
import sys
import tempfile
import time
from pathlib import Path

from agentic_rl import ToolUseGame, TrajectoryWriter, grounded_reward, validated_facts

RECIPES = {"sft-lora", "dpo", "grpo", "opd", "agentic-grpo"}
MODEL_ID = re.compile(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+")
REVISION = re.compile(r"[a-f0-9]{40}")
CHECKPOINT_NAME = re.compile(r"checkpoint-([1-9][0-9]*)")
CHECKPOINT_FILES = {
    "adapter_model.safetensors",
    "adapter_config.json",
    "optimizer.pt",
    "scheduler.pt",
    "trainer_state.json",
    "rng_state.pth",
}
DEFAULT_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
DEFAULT_SEQUENCE_LENGTH = 1024
STOP_REQUESTED = False
MODEL_SOURCES = {"huggingface", "modelscope", "local_path"}
SNAPSHOT_PATTERNS = (
    "*.safetensors",
    "*.json",
    "*.model",
    "*.txt",
    "*.tiktoken",
    "*.jinja",
)


class TrainingInputError(ValueError):
    """An actionable input or runtime error safe to show on the training job."""


def messages_from(row):
    messages = row.get("messages") if isinstance(row, dict) else None
    if not isinstance(messages, list) or not messages:
        raise ValueError("Each dataset row needs a nonempty messages list.")
    for message in messages:
        if (
            not isinstance(message, dict)
            or message.get("role") not in {"system", "user", "assistant"}
            or not isinstance(message.get("content"), str)
            or not message["content"].strip()
        ):
            raise ValueError("Messages need a supported role and nonempty content.")
    return [{"role": msg["role"], "content": msg["content"]} for msg in messages]


def format_sft(row):
    messages = messages_from(row)
    if messages[-1]["role"] != "assistant" or not any(
        msg["role"] == "user" for msg in messages[:-1]
    ):
        raise ValueError("SFT requires a user prompt and a final assistant reply.")
    return {"prompt": messages[:-1], "completion": messages[-1:]}


def format_dpo(row):
    messages = messages_from(row)
    chosen, rejected = row.get("chosen"), row.get("rejected")
    if messages[-1]["role"] != "user":
        raise ValueError("DPO requires a final user prompt.")
    if (
        not isinstance(chosen, str)
        or not isinstance(rejected, str)
        or not chosen.strip()
        or not rejected.strip()
        or chosen.strip() == rejected.strip()
    ):
        raise ValueError("DPO requires nonempty, distinct chosen and rejected answers.")
    return {
        "prompt": messages,
        "chosen": [{"role": "assistant", "content": chosen}],
        "rejected": [{"role": "assistant", "content": rejected}],
    }


def format_online(row, recipe):
    messages = messages_from(row)
    if messages[-1]["role"] == "assistant":
        messages = messages[:-1]
    if not messages or messages[-1]["role"] != "user":
        raise ValueError("Online training requires a final user prompt.")
    result = {"prompt": messages}
    if recipe in {"grpo", "agentic-grpo"}:
        answer = row.get("answer")
        if not isinstance(answer, str) or not answer.strip():
            raise ValueError("GRPO requires a nonempty answer for each prompt.")
        result["answer"] = answer
    if recipe == "agentic-grpo":
        # One string column preserves heterogeneous key sets when Arrow builds the dataset.
        result["facts_json"] = json.dumps(validated_facts(row.get("facts"), answer))
    return result


def format_row(row, recipe):
    if recipe == "sft-lora":
        return format_sft(row)
    if recipe == "dpo":
        return format_dpo(row)
    return format_online(row, recipe)


def model_reference(value, source=None):
    if not isinstance(value, str):
        raise TrainingInputError("Select a model for each required role.")
    if source is not None and source not in MODEL_SOURCES:
        raise TrainingInputError("Unknown training model source.")
    if (
        source != "local_path"
        and MODEL_ID.fullmatch(value)
        and all(part not in {".", ".."} for part in value.split("/"))
    ):
        return value
    if source in {"huggingface", "modelscope"}:
        raise TrainingInputError(
            "Enter a model repository ID in namespace/name format."
        )
    root = Path(os.getenv("GPUSTACK_TRAINING_MODEL_ROOT", "/models")).resolve()
    path = Path(value)
    if path.is_absolute() and ".." not in path.parts and path.is_dir():
        resolved = path.resolve()
        if resolved.is_relative_to(root):
            return str(resolved)
    raise TrainingInputError(
        "The local model must be a directory under the training Worker's mounted model root."
    )


def resolve_model_source(job, output, role):
    model_id = job[f"{role}_id"]
    source = job.get(f"{role}_source")
    if source == "local_path":
        return model_reference(model_id, source)
    if source != "modelscope":
        return model_id
    # Retries with a checkpoint must load the same immutable copy, even if the
    # repository's default branch has advanced. Each job owns its snapshot.
    directory = output / "model-snapshots" / role
    if not directory.resolve().is_relative_to(output.resolve()):
        raise TrainingInputError(
            "The ModelScope snapshot is outside the job directory."
        )
    marker = directory / ".training-model.json"
    if marker.is_file():
        if json.loads(marker.read_text(encoding="utf-8")) != {"repo": model_id}:
            raise TrainingInputError(
                "The saved ModelScope snapshot belongs to another model."
            )
        return str(directory)
    if job["attempt"] > 1:
        raise TrainingInputError("The ModelScope snapshot needed to resume is missing.")
    from modelscope import snapshot_download

    try:
        snapshot_download(
            model_id=model_id,
            local_dir=str(directory),
            allow_patterns=list(SNAPSHOT_PATTERNS),
        )
    except Exception as error:
        raise TrainingInputError(
            "Could not download the ModelScope model. "
            "Check repository access and Worker connectivity."
        ) from error
    if not (directory / "config.json").is_file() or not any(
        directory.glob("*.safetensors")
    ):
        raise TrainingInputError(
            "The selected ModelScope repository needs a Transformers config "
            "and safetensors weights."
        )
    atomic_json(marker, {"repo": model_id})
    return str(directory)


def validate_model_selection(job, role, fallback=None):
    key = f"{role}_id"
    source = job.get(f"{role}_source")
    value = job.get(key) or fallback
    resolved = model_reference(value, source)
    # Keep the selected identifier in the artifact metadata. Loading uses
    # the real path inside the Worker's model mount.
    job[key] = value if source == "local_path" else resolved


def load_job(path):
    job = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(job, dict) or job.get("recipe") not in RECIPES:
        raise ValueError("Unsupported training recipe.")
    dataset = job.get("dataset")
    if not isinstance(dataset, dict):
        raise TypeError("The job needs a dataset object.")
    if not isinstance(dataset.get("rows"), list) or not dataset["rows"]:
        raise ValueError("The training dataset is empty.")
    for key in ("max_steps", "attempt"):
        if type(job.get(key)) is not int or job[key] < 1:
            raise ValueError(f"{key} must be a positive integer.")
    validate_model_selection(job, "model", DEFAULT_MODEL)
    if job["recipe"] == "opd":
        validate_model_selection(job, "teacher_model")
    for recipe in ("opd", "dpo"):
        options = job.get(f"{recipe}_options")
        if options is not None and (
            job["recipe"] != recipe or not isinstance(options, dict)
        ):
            raise ValueError(
                f"{recipe.upper()} options must be an object on a {recipe.upper()} job."
            )
    for key in ("model_revision", "teacher_model_revision"):
        revision = job.get(key)
        if revision is not None and (
            not isinstance(revision, str) or not REVISION.fullmatch(revision)
        ):
            raise ValueError(f"{key} must be a full Git commit hash.")
    for key in ("rows", "validation_rows"):
        rows = dataset.get(key)
        if rows is None:
            continue
        if not isinstance(rows, list):
            raise TypeError(f"Dataset {key} must be a list.")
        for row in rows:
            format_row(row, job["recipe"])
    return job


def atomic_json(path, payload):
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, delete=False
    ) as stream:
        temporary = Path(stream.name)
        json.dump(payload, stream, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def checkpoint_complete(path, require_marker=True):
    if CHECKPOINT_NAME.fullmatch(path.name) is None or not path.is_dir():
        return False
    if require_marker and not (path / ".complete").is_file():
        return False
    return all((path / name).is_file() for name in CHECKPOINT_FILES)


def last_checkpoint(root):
    if not root.is_dir():
        return None
    candidates = [item for item in root.iterdir() if checkpoint_complete(item)]
    return max(candidates, key=lambda item: int(item.name.split("-")[1]), default=None)


def write_result(root, artifact, attempt, checkpoint=None, **details):
    result = {
        "artifact": artifact.resolve().relative_to(root.resolve()).as_posix(),
        "attempt": attempt,
        **details,
    }
    if checkpoint:
        result["checkpoint"] = (
            checkpoint.resolve().relative_to(root.resolve()).as_posix()
        )
    atomic_json(root / "result.json", result)


def stopping(signum, frame):
    global STOP_REQUESTED
    STOP_REQUESTED = True


def exact_reward(completions, answer, **kwargs):
    if len(completions) != len(answer):
        raise ValueError("Each sampled completion needs a reference answer.")

    def normalized(value):
        return value.strip().replace(",", "").casefold()

    def extract(completion):
        text = completion[-1]["content"] if isinstance(completion, list) else completion
        boxed = re.findall(r"\\boxed\{([^{}]+)\}", text)
        return normalized(boxed[-1] if boxed else text)

    return [
        float(extract(completion) == normalized(expected))
        for completion, expected in zip(completions, answer)
    ]


def input_key(job):
    stable = {
        key: job.get(key)
        for key in (
            "id",
            "recipe",
            "model_id",
            "model_revision",
            "teacher_model_id",
            "teacher_model_revision",
            "max_steps",
            "dataset",
        )
    }
    # Older jobs omitted these options from their saved checkpoint identities.
    for key in ("opd_options", "dpo_options", "model_source", "teacher_model_source"):
        if job.get(key) is not None:
            stable[key] = job[key]
    return hashlib.sha256(json.dumps(stable, sort_keys=True).encode()).hexdigest()


def model_kwargs(revision):
    return {
        "revision": revision,
        "trust_remote_code": False,
        "use_safetensors": True,
    }


def validate_sft_targets(trainer):
    for rows in (trainer.train_dataset, trainer.eval_dataset):
        if rows is None:
            continue
        for row in rows:
            if not any(label != -100 for label in row["labels"][1:]):
                raise ValueError(
                    "An SFT row has no trainable answer tokens after truncation."
                )


def validate_dpo_targets(trainer, training, validation, max_length):
    for source, prepared in (
        (training, trainer.train_dataset),
        (validation, trainer.eval_dataset),
    ):
        if source is None:
            continue
        if len(source) != len(prepared):
            raise ValueError("A DPO prompt fills the context before its answers.")
        for row in prepared:
            error = dpo_target_error(row, max_length)
            if error:
                raise ValueError(error)


def dpo_target_error(row, max_length):
    available = max_length - len(row["prompt_ids"])
    if available <= 0:
        return "A DPO prompt fills the context before its answers."
    chosen = row["chosen_ids"][:available]
    rejected = row["rejected_ids"][:available]
    if not chosen or not rejected or chosen == rejected:
        return "A DPO answer pair has no distinct targets after truncation."
    return None


def load_training_model(job, output, refs, role, dtype):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    reference = resolve_model_source(job, output, role)
    revision_key = f"{role}_revision"
    try:
        model = AutoModelForCausalLM.from_pretrained(
            reference, dtype=dtype, **model_kwargs(refs[revision_key])
        )
        refs[revision_key] = (
            getattr(model.config, "_commit_hash", None) or refs[revision_key]
        )
        tokenizer = AutoTokenizer.from_pretrained(
            reference, revision=refs[revision_key], trust_remote_code=False
        )
    except (OSError, ValueError) as error:
        label = "teacher model" if role == "teacher_model" else "base model"
        raise TrainingInputError(
            f"Could not load the {label}. Use a supported Transformers causal model "
            "with safetensors and a tokenizer."
        ) from error
    return model, tokenizer


def _opd_model_metadata(job, output, refs, role):
    from transformers import AutoConfig, AutoTokenizer

    reference = resolve_model_source(job, output, role)
    revision_key = f"{role}_revision"
    try:
        config = AutoConfig.from_pretrained(
            reference, revision=refs[revision_key], trust_remote_code=False
        )
        refs[revision_key] = getattr(config, "_commit_hash", None) or refs[revision_key]
        tokenizer = AutoTokenizer.from_pretrained(
            reference, revision=refs[revision_key], trust_remote_code=False
        )
    except (OSError, ValueError) as error:
        label = "teacher" if role == "teacher_model" else "student"
        raise TrainingInputError(
            f"Could not read the OPD {label} model configuration and tokenizer."
        ) from error
    return reference, config, tokenizer


def load_opd_models(job, output, refs, dtype):
    from transformers import AutoModelForCausalLM

    print("Checking OPD student and teacher tokenizers.")
    student_ref, student_config, student_tokenizer = _opd_model_metadata(
        job, output, refs, "model"
    )
    teacher_ref, teacher_config, teacher_tokenizer = _opd_model_metadata(
        job, output, refs, "teacher_model"
    )
    if student_tokenizer.get_vocab() != teacher_tokenizer.get_vocab() or (
        student_tokenizer.eos_token_id != teacher_tokenizer.eos_token_id
        or student_tokenizer.bos_token_id != teacher_tokenizer.bos_token_id
    ):
        raise TrainingInputError(
            "OPD requires identical token IDs for teacher and student."
        )
    print("OPD tokenizers are compatible. Loading model weights.")
    try:
        student = AutoModelForCausalLM.from_pretrained(
            student_ref,
            config=student_config,
            dtype=dtype,
            **model_kwargs(refs["model_revision"]),
        )
        teacher = AutoModelForCausalLM.from_pretrained(
            teacher_ref,
            config=teacher_config,
            dtype=dtype,
            **model_kwargs(refs["teacher_model_revision"]),
        )
    except (OSError, ValueError) as error:
        raise TrainingInputError(
            "Could not load the OPD student or teacher weights. "
            "Use supported Transformers causal models with Safetensors weights."
        ) from error
    return student, student_tokenizer, teacher


def validate_training_device(job, cuda, use_cpu):
    assigned = job.get("assigned_gpu")
    minimum = job.get("min_gpu_memory_gib")
    if minimum is not None and (type(minimum) is not int or minimum < 1):
        raise TrainingInputError(
            "Minimum GPU memory must be a positive integer in GiB."
        )
    if assigned is None:
        if minimum is not None:
            raise TrainingInputError("A GPU memory request requires an assigned GPU.")
        if not use_cpu and not cuda.is_available():
            raise RuntimeError("CUDA is unavailable to the training container.")
        return
    if not isinstance(assigned, dict) or not isinstance(assigned.get("uuid"), str):
        raise TrainingInputError("The GPU assignment requires a device UUID.")
    expected_uuid = assigned["uuid"].lower().removeprefix("gpu-")
    if not expected_uuid:
        raise TrainingInputError("The GPU assignment requires a device UUID.")
    if use_cpu:
        raise TrainingInputError("Disable CPU training to use the assigned GPU.")
    if not cuda.is_available():
        raise TrainingInputError(
            "CUDA is unavailable in the training container. Check the Worker's GPU runtime."
        )
    count = cuda.device_count()
    if count != 1:
        raise TrainingInputError(
            f"The training container needs exactly one CUDA device, but sees {count}. "
            "Check the Worker's GPU device mapping."
        )
    try:
        device = cuda.get_device_properties(0)
    except RuntimeError as error:
        raise TrainingInputError(
            "Could not inspect the assigned CUDA device. Check the Worker's GPU runtime."
        ) from error
    actual_uuid = str(getattr(device, "uuid", "") or "").lower().removeprefix("gpu-")
    if actual_uuid != expected_uuid:
        raise TrainingInputError(
            "The container's CUDA device does not match the assigned GPU. "
            "Check the Worker's GPU device mapping."
        )
    if minimum is not None and device.total_memory < minimum * 1024**3:
        raise TrainingInputError(
            f"Training requires at least {minimum} GiB of total GPU memory. "
            "The assigned device's CUDA capacity falls below this requirement."
        )


def build_trainer(job, output, refs, callback):
    import torch

    use_cpu = os.getenv("GPUSTACK_TRAINING_CPU") == "1"
    validate_training_device(job, torch.cuda, use_cpu)

    from datasets import Dataset
    from peft import LoraConfig
    from trl import (
        DistillationConfig,
        DistillationTrainer,
        DPOConfig,
        DPOTrainer,
        GRPOConfig,
        GRPOTrainer,
        SFTConfig,
        SFTTrainer,
    )

    recipe = job["recipe"]
    recipe_options = (
        job.get(f"{recipe}_options") or {} if recipe in ("opd", "dpo") else {}
    )
    use_bf16 = not use_cpu and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if use_bf16 else torch.float32
    teacher = None
    if recipe == "opd":
        model, tokenizer, teacher = load_opd_models(job, output, refs, dtype)
    else:
        model, tokenizer = load_training_model(job, output, refs, "model", dtype)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    def dataset_for(rows, split):
        if not rows:
            return None
        formatted = [format_row(row, recipe) for row in rows]
        if recipe == "agentic-grpo":
            for index, row in enumerate(formatted):
                row["task_id"] = f"{split}:{index}"
        return Dataset.from_list(formatted)

    training = dataset_for(job["dataset"]["rows"], "train")
    validation = dataset_for(job["dataset"].get("validation_rows"), "validation")
    uses_grpo = recipe in {"grpo", "agentic-grpo"}
    options = {
        "output_dir": str(output / "checkpoints"),
        "max_steps": job["max_steps"],
        "per_device_train_batch_size": recipe_options.get(
            "per_device_train_batch_size", 4 if uses_grpo else 1
        ),
        "per_device_eval_batch_size": 4 if uses_grpo else 1,
        "learning_rate": recipe_options.get("learning_rate", 2e-4),
        "gradient_accumulation_steps": recipe_options.get(
            "gradient_accumulation_steps", 1
        ),
        "use_cpu": use_cpu,
        "bf16": use_bf16,
        "fp16": False,
        "gradient_checkpointing": False,
        "dataloader_pin_memory": not use_cpu,
        "logging_steps": 1,
        "save_strategy": "steps",
        "save_steps": 1,
        "save_total_limit": 2,
        "eval_strategy": "steps" if validation is not None else "no",
        "eval_steps": max(1, min(10, job["max_steps"])),
        "report_to": "none",
        "disable_tqdm": True,
        "seed": 42,
    }
    trainer_args = {
        "model": model,
        "train_dataset": training,
        "eval_dataset": validation,
        "processing_class": tokenizer,
        "peft_config": LoraConfig(
            task_type="CAUSAL_LM",
            r=recipe_options.get("lora_rank", 8),
            lora_alpha=recipe_options.get("lora_alpha", 16),
            lora_dropout=0,
            target_modules=["q_proj", "v_proj"],
        ),
        "callbacks": [callback],
    }
    if recipe == "sft-lora":
        trainer = SFTTrainer(
            args=SFTConfig(
                **options, max_length=DEFAULT_SEQUENCE_LENGTH, completion_only_loss=True
            ),
            **trainer_args,
        )
        validate_sft_targets(trainer)
    elif recipe == "dpo":
        max_length = recipe_options.get("max_length", DEFAULT_SEQUENCE_LENGTH)
        trainer = DPOTrainer(
            args=DPOConfig(
                **options, max_length=max_length, beta=recipe_options.get("beta", 0.1)
            ),
            **trainer_args,
        )
        validate_dpo_targets(trainer, training, validation, max_length)
    elif uses_grpo:
        agentic = recipe == "agentic-grpo"
        environment_args = {}
        if agentic:
            writer = TrajectoryWriter(output / "trajectories.jsonl", job["attempt"])
            environment_args["environment_factory"] = lambda: ToolUseGame(writer)
        trainer = GRPOTrainer(
            args=GRPOConfig(
                **options,
                num_generations=4,
                max_completion_length=512 if agentic else 96,
                max_tool_calling_iterations=4 if agentic else None,
                use_vllm=False,
                remove_unused_columns=False,
                mask_truncated_completions=False,
            ),
            reward_funcs=grounded_reward if agentic else exact_reward,
            **environment_args,
            **trainer_args,
        )
    else:
        teacher.requires_grad_(False)
        trainer = DistillationTrainer(
            args=DistillationConfig(
                **options,
                max_completion_length=recipe_options.get("max_completion_length", 96),
                temperature=recipe_options.get("temperature", 1.0),
                top_p=recipe_options.get("top_p", 1.0),
                beta=recipe_options.get("beta", 0.5),
                use_vllm=False,
            ),
            teacher_model=teacher,
            **trainer_args,
        )
    for adapter in trainer.model.peft_config.values():
        adapter.base_model_name_or_path = job["model_id"]
        adapter.revision = refs["model_revision"]
    return trainer


def append_metrics(output, attempt, step, values):
    if not values:
        return
    with (output / "metrics.jsonl").open("a", encoding="utf-8") as stream:
        for name, value in values.items():
            stream.write(
                json.dumps(
                    {"step": step, "name": name, "value": value, "attempt": attempt}
                )
                + "\n"
            )


def record_cuda_peaks(output, attempt, step, previous):
    if os.getenv("GPUSTACK_TRAINING_CPU") == "1":
        return
    try:
        import torch

        if not torch.cuda.is_initialized():
            return
        # Each attempt runs in a fresh process. Reading allocator high-water marks
        # captures peaks between observations, including generation and evaluation.
        values = {
            "resource/cuda_peak_allocated_gib": torch.cuda.max_memory_allocated()
            / 2**30,
            "resource/cuda_peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
        }
        increases = {
            name: value
            for name, value in values.items()
            if value > previous.get(name, 0)
        }
        append_metrics(output, attempt, step, increases)
        previous.update(increases)
    except Exception as error:
        # A diagnostic write during exception unwinding must preserve the training error.
        print(f"Could not record CUDA memory peaks: {error}", file=sys.stderr)


def probe_timestamp():
    import torch

    if torch.cuda.is_initialized():
        torch.cuda.synchronize()
    return time.monotonic()


def record_probe_step(output, attempt, step, probe_started_at, step_started_at):
    if step_started_at is None:
        return
    elapsed = probe_timestamp() - step_started_at
    values = {}
    if step == 1:
        values["timing/startup_before_first_optimizer_step_seconds"] = (
            step_started_at - probe_started_at
        )
    values["timing/optimizer_step_seconds"] = elapsed
    append_metrics(output, attempt, step, values)


def trainer_log_metrics(logs):
    values = {}
    for name, value in (logs or {}).items():
        if not isinstance(value, (int, float)) or not math.isfinite(value):
            continue
        # TRL carries its cumulative training count into eval logs.
        if name == "eval_num_tokens":
            continue
        metric = "eval/" + name[5:] if name.startswith("eval_") else "train/" + name
        values[metric] = value
    return values


def training_callback(output, attempt, probe_started_at=None):
    from transformers import TrainerCallback

    class TrainingCallback(TrainerCallback):
        def __init__(self):
            self.step = 0
            self.primary = True
            self.peaks = {}
            self.probe_timing = probe_started_at is not None
            self.step_started_at = None

        def record_cuda_peaks(self):
            if self.primary:
                record_cuda_peaks(output, attempt, self.step, self.peaks)

        def on_step_begin(self, args, state, control, **kwargs):
            if self.probe_timing and state.is_world_process_zero:
                self.step_started_at = probe_timestamp()

        def on_step_end(self, args, state, control, **kwargs):
            self.step = state.global_step
            self.primary = state.is_world_process_zero
            record_probe_step(
                output, attempt, self.step, probe_started_at, self.step_started_at
            )
            self.step_started_at = None
            if STOP_REQUESTED:
                control.should_training_stop = True
                control.should_save = True
            return control

        def on_save(self, args, state, control, **kwargs):
            if state.is_world_process_zero:
                path = Path(args.output_dir) / f"checkpoint-{state.global_step}"
                if not checkpoint_complete(path, require_marker=False):
                    raise RuntimeError("Trainer produced an incomplete checkpoint.")
                atomic_json(path / ".complete", {"step": state.global_step})
            return control

        def on_log(self, args, state, control, logs=None, **kwargs):
            self.step = state.global_step
            self.primary = state.is_world_process_zero
            if not self.primary:
                return
            append_metrics(output, attempt, self.step, trainer_log_metrics(logs))
            self.record_cuda_peaks()

    return TrainingCallback()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--tokenizer-preview", action="store_true")
    mode.add_argument("--verify-gpu-assignment", action="store_true")
    parser.add_argument("job", type=Path)
    parser.add_argument("output", type=Path)
    cli = parser.parse_args()
    output = cli.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if cli.tokenizer_preview:
        from tokenizer_preview import run_tokenizer_preview

        return run_tokenizer_preview(cli.job, output)
    try:
        job = load_job(cli.job)
        if cli.verify_gpu_assignment and job.get("assigned_gpu") is None:
            raise TrainingInputError("This training attempt requires a GPU assignment.")
        return run_training(job, output)
    except TrainingInputError as error:
        (output / "training-error.txt").write_text(str(error), encoding="utf-8")
        raise


def run_training(job, output):
    probe_started_at = (
        time.monotonic() if os.getenv("GPUSTACK_TRAINING_PROBE_TIMING") == "1" else None
    )
    signal.signal(signal.SIGTERM, stopping)
    signal.signal(signal.SIGINT, stopping)
    revision_path = output / "input-manifest.json"
    identity = input_key(job)
    refs = {
        "identity": identity,
        "model_revision": job.get("model_revision"),
        "teacher_model_revision": job.get("teacher_model_revision"),
    }
    if revision_path.exists():
        existing = json.loads(revision_path.read_text())
        if existing["identity"] != identity:
            raise ValueError("The job no longer matches this output directory.")
        refs = existing
    resume = last_checkpoint(output / "checkpoints")
    if job["attempt"] > 1 and resume is None:
        raise ValueError("There is no complete checkpoint to resume.")
    callback = training_callback(output, job["attempt"], probe_started_at)
    try:
        return train_and_save(job, output, refs, resume, callback)
    finally:
        callback.record_cuda_peaks()


def train_and_save(job, output, refs, resume, callback):
    trainer = build_trainer(job, output, refs, callback)
    atomic_json(output / "input-manifest.json", refs)
    if STOP_REQUESTED:
        return 143
    trainer.train(resume_from_checkpoint=str(resume) if resume else None)
    if STOP_REQUESTED:
        return 143
    artifact = Path(tempfile.mkdtemp(prefix=f"adapter-{job['attempt']}-", dir=output))
    save_started_at = (
        probe_timestamp() if callback.probe_timing and callback.primary else None
    )
    trainer.save_model(str(artifact))
    if save_started_at is not None:
        append_metrics(
            output,
            job["attempt"],
            trainer.state.global_step,
            {"timing/final_adapter_save_seconds": probe_timestamp() - save_started_at},
        )
    if not (artifact / "adapter_model.safetensors").is_file():
        raise RuntimeError("Trainer did not create a deployable adapter.")
    runtime = {}
    if job.get("assigned_gpu") and os.getenv("GPUSTACK_TRAINING_CPU") != "1":
        # These are the actual revisions resolved by the loader and the training
        # dtype selected on the verified CUDA device for this successful attempt.
        runtime["calibration_runtime"] = {
            "precision": "bf16" if trainer.args.bf16 else "fp32",
            "signature": job.get("calibration_device_signature"),
            "model_revision": refs["model_revision"],
            "teacher_model_revision": refs["teacher_model_revision"],
        }
    write_result(
        output,
        artifact,
        job["attempt"],
        last_checkpoint(output / "checkpoints"),
        model_id=job["model_id"],
        model_revision=refs["model_revision"],
        step=trainer.state.global_step,
        **runtime,
    )
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (TypeError, ValueError, RuntimeError) as error:
        print(f"Training failed: {error}", file=sys.stderr)
        sys.exit(1)
