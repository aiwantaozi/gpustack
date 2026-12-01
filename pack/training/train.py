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
STOP_REQUESTED = False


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


def model_reference(value):
    if not isinstance(value, str):
        raise TypeError("A model reference must be a string.")
    if MODEL_ID.fullmatch(value) and all(
        part not in {".", ".."} for part in value.split("/")
    ):
        return value
    root = Path(os.getenv("GPUSTACK_TRAINING_MODEL_ROOT", "/models")).resolve()
    path = Path(value)
    if path.is_absolute() and path.resolve().is_relative_to(root) and path.is_dir():
        return str(path.resolve())
    raise ValueError("Use a Hugging Face repository ID or a mounted model directory.")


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
    job["model_id"] = model_reference(job.get("model_id") or DEFAULT_MODEL)
    if job["recipe"] == "opd":
        job["teacher_model_id"] = model_reference(job.get("teacher_model_id"))
    opd_options = job.get("opd_options")
    if opd_options is not None and (
        job["recipe"] != "opd" or not isinstance(opd_options, dict)
    ):
        raise ValueError("OPD options must be an object on an OPD job.")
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
    if job.get("opd_options") is not None:
        stable["opd_options"] = job["opd_options"]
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
            available = max_length - len(row["prompt_ids"])
            chosen = row["chosen_ids"][:available]
            rejected = row["rejected_ids"][:available]
            if not chosen or not rejected or chosen == rejected:
                raise ValueError(
                    "A DPO answer pair has no distinct targets after truncation."
                )


def build_trainer(job, output, refs, callback):
    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer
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
    opd_options = (job.get("opd_options") or {}) if recipe == "opd" else {}
    use_cpu = os.getenv("GPUSTACK_TRAINING_CPU") == "1"
    if not use_cpu and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable to the training container.")
    use_bf16 = not use_cpu and torch.cuda.is_bf16_supported()
    kwargs = model_kwargs(refs["model_revision"])
    model = AutoModelForCausalLM.from_pretrained(
        job["model_id"], dtype=torch.bfloat16 if use_bf16 else torch.float32, **kwargs
    )
    refs["model_revision"] = (
        getattr(model.config, "_commit_hash", None) or refs["model_revision"]
    )
    tokenizer = AutoTokenizer.from_pretrained(
        job["model_id"], revision=refs["model_revision"], trust_remote_code=False
    )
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
        "per_device_train_batch_size": opd_options.get(
            "per_device_train_batch_size", 4 if uses_grpo else 1
        ),
        "per_device_eval_batch_size": 4 if uses_grpo else 1,
        "learning_rate": opd_options.get("learning_rate", 2e-4),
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
            r=opd_options.get("lora_rank", 8),
            lora_alpha=opd_options.get("lora_alpha", 16),
            lora_dropout=0,
            target_modules=["q_proj", "v_proj"],
        ),
        "callbacks": [callback],
    }
    if recipe == "sft-lora":
        trainer = SFTTrainer(
            args=SFTConfig(**options, max_length=1024, completion_only_loss=True),
            **trainer_args,
        )
        validate_sft_targets(trainer)
    elif recipe == "dpo":
        max_length = 1024
        trainer = DPOTrainer(
            args=DPOConfig(**options, max_length=max_length, beta=0.1),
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
        teacher = AutoModelForCausalLM.from_pretrained(
            job["teacher_model_id"],
            dtype=torch.bfloat16 if use_bf16 else torch.float32,
            **model_kwargs(refs["teacher_model_revision"]),
        )
        refs["teacher_model_revision"] = (
            getattr(teacher.config, "_commit_hash", None)
            or refs["teacher_model_revision"]
        )
        teacher_tokenizer = AutoTokenizer.from_pretrained(
            job["teacher_model_id"],
            revision=refs["teacher_model_revision"],
            trust_remote_code=False,
        )
        if tokenizer.get_vocab() != teacher_tokenizer.get_vocab() or (
            tokenizer.eos_token_id != teacher_tokenizer.eos_token_id
            or tokenizer.bos_token_id != teacher_tokenizer.bos_token_id
        ):
            raise ValueError(
                "OPD requires identical token IDs for teacher and student."
            )
        teacher.requires_grad_(False)
        trainer = DistillationTrainer(
            args=DistillationConfig(
                **options,
                gradient_accumulation_steps=opd_options.get(
                    "gradient_accumulation_steps", 1
                ),
                max_completion_length=opd_options.get("max_completion_length", 96),
                temperature=opd_options.get("temperature", 1.0),
                top_p=opd_options.get("top_p", 1.0),
                beta=opd_options.get("beta", 0.5),
                use_vllm=False,
            ),
            teacher_model=teacher,
            **trainer_args,
        )
    for adapter in trainer.model.peft_config.values():
        adapter.base_model_name_or_path = job["model_id"]
        adapter.revision = refs["model_revision"]
    return trainer


def training_callback(output, attempt):
    from transformers import TrainerCallback

    class TrainingCallback(TrainerCallback):
        def on_step_end(self, args, state, control, **kwargs):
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
            if not state.is_world_process_zero:
                return
            with (output / "metrics.jsonl").open("a", encoding="utf-8") as stream:
                for name, value in (logs or {}).items():
                    if not isinstance(value, (int, float)) or not math.isfinite(value):
                        continue
                    # TRL carries its cumulative training count into eval logs.
                    if name == "eval_num_tokens":
                        continue
                    metric = (
                        "eval/" + name[5:]
                        if name.startswith("eval_")
                        else "train/" + name
                    )
                    stream.write(
                        json.dumps(
                            {
                                "step": state.global_step,
                                "name": metric,
                                "value": value,
                                "attempt": attempt,
                            }
                        )
                        + "\n"
                    )

    return TrainingCallback()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", type=Path)
    parser.add_argument("output", type=Path)
    cli = parser.parse_args()
    job = load_job(cli.job)
    output = cli.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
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
    callback = training_callback(output, job["attempt"])
    trainer = build_trainer(job, output, refs, callback)
    atomic_json(revision_path, refs)
    if STOP_REQUESTED:
        return 143
    trainer.train(resume_from_checkpoint=str(resume) if resume else None)
    if STOP_REQUESTED:
        return 143
    artifact = Path(tempfile.mkdtemp(prefix=f"adapter-{job['attempt']}-", dir=output))
    trainer.save_model(str(artifact))
    if not (artifact / "adapter_model.safetensors").is_file():
        raise RuntimeError("Trainer did not create a deployable adapter.")
    write_result(
        output,
        artifact,
        job["attempt"],
        last_checkpoint(output / "checkpoints"),
        model_id=job["model_id"],
        model_revision=refs["model_revision"],
        step=trainer.state.global_step,
    )
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (TypeError, ValueError, RuntimeError) as error:
        print(f"Training failed: {error}", file=sys.stderr)
        sys.exit(1)
