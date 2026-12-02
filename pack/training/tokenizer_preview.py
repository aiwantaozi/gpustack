"""Run the training image's text preprocessing without model weights."""

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

from train import (
    DEFAULT_SEQUENCE_LENGTH,
    REVISION,
    TrainingInputError,
    atomic_json,
    dpo_target_error,
    format_row,
    model_reference,
)

MAX_INPUT_BYTES = 1024**2
MAX_ROWS = 10


def load_preview_job(path: Path):
    with path.open("rb") as stream:
        data = stream.read(MAX_INPUT_BYTES + 1)
    if len(data) > MAX_INPUT_BYTES:
        raise TrainingInputError("Tokenizer preview input exceeds 1 MiB.")
    try:
        job = json.loads(data)
    except ValueError as error:
        raise TrainingInputError("Tokenizer preview needs a valid JSON job.") from error
    if not isinstance(job, dict) or job.get("recipe") not in {"sft-lora", "dpo"}:
        raise TrainingInputError("Tokenizer preview is available for SFT and DPO.")
    dataset = job.get("dataset")
    if not isinstance(dataset, dict):
        raise TrainingInputError("Tokenizer preview needs a dataset object.")
    training = dataset.get("rows")
    validation = dataset.get("validation_rows")
    if validation is None:
        validation = []
    if not isinstance(training, list) or not isinstance(validation, list):
        raise TrainingInputError("Tokenizer preview requires lists of sample rows.")
    if not training and not validation:
        raise TrainingInputError("Tokenizer preview needs at least one sample row.")
    if len(training) + len(validation) > MAX_ROWS:
        raise TrainingInputError("Tokenizer preview accepts at most 10 rows.")
    return job, (("train", training), ("validation", validation))


def _load_tokenizer(job):
    from transformers import AutoTokenizer

    source = job.get("model_source")
    if source == "modelscope":
        raise TrainingInputError(
            "Tokenizer preview requires a local model or a pinned Hugging Face revision."
        )
    reference = model_reference(job.get("model_id"), source)
    is_local = reference.startswith("/")
    revision = None if is_local else job.get("model_revision")
    if not is_local and (
        not isinstance(revision, str) or not REVISION.fullmatch(revision)
    ):
        raise TrainingInputError(
            "Tokenizer preview requires a full Hugging Face commit hash."
        )
    try:
        tokenizer = AutoTokenizer.from_pretrained(
            reference, revision=revision, trust_remote_code=False
        )
    except (OSError, ValueError) as error:
        raise TrainingInputError(
            "Could not load the selected model's tokenizer."
        ) from error
    pad_token = tokenizer.pad_token or tokenizer.eos_token
    if pad_token not in tokenizer.get_vocab():
        raise TrainingInputError(
            "The tokenizer needs a valid padding or end-of-sequence token."
        )
    tokenizer.pad_token = pad_token
    return tokenizer, revision


def _sequence_counts(input_tokens, retained_tokens, target_tokens):
    return {
        "input_tokens": input_tokens,
        "retained_tokens": retained_tokens,
        "target_tokens": target_tokens,
    }


def _sft_preview(tokenizer, output):
    from trl import SFTConfig, SFTTrainer

    config = SFTConfig(
        output_dir=str(output),
        use_cpu=True,
        report_to="none",
        max_length=DEFAULT_SEQUENCE_LENGTH,
        completion_only_loss=True,
    )
    uncapped = replace(config, max_length=None)
    state = SimpleNamespace(
        _tokenizer=tokenizer,
        chat_template=None,
        completion_only_loss=config.completion_only_loss,
    )

    def prepare(dataset, args):
        # TRL's text preparation only reads the tokenizer and these dataset settings.
        return SFTTrainer._prepare_dataset(
            state, dataset, tokenizer, args, False, None, "preview"
        )

    def counts(dataset):
        encoded = prepare(dataset, uncapped)
        row = encoded[0]
        total = len(row["input_ids"])
        prompt_tokens = next(
            (index for index, label in enumerate(row["labels"]) if label != -100),
            total,
        )
        retained = prepare(encoded, config) if total > config.max_length else encoded
        target_tokens = (
            sum(label != -100 for label in retained[0]["labels"][1:])
            if len(retained)
            else 0
        )
        error = (
            None
            if target_tokens
            else "An SFT row has no trainable answer tokens after truncation."
        )
        return (
            prompt_tokens,
            {
                "completion": _sequence_counts(
                    total, min(total, config.max_length), target_tokens
                )
            },
            error,
        )

    return config.max_length, counts


def _dpo_preview(tokenizer, output, max_length):
    from trl import DPOConfig, DPOTrainer
    from trl.trainer.dpo_trainer import DataCollatorForPreference

    config = DPOConfig(
        output_dir=str(output), use_cpu=True, report_to="none", max_length=max_length
    )
    uncapped = replace(config, max_length=None)
    state = SimpleNamespace(_tokenizer=tokenizer)
    collator = DataCollatorForPreference(
        pad_token_id=tokenizer.pad_token_id,
        max_length=config.max_length,
        truncation_mode=config.truncation_mode,
        pad_to_multiple_of=config.pad_to_multiple_of,
    )

    def counts(dataset):
        # Uncapped preparation retains prompts which the Trainer would drop.
        row = DPOTrainer._prepare_dataset(
            state, dataset, tokenizer, uncapped, "preview"
        )[0]
        batch = collator([row])
        prompt_tokens = len(row["prompt_ids"])
        sequences = {
            name: _sequence_counts(
                prompt_tokens + len(row[f"{name}_ids"]),
                int(batch["attention_mask"][index].sum().item()),
                int(batch["completion_mask"][index][1:].sum().item()),
            )
            for index, name in enumerate(("chosen", "rejected"))
        }
        return prompt_tokens, sequences, dpo_target_error(row, max_length)

    return config.max_length, counts


def _preview_row(row, recipe, counts):
    from datasets import Dataset
    from jinja2 import TemplateError

    try:
        row = format_row(row, recipe)
    except ValueError as error:
        return {"prompt_tokens": None, "sequences": {}, "error": str(error)}
    try:
        prompt_tokens, sequences, error = counts(Dataset.from_list([row]))
    except (ValueError, RuntimeError, TypeError, IndexError, TemplateError):
        return {
            "prompt_tokens": None,
            "sequences": {},
            "error": "The selected tokenizer or chat template could not process this row.",
        }
    return {"prompt_tokens": prompt_tokens, "sequences": sequences, "error": error}


def _dpo_length(job):
    options = job.get("dpo_options")
    if options is None:
        options = {}
    if not isinstance(options, dict):
        raise TrainingInputError("DPO options must be an object.")
    max_length = options.get("max_length", DEFAULT_SEQUENCE_LENGTH)
    if type(max_length) is not int or not 64 <= max_length <= 4096:
        raise TrainingInputError("DPO maximum sequence length must be 64 to 4096.")
    return max_length


def _preview(path, output):
    job, splits = load_preview_job(path)
    recipe = job["recipe"]
    max_length = _dpo_length(job) if recipe == "dpo" else DEFAULT_SEQUENCE_LENGTH
    tokenizer, revision = _load_tokenizer(job)
    if recipe == "sft-lora":
        max_length, counts = _sft_preview(tokenizer, output)
    else:
        max_length, counts = _dpo_preview(tokenizer, output, max_length)
    rows = [
        {"split": split, "row_number": number, **_preview_row(row, recipe, counts)}
        for split, records in splits
        for number, row in enumerate(records, 1)
    ]
    return {
        "recipe": recipe,
        "model_revision": revision,
        "max_length": max_length,
        "rows": rows,
    }


def run_tokenizer_preview(path: Path, output: Path) -> int:
    report = output / "tokenizer-preview.json"
    error_path = output / "training-error.txt"
    report.unlink(missing_ok=True)
    error_path.unlink(missing_ok=True)
    try:
        atomic_json(report, _preview(path, output))
    except TrainingInputError as error:
        error_path.write_text(str(error), encoding="utf-8")
        raise
    return 0
