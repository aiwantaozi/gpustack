"""Tokenize SFT and DPO sample rows exactly as the ms-swift executor would.

The preview runs on CPU without model weights. It loads only the tokenizer
through ms-swift's ``get_processor`` and encodes each row with the same
template, loss scale (``last_round``) and right truncation that
``swift sft``/``swift rlhf --rlhf_type dpo`` use for training, then reports
untruncated, retained and trainable token counts per sequence.
"""

import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from checkpoints import atomic_json
from errors import TrainingInputError
from model_sources import TOKENIZER_PATTERNS
from training_job import REVISION, format_row, model_reference

MAX_INPUT_BYTES = 1024**2
MAX_ROWS = 10
MIN_LENGTH = 64
MAX_LENGTH = 32768
# Payloads without a top-level ``max_length`` predate unified options; they
# used 1024 for SFT and the DPO option's value.
LEGACY_LENGTH = 1024
TEMPLATE_ERROR = "The selected tokenizer or chat template could not process this row."
SFT_NO_TARGET = "An SFT row has no trainable answer tokens after truncation."
DPO_PROMPT_TOO_LONG = "A DPO prompt fills the context before its answers."
DPO_NO_DISTINCT_TARGET = "A DPO answer pair has no distinct targets after truncation."


def _checked_length(value: Any) -> int:
    if type(value) is not int or not MIN_LENGTH <= value <= MAX_LENGTH:
        raise TrainingInputError(
            f"Tokenizer preview max_length must be {MIN_LENGTH} to {MAX_LENGTH}."
        )
    return value


def preview_length(job: Dict[str, Any]) -> int:
    """The sequence limit training will apply to these rows."""
    if job.get("max_length") is not None:
        return _checked_length(job["max_length"])
    options = job.get("dpo_options") if job["recipe"] == "dpo" else None
    if options is not None and not isinstance(options, dict):
        raise TrainingInputError("DPO options must be an object.")
    return _checked_length((options or {}).get("max_length", LEGACY_LENGTH))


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


def _tokenizer_directory(job) -> Tuple[Path, Optional[str]]:
    """Local directory holding the tokenizer files, and the pinned revision."""
    source = job.get("model_source")
    if source == "modelscope":
        raise TrainingInputError(
            "Tokenizer preview requires a local model or a pinned Hugging Face revision."
        )
    reference = model_reference(job.get("model_id"), source)
    if reference.startswith("/"):
        return Path(reference), None
    revision = job.get("model_revision")
    if not isinstance(revision, str) or not REVISION.fullmatch(revision):
        raise TrainingInputError(
            "Tokenizer preview requires a full Hugging Face commit hash."
        )
    from huggingface_hub import snapshot_download

    try:
        path = snapshot_download(
            repo_id=reference,
            revision=revision,
            allow_patterns=list(TOKENIZER_PATTERNS),
        )
    except Exception as error:
        raise TrainingInputError(
            "Could not load the selected model's tokenizer."
        ) from error
    return Path(path), revision


def load_template(job, max_length: int):
    """Build the ms-swift training template for the job's tokenizer."""
    from safe_loading import force_safe_model_loading

    directory, revision = _tokenizer_directory(job)
    os.environ.setdefault("USE_HF", "1")
    from swift.model import ModelLoader, get_processor
    from swift.template import get_template

    force_safe_model_loading(ModelLoader)
    try:
        processor = get_processor(str(directory), download_model=False, use_hf=True)
        template = get_template(
            processor,
            max_length=max_length,
            truncation_strategy="right",
            loss_scale="last_round",
        )
    except (OSError, ValueError, KeyError, AttributeError) as error:
        raise TrainingInputError(
            "Could not load the selected model's tokenizer."
        ) from error
    template.set_mode("rlhf" if job["recipe"] == "dpo" else "train")
    return template, revision


def _encode(template, record, max_length: int):
    """Encode once without and once with the training sequence limit."""
    template.max_length = None
    full = template.encode(record)
    template.max_length = max_length
    return full, template.encode(record)


def _targets(input_ids: List[int], labels: List[int]) -> List[int]:
    return [token for token, label in zip(input_ids, labels) if label != -100]


def _prompt_tokens(labels: List[int]) -> int:
    return next(
        (index for index, label in enumerate(labels) if label != -100), len(labels)
    )


def _sequence(full, retained, prefix: str = "") -> Dict[str, int]:
    return {
        "input_tokens": len(full[f"{prefix}input_ids"]),
        "retained_tokens": len(retained[f"{prefix}input_ids"]),
        "target_tokens": len(
            _targets(retained[f"{prefix}input_ids"], retained[f"{prefix}labels"])
        ),
    }


def _sft_counts(template, record, max_length):
    full, retained = _encode(template, record, max_length)
    sequence = _sequence(full, retained)
    error = None if sequence["target_tokens"] else SFT_NO_TARGET
    return _prompt_tokens(full["labels"]), {"completion": sequence}, error


def _dpo_counts(template, record, max_length):
    full, retained = _encode(template, record, max_length)
    prompt_tokens = _prompt_tokens(full["chosen_labels"])
    sequences = {
        name: _sequence(full, retained, f"{name}_") for name in ("chosen", "rejected")
    }
    chosen, rejected = (
        _targets(retained[f"{name}_input_ids"], retained[f"{name}_labels"])
        for name in ("chosen", "rejected")
    )
    error = None
    if prompt_tokens >= max_length:
        error = DPO_PROMPT_TOO_LONG
    elif not chosen or not rejected or chosen == rejected:
        error = DPO_NO_DISTINCT_TARGET
    return prompt_tokens, sequences, error


def preview_row(row, recipe: str, template, max_length: int) -> Dict[str, Any]:
    try:
        record = format_row(row, recipe)
    except ValueError as error:
        return {"prompt_tokens": None, "sequences": {}, "error": str(error)}
    counts = _sft_counts if recipe == "sft-lora" else _dpo_counts
    try:
        prompt_tokens, sequences, error = counts(template, record, max_length)
    except Exception:
        # Template failures depend on row content; never echo it.
        return {"prompt_tokens": None, "sequences": {}, "error": TEMPLATE_ERROR}
    return {"prompt_tokens": prompt_tokens, "sequences": sequences, "error": error}


def preview(path: Path) -> Dict[str, Any]:
    job, splits = load_preview_job(path)
    recipe = job["recipe"]
    max_length = preview_length(job)
    template, revision = load_template(job, max_length)
    rows = [
        {
            "split": split,
            "row_number": number,
            **preview_row(row, recipe, template, max_length),
        }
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
    """Write ``tokenizer-preview.json``, or ``training-error.txt`` on bad input."""
    report = output / "tokenizer-preview.json"
    error_path = output / "training-error.txt"
    report.unlink(missing_ok=True)
    error_path.unlink(missing_ok=True)
    try:
        atomic_json(report, preview(path))
    except TrainingInputError as error:
        error_path.write_text(str(error), encoding="utf-8")
        print(f"Tokenizer preview failed: {error}", file=sys.stderr)
        return 1
    return 0
