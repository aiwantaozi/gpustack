"""Parse a GPUStack training job and convert its rows into ms-swift datasets.

The runner never forwards free-form options to ms-swift. Every executor option
is declared here with its type, range and default, mirroring the server's
``TrainingOptions`` models, so an option the runner does not understand is an
input error instead of a silently ignored or injected CLI flag.
"""

import hashlib
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Tuple

from agentic_rl import TOOLS_JSON, validated_facts
from errors import TrainingInputError

RECIPES = ("sft-lora", "dpo", "grpo", "agentic-grpo", "opd")
ONLINE_RECIPES = {"grpo", "agentic-grpo", "opd"}
MODEL_ID = re.compile(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+")
REVISION = re.compile(r"[a-f0-9]{40}")
MODEL_SOURCES = {"huggingface", "modelscope", "local_path"}
DEFAULT_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
DEFAULT_MAX_STEPS = 5
MAX_GPUS = 8
TARGET_MODULE = re.compile(r"^[A-Za-z0-9_.]+$")
SHA256 = re.compile(r"[a-f0-9]{64}")
HASH_CHUNK_BYTES = 1024 * 1024
# Training splits and the inline row lists that carry them in older payloads.
INLINE_SPLIT_KEYS = {"train": "rows", "validation": "validation_rows"}
# Resolved split files, kept beside the parsed job and outside ``dataset`` so
# the input identity does not depend on the attempt's input directory.
SPLIT_FILES_KEY = "_dataset_split_files"


@dataclass(frozen=True)
class Option:
    """One whitelisted executor option."""

    kind: type
    default: Any
    low: Optional[float] = None
    high: Optional[float] = None
    choices: Tuple[str, ...] = ()
    nullable: bool = False


COMMON_OPTIONS: Dict[str, Option] = {
    "num_train_epochs": Option(float, None, 0.01, 100, nullable=True),
    "learning_rate": Option(float, 1e-4, 1e-7, 0.01),
    "per_device_train_batch_size": Option(int, 1, 1, 64),
    "gradient_accumulation_steps": Option(int, 1, 1, 256),
    "max_length": Option(int, 2048, 64, 32768),
    "lora_rank": Option(int, 8, 1, 256),
    "lora_alpha": Option(int, 32, 1, 512),
    "lora_dropout": Option(float, 0.05, 0, 0.5),
    "target_modules": Option(list, "all-linear"),
    "gradient_checkpointing": Option(bool, True),
    "distributed": Option(str, "ddp", choices=("ddp", "zero2", "zero3")),
    "save_steps": Option(int, 50, 1, 100000),
    "eval_steps": Option(int, None, 1, 100000, nullable=True),
    "seed": Option(int, 42, 0, 2**31 - 1),
    "warmup_ratio": Option(float, 0.05, 0, 0.5),
    "lr_scheduler_type": Option(
        str, "cosine", choices=("cosine", "linear", "constant")
    ),
}
GRPO_OPTIONS: Dict[str, Option] = {
    "learning_rate": Option(float, 1e-5, 1e-7, 0.01),
    "num_generations": Option(int, 8, 2, 64),
    "max_completion_length": Option(int, 512, 16, 8192),
    "temperature": Option(float, 1.0, 0.1, 2),
    "top_p": Option(float, 1.0, 0.05, 1),
    "beta": Option(float, 0.04, 0, 1),
    "use_vllm": Option(bool, False),
    "vllm_gpu_memory_utilization": Option(float, 0.4, 0.1, 0.9),
}
RECIPE_OPTIONS: Dict[str, Dict[str, Option]] = {
    "sft-lora": COMMON_OPTIONS,
    "dpo": {
        **COMMON_OPTIONS,
        "beta": Option(float, 0.1, 0.0001, 1),
        "loss_type": Option(str, "sigmoid", choices=("sigmoid", "ipo", "hinge")),
    },
    "grpo": {**COMMON_OPTIONS, **GRPO_OPTIONS},
    "agentic-grpo": {
        **COMMON_OPTIONS,
        **GRPO_OPTIONS,
        "max_turns": Option(int, 4, 1, 16),
    },
    "opd": {
        **COMMON_OPTIONS,
        "learning_rate": Option(float, 1e-5, 1e-7, 0.01),
        "lmbda": Option(float, 1.0, 0, 1),
        "beta": Option(float, 0.5, 0, 1),
        "temperature": Option(float, 0.9, 0.1, 2),
        "max_completion_length": Option(int, 512, 16, 8192),
    },
}


def _checked_option(name: str, spec: Option, value: Any) -> Any:
    if value is None and spec.nullable:
        return None
    if name == "target_modules":
        return _target_modules(value)
    if spec.kind is bool:
        valid = type(value) is bool
    elif spec.kind is int:
        valid = type(value) is int
    elif spec.kind is float:
        valid = type(value) in (int, float) and value == value
    else:
        valid = isinstance(value, str) and value in spec.choices
    if valid and spec.low is not None:
        valid = spec.low <= value <= spec.high
    if not valid:
        raise TrainingInputError(f"Training option {name} has an invalid value.")
    return float(value) if spec.kind is float else value


def _target_modules(value: Any) -> Any:
    if value == "all-linear":
        return value
    if (
        not isinstance(value, list)
        or not 1 <= len(value) <= 32
        or len(set(value)) != len(value)
        or not all(
            isinstance(item, str) and TARGET_MODULE.fullmatch(item) for item in value
        )
    ):
        raise TrainingInputError(
            "target_modules must be all-linear or 1-32 distinct module names."
        )
    return list(value)


def resolve_options(job: Dict[str, Any]) -> Dict[str, Any]:
    """Validate ``training_options`` and fill recipe defaults.

    Jobs created before unified options carry ``dpo_options``/``opd_options``;
    only their keys that the recipe still understands are kept, as the server
    does when it converts them.

    Args:
        job: The parsed job document.

    Returns:
        The complete option set used to render ms-swift arguments.
    """
    recipe = job["recipe"]
    specs = RECIPE_OPTIONS[recipe]
    supplied = job.get("training_options")
    explicit = set()
    if supplied is None:
        legacy = job.get(f"{recipe}_options") if recipe in ("dpo", "opd") else None
        if legacy is not None and not isinstance(legacy, dict):
            raise TrainingInputError("Legacy recipe options must be an object.")
        supplied = {key: value for key, value in (legacy or {}).items() if key in specs}
    elif not isinstance(supplied, dict):
        raise TrainingInputError("training_options must be an object.")
    unknown = sorted(set(supplied) - set(specs))
    if unknown:
        raise TrainingInputError(
            f"Unsupported training options for {recipe}: {', '.join(unknown[:5])}."
        )
    options = {}
    for name, spec in specs.items():
        if name in supplied:
            explicit.add(name)
            options[name] = _checked_option(name, spec, supplied[name])
        else:
            options[name] = spec.default
    if recipe in ("grpo", "agentic-grpo"):
        _check_generation_groups(options, job_gpu_count(job), explicit)
    return options


def _check_generation_groups(options, gpu_count, explicit):
    group = options["per_device_train_batch_size"] * gpu_count
    generations = options["num_generations"]
    if "gradient_accumulation_steps" not in explicit:
        # Match the server: the smallest accumulation forming whole groups.
        from math import gcd

        options["gradient_accumulation_steps"] = generations // gcd(group, generations)
    if (group * options["gradient_accumulation_steps"]) % generations:
        raise TrainingInputError(
            "per_device_train_batch_size * gradient_accumulation_steps * GPU count "
            "must be divisible by num_generations."
        )


def training_length(job: Dict[str, Any], options: Dict[str, Any]) -> Dict[str, Any]:
    """Return exactly one of ``max_steps`` or ``num_train_epochs``."""
    steps = job.get("max_steps")
    epochs = options.get("num_train_epochs")
    if steps is not None and (type(steps) is not int or not 1 <= steps <= 100000):
        raise TrainingInputError("max_steps must be an integer from 1 to 100000.")
    if steps is not None and epochs is not None:
        raise TrainingInputError("Set either max_steps or num_train_epochs, not both.")
    if epochs is not None:
        return {"num_train_epochs": epochs}
    return {"max_steps": steps or DEFAULT_MAX_STEPS}


def assigned_gpus(job: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Return the GPU assignment list, converting the single legacy field."""
    devices = job.get("assigned_gpus")
    if not devices and job.get("assigned_gpu") is not None:
        devices = [job["assigned_gpu"]]
    if not devices:
        return []
    if not isinstance(devices, list) or len(devices) > MAX_GPUS:
        raise TrainingInputError("The GPU assignment must be a list of 1-8 devices.")
    for device in devices:
        if not isinstance(device, dict) or not isinstance(device.get("uuid"), str):
            raise TrainingInputError("Each assigned GPU requires a device UUID.")
        if not normalized_uuid(device["uuid"]):
            raise TrainingInputError("Each assigned GPU requires a device UUID.")
    if len({normalized_uuid(device["uuid"]) for device in devices}) != len(devices):
        raise TrainingInputError("The GPU assignment repeats a device.")
    return devices


def normalized_uuid(value: str) -> str:
    return str(value or "").strip().lower().removeprefix("gpu-")


def job_gpu_count(job: Dict[str, Any]) -> int:
    """Number of processes to launch: the assignment size, or one."""
    devices = assigned_gpus(job)
    count = job.get("gpu_count", 1) if job.get("gpu_count") is not None else 1
    if type(count) is not int or not 1 <= count <= MAX_GPUS:
        raise TrainingInputError("gpu_count must be an integer from 1 to 8.")
    if devices and len(devices) != count:
        raise TrainingInputError("The GPU assignment does not match gpu_count.")
    return len(devices) or count


def messages_from(row: Any) -> List[Dict[str, str]]:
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


def _conversation(row, recipe: str) -> List[Dict[str, str]]:
    messages = messages_from(row)
    if messages[-1]["role"] != "assistant" or not any(
        msg["role"] == "user" for msg in messages[:-1]
    ):
        # The tokenizer preview reports these messages verbatim.
        raise ValueError(
            f"{recipe} requires a user prompt and a final assistant reply."
        )
    return messages


def _prompt(row) -> List[Dict[str, str]]:
    messages = messages_from(row)
    if messages[-1]["role"] == "assistant":
        messages = messages[:-1]
    if not messages or messages[-1]["role"] != "user":
        raise ValueError("Online training requires a final user prompt.")
    return messages


def _reference(row) -> str:
    answer = row.get("answer")
    if not isinstance(answer, str) or not answer.strip():
        raise ValueError("GRPO requires a nonempty answer for each prompt.")
    return answer


def format_sft(row):
    # ms-swift trains the final assistant turn only (``--loss_scale last_round``).
    return {"messages": _conversation(row, "SFT")}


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
    # ms-swift's preference format: the chosen reply ends ``messages`` and
    # ``rejected_response`` replaces it to form the rejected conversation.
    return {
        "messages": messages + [{"role": "assistant", "content": chosen}],
        "rejected_response": rejected,
    }


def format_grpo(row):
    # GRPO passes extra columns to reward functions as keyword arguments.
    # ``solution`` is the column ms-swift keeps through its auto column mapping;
    # ``answer`` would be renamed into an assistant response.
    return {"messages": _prompt(row), "solution": _reference(row)}


def format_agentic(row):
    record = format_grpo(row)
    record["facts_json"] = json.dumps(
        validated_facts(row.get("facts"), record["solution"]), ensure_ascii=False
    )
    record["tools"] = TOOLS_JSON
    return record


def format_opd(row, lmbda: float):
    if lmbda >= 1:
        return {"messages": _prompt(row)}
    # Off-policy GKD batches train on the dataset reply, so it must exist.
    return {"messages": _conversation(row, "OPD")}


def format_row(row, recipe: str, options: Optional[Dict[str, Any]] = None):
    """Convert one GPUStack dataset row into an ms-swift JSONL record."""
    if recipe == "sft-lora":
        return format_sft(row)
    if recipe == "dpo":
        return format_dpo(row)
    if recipe == "grpo":
        return format_grpo(row)
    if recipe == "agentic-grpo":
        return format_agentic(row)
    lmbda = (options or {}).get("lmbda", RECIPE_OPTIONS["opd"]["lmbda"].default)
    return format_opd(row, lmbda)


def _split_rows(job, split_key: str, split_name: str) -> Iterator[Tuple[str, Any]]:
    """Yield ``(location, row)`` for one split, from its file or inline rows.

    The location names the row (inline) or the line (file) for error messages.
    """
    files = job.get(SPLIT_FILES_KEY)
    if files is None:
        for index, row in enumerate(job["dataset"].get(split_key) or []):
            yield f"row {index + 1}", row
        return
    path = files.get(split_name)
    if path is None:
        return
    expected = job["dataset"]["splits"][split_name]["sha256"]
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for number, line in enumerate(stream, 1):
            digest.update(line)
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except ValueError:
                raise TrainingInputError(
                    f"Dataset {split_name} line {number} is not valid JSON."
                ) from None
            yield f"line {number}", row
    # The file was verified before validation; this catches a change since.
    if digest.hexdigest() != expected:
        raise TrainingInputError(
            f"Dataset {split_name} file does not match its checksum."
        )


def iter_dataset_records(
    job, options, split_name: str, split_key: Optional[str] = None
) -> Iterator[Dict[str, Any]]:
    """Convert one split row by row, naming a failing row without its content."""
    split_key = split_key or INLINE_SPLIT_KEYS[split_name]
    for index, (location, row) in enumerate(_split_rows(job, split_key, split_name)):
        try:
            record = format_row(row, job["recipe"], options)
        except ValueError as error:
            raise TrainingInputError(
                f"Dataset {split_name} {location}: {error}"
            ) from None
        if job["recipe"] == "agentic-grpo":
            record["task_id"] = f"{split_name}:{index}"
        yield record


def dataset_records(job, options, split_key, split_name):
    """Convert one split, naming the failing row without echoing its content."""
    return list(iter_dataset_records(job, options, split_name, split_key))


def write_jsonl(path: Path, records: Iterable[Dict[str, Any]]) -> int:
    """Write records one per line and return how many were written."""
    count = 0
    with path.open("w", encoding="utf-8") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
            count += 1
    return count


def _file_digest(path: Path) -> Tuple[str, int]:
    digest, size = hashlib.sha256(), 0
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(HASH_CHUNK_BYTES), b""):
            digest.update(chunk)
            size += len(chunk)
    return digest.hexdigest(), size


def _split_file(root: Path, name: str, meta: Any) -> Path:
    """Resolve and verify one split file named relative to the job file."""
    if not isinstance(meta, dict):
        raise TrainingInputError(f"Dataset split {name} must be an object.")
    digest, size, value = meta.get("sha256"), meta.get("size_bytes"), meta.get("path")
    if not isinstance(digest, str) or not SHA256.fullmatch(digest):
        raise TrainingInputError(f"Dataset split {name} needs a SHA-256 digest.")
    if size is not None and (type(size) is not int or size < 0):
        raise TrainingInputError(f"Dataset split {name} has an invalid size.")
    relative = Path(value) if isinstance(value, str) and value else None
    if relative is None or relative.is_absolute() or ".." in relative.parts:
        raise TrainingInputError(
            f"Dataset split {name} must name a file inside the job directory."
        )
    path = root / relative
    if not path.resolve().is_relative_to(root.resolve()):
        raise TrainingInputError(
            f"Dataset split {name} must name a file inside the job directory."
        )
    if path.is_symlink() or not path.is_file():
        raise TrainingInputError(f"Dataset split {name} file is missing.")
    actual, actual_size = _file_digest(path)
    if actual != digest or (size is not None and actual_size != size):
        raise TrainingInputError(f"Dataset {name} file does not match its checksum.")
    return path


def _check_split_files(job, root: Path) -> None:
    splits = job["dataset"]["splits"]
    if not isinstance(splits, dict) or "train" not in splits:
        raise TrainingInputError("The dataset version has no train split.")
    # Only training splits are read; the held-out evaluation split never is.
    job[SPLIT_FILES_KEY] = {
        name: str(_split_file(root, name, splits[name]))
        for name in INLINE_SPLIT_KEYS
        if name in splits
    }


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


def validate_model_selection(job, role, fallback=None):
    key = f"{role}_id"
    source = job.get(f"{role}_source")
    value = job.get(key) or fallback
    resolved = model_reference(value, source)
    # Keep the selected identifier in the artifact metadata. Loading uses
    # the real path inside the Worker's model mount.
    job[key] = value if source == "local_path" else resolved


def _check_dataset(job, options, root: Path) -> None:
    dataset = job.get("dataset")
    if not isinstance(dataset, dict):
        raise TrainingInputError("The job needs a dataset object.")
    if dataset.get("splits") is not None:
        _check_split_files(job, root)
    elif not isinstance(dataset.get("rows"), list) or not dataset["rows"]:
        raise TrainingInputError("The training dataset is empty.")
    else:
        validation = dataset.get("validation_rows")
        if validation is not None and not isinstance(validation, list):
            raise TrainingInputError("Dataset validation_rows must be a list.")
    # Validate every row now, streaming, so bad data fails before model loading.
    if not sum(1 for _ in iter_dataset_records(job, options, "train")):
        raise TrainingInputError("The training dataset is empty.")
    for _ in iter_dataset_records(job, options, "validation"):
        pass


def load_job(path: Path) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Read and validate ``job.json``.

    Returns:
        The job document and its resolved training options.
    """
    try:
        job = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise TrainingInputError("The training job file is not valid JSON.") from error
    if not isinstance(job, dict) or job.get("recipe") not in RECIPES:
        raise TrainingInputError("Unsupported training recipe.")
    if type(job.get("attempt")) is not int or job["attempt"] < 1:
        raise TrainingInputError("attempt must be a positive integer.")
    validate_model_selection(job, "model", DEFAULT_MODEL)
    if job["recipe"] == "opd":
        validate_model_selection(job, "teacher_model")
    for key in ("model_revision", "teacher_model_revision"):
        revision = job.get(key)
        if revision is not None and (
            not isinstance(revision, str) or not REVISION.fullmatch(revision)
        ):
            raise TrainingInputError(f"{key} must be a full Git commit hash.")
    minimum = job.get("min_gpu_memory_gib")
    if minimum is not None and (type(minimum) is not int or minimum < 1):
        raise TrainingInputError(
            "Minimum GPU memory must be a positive integer in GiB."
        )
    job_gpu_count(job)
    options = resolve_options(job)
    training_length(job, options)
    _check_dataset(job, options, path.parent)
    return job, options


def input_key(job: Dict[str, Any], options: Dict[str, Any]) -> str:
    """Identify the inputs a checkpoint was trained on.

    A new attempt may only continue checkpoints written for the same model,
    data and executor options. The GPU count is checked separately against the
    checkpoint marker so that a change gets its own explanation.
    """
    stable = {
        key: job.get(key)
        for key in (
            "id",
            "recipe",
            "model_id",
            "model_source",
            "model_revision",
            "teacher_model_id",
            "teacher_model_source",
            "teacher_model_revision",
            "max_steps",
            "dataset",
        )
    }
    stable["training_options"] = options
    return hashlib.sha256(json.dumps(stable, sort_keys=True).encode()).hexdigest()
