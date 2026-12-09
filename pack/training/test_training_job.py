import hashlib
import json

import pytest

from agentic_rl import TOOLS_JSON
from errors import TrainingInputError
from training_job import (
    assigned_gpus,
    dataset_records,
    format_row,
    input_key,
    iter_dataset_records,
    job_gpu_count,
    load_job,
    resolve_options,
    training_length,
)

SFT_ROW = {
    "messages": [
        {"role": "user", "content": "Question?"},
        {"role": "assistant", "content": "Answer."},
    ]
}
PROMPT_ROW = {"messages": [{"role": "user", "content": "2 + 2?"}], "answer": "4"}


def uuid(index):
    return f"GPU-{index:08x}-0000-0000-0000-000000000000"


def job(recipe="sft-lora", rows=None, **fields):
    document = {
        "id": 7,
        "recipe": recipe,
        "attempt": 1,
        "model_id": "Qwen/Qwen2.5-0.5B-Instruct",
        "model_source": "huggingface",
        "dataset": {"rows": rows or [SFT_ROW]},
    }
    if recipe == "opd":
        document["teacher_model_id"] = "Qwen/Qwen2.5-1.5B-Instruct"
        document["teacher_model_source"] = "huggingface"
    document.update(fields)
    return document


def write_job(tmp_path, document):
    path = tmp_path / "job.json"
    path.write_text(json.dumps(document), encoding="utf-8")
    return path


@pytest.mark.parametrize(
    "recipe, options",
    [
        ("sft-lora", {"beta": 0.1}),
        ("dpo", {"num_generations": 4}),
        ("grpo", {"max_turns": 2}),
        ("opd", {"top_p": 0.9}),
        ("sft-lora", {"unknown_flag": "--trust_remote_code"}),
    ],
)
def test_unknown_options_are_rejected(recipe, options):
    with pytest.raises(TrainingInputError, match="Unsupported training options"):
        resolve_options(job(recipe, training_options=options))


@pytest.mark.parametrize(
    "options",
    [
        {"learning_rate": "0.001"},
        {"learning_rate": 1.0},
        {"per_device_train_batch_size": 1.5},
        {"per_device_train_batch_size": 0},
        {"gradient_checkpointing": 1},
        {"distributed": "fsdp"},
        {"lr_scheduler_type": "polynomial"},
        {"target_modules": ["q_proj", "q_proj"]},
        {"target_modules": ["q_proj; rm -rf"]},
        {"max_length": 32769},
        {"num_train_epochs": float("nan")},
    ],
)
def test_invalid_option_values_are_rejected(options):
    with pytest.raises(TrainingInputError):
        resolve_options(job(training_options=options))


def test_defaults_fill_every_recipe_option():
    options = resolve_options(job("dpo", training_options={"beta": 0.2}))
    assert options["beta"] == 0.2
    assert options["loss_type"] == "sigmoid"
    assert options["distributed"] == "ddp"
    assert options["target_modules"] == "all-linear"


def test_training_options_must_be_an_object():
    with pytest.raises(TrainingInputError, match="must be an object"):
        resolve_options(job(training_options=["lr"]))


@pytest.mark.parametrize(
    "recipe, legacy, expected",
    [
        ("dpo", {"beta": 0.3, "max_length": 512, "precompute": True}, 0.3),
        ("opd", {"beta": 0.7, "top_p": 0.9, "lmbda": 0.5}, 0.7),
    ],
)
def test_legacy_options_keep_only_known_keys(recipe, legacy, expected):
    options = resolve_options(job(recipe, **{f"{recipe}_options": legacy}))
    assert options["beta"] == expected
    assert "precompute" not in options and "top_p" not in options


@pytest.mark.parametrize(
    "gpus, batch, generations, expected",
    [(1, 1, 8, 8), (2, 2, 8, 2), (4, 2, 8, 1), (3, 1, 4, 4)],
)
def test_grpo_accumulation_is_derived_only_when_absent(
    gpus, batch, generations, expected
):
    document = job(
        "grpo",
        rows=[PROMPT_ROW],
        gpu_count=gpus,
        training_options={
            "per_device_train_batch_size": batch,
            "num_generations": generations,
        },
    )
    assert resolve_options(document)["gradient_accumulation_steps"] == expected


def test_explicit_grpo_accumulation_is_used_as_given():
    document = job(
        "grpo",
        rows=[PROMPT_ROW],
        gpu_count=2,
        training_options={
            "per_device_train_batch_size": 2,
            "num_generations": 8,
            "gradient_accumulation_steps": 6,
        },
    )
    assert resolve_options(document)["gradient_accumulation_steps"] == 6


def test_grpo_rejects_groups_split_across_batches():
    document = job(
        "agentic-grpo",
        rows=[PROMPT_ROW],
        training_options={"num_generations": 8, "gradient_accumulation_steps": 3},
    )
    with pytest.raises(TrainingInputError, match="divisible by num_generations"):
        resolve_options(document)


@pytest.mark.parametrize(
    "max_steps, epochs, expected",
    [
        (None, None, {"max_steps": 5}),
        (20, None, {"max_steps": 20}),
        (None, 2.5, {"num_train_epochs": 2.5}),
    ],
)
def test_training_length_passes_exactly_one_limit(max_steps, epochs, expected):
    document = job(max_steps=max_steps, training_options={"num_train_epochs": epochs})
    assert training_length(document, resolve_options(document)) == expected


@pytest.mark.parametrize(
    "max_steps, epochs", [(10, 1.0), (0, None), (100001, None), (1.5, None)]
)
def test_training_length_rejects_conflicts_and_ranges(max_steps, epochs):
    document = job(max_steps=max_steps, training_options={"num_train_epochs": epochs})
    with pytest.raises(TrainingInputError):
        training_length(document, resolve_options(document))


@pytest.mark.parametrize(
    "fields, expected",
    [
        ({}, 1),
        ({"gpu_count": 4}, 4),
        ({"gpu_count": 2, "assigned_gpus": []}, 2),
        ({"assigned_gpu": {"uuid": uuid(1), "index": 0}}, 1),
        (
            {
                "gpu_count": 2,
                "assigned_gpus": [{"uuid": uuid(1)}, {"uuid": uuid(2)}],
            },
            2,
        ),
    ],
)
def test_gpu_count_follows_assignment(fields, expected):
    assert job_gpu_count(job(**fields)) == expected


@pytest.mark.parametrize(
    "fields, message",
    [
        ({"gpu_count": 9}, "gpu_count"),
        ({"gpu_count": "2"}, "gpu_count"),
        ({"gpu_count": 1, "assigned_gpus": [{"uuid": uuid(1)}] * 2}, "repeats"),
        ({"gpu_count": 3, "assigned_gpus": [{"uuid": uuid(1)}]}, "does not match"),
        ({"assigned_gpus": [{"index": 0}]}, "UUID"),
        ({"assigned_gpus": [{"uuid": uuid(i)} for i in range(9)]}, "1-8"),
    ],
)
def test_gpu_assignment_validation(fields, message):
    with pytest.raises(TrainingInputError, match=message):
        job_gpu_count(job(**fields))


def test_uuid_duplicates_ignore_prefix_and_case():
    devices = [{"uuid": uuid(1)}, {"uuid": uuid(1)[4:].upper()}]
    with pytest.raises(TrainingInputError, match="repeats"):
        assigned_gpus(job(gpu_count=2, assigned_gpus=devices))


def test_formats_each_recipe_for_ms_swift():
    assert format_row(SFT_ROW, "sft-lora") == {"messages": SFT_ROW["messages"]}
    dpo = format_row(
        {"messages": SFT_ROW["messages"][:1], "chosen": "Yes", "rejected": "No"},
        "dpo",
    )
    assert dpo == {
        "messages": [
            {"role": "user", "content": "Question?"},
            {"role": "assistant", "content": "Yes"},
        ],
        "rejected_response": "No",
    }
    assert format_row(PROMPT_ROW, "grpo") == {
        "messages": PROMPT_ROW["messages"],
        "solution": "4",
    }
    agentic = format_row({**PROMPT_ROW, "facts": {"sum": "4"}}, "agentic-grpo")
    assert json.loads(agentic["facts_json"]) == {"sum": "4"}
    assert agentic["tools"] == TOOLS_JSON


def test_opd_keeps_the_reply_only_for_off_policy_batches():
    assert format_row(SFT_ROW, "opd", {"lmbda": 1.0}) == {
        "messages": SFT_ROW["messages"][:1]
    }
    assert format_row(SFT_ROW, "opd", {"lmbda": 0.5}) == {
        "messages": SFT_ROW["messages"]
    }
    with pytest.raises(ValueError, match="OPD requires"):
        format_row(PROMPT_ROW, "opd", {"lmbda": 0.5})


VALID_ROWS = {
    "sft-lora": SFT_ROW,
    "dpo": {**PROMPT_ROW, "chosen": "4", "rejected": "5"},
    "grpo": PROMPT_ROW,
    "agentic-grpo": {**PROMPT_ROW, "facts": {"sum": "4"}},
}


@pytest.mark.parametrize(
    "recipe, row, message",
    [
        ("sft-lora", PROMPT_ROW, "SFT requires a user prompt"),
        ("dpo", {**SFT_ROW, "chosen": "a", "rejected": "b"}, "final user prompt"),
        ("dpo", {**PROMPT_ROW, "chosen": "a", "rejected": " a "}, "distinct"),
        ("grpo", {"messages": PROMPT_ROW["messages"]}, "nonempty answer"),
        ("agentic-grpo", {**PROMPT_ROW, "facts": {"k": "5"}}, "match a fact"),
    ],
)
def test_row_errors_name_the_row_without_its_content(recipe, row, message):
    document = job(recipe, rows=[VALID_ROWS[recipe]])
    document["dataset"]["validation_rows"] = [VALID_ROWS[recipe], row]
    with pytest.raises(TrainingInputError) as raised:
        dataset_records(document, {}, "validation_rows", "validation")
    text = str(raised.value)
    assert text.startswith("Dataset validation row 2: ")
    assert message in text
    assert "Question?" not in text and "2 + 2?" not in text


def test_agentic_records_carry_task_ids():
    rows = [{**PROMPT_ROW, "facts": {"sum": "4"}}] * 2
    records = dataset_records(job("agentic-grpo", rows=rows), {}, "rows", "train")
    assert [record["task_id"] for record in records] == ["train:0", "train:1"]


def test_load_job_validates_rows_and_returns_options(tmp_path):
    document = job("dpo", rows=[{**PROMPT_ROW, "chosen": "a", "rejected": "b"}])
    loaded, options = load_job(write_job(tmp_path, document))
    assert loaded["model_id"] == "Qwen/Qwen2.5-0.5B-Instruct"
    assert options["beta"] == 0.1
    document["dataset"]["rows"] = [{"messages": []}]
    with pytest.raises(TrainingInputError, match="Dataset train row 1"):
        load_job(write_job(tmp_path, document))


@pytest.mark.parametrize(
    "fields",
    [
        {"recipe": "ppo"},
        {"attempt": 0},
        {"model_revision": "main"},
        {"model_id": "../escape", "model_source": "huggingface"},
        {"min_gpu_memory_gib": 0},
    ],
)
def test_load_job_rejects_invalid_documents(tmp_path, fields):
    with pytest.raises(TrainingInputError):
        load_job(write_job(tmp_path, job(**fields)))


def test_input_key_ignores_gpu_count_but_not_options():
    base = job(training_options={"seed": 1})
    options = resolve_options(base)
    moved = job(gpu_count=2, training_options={"seed": 1})
    assert input_key(base, options) == input_key(moved, resolve_options(moved))
    changed = job(training_options={"seed": 2})
    assert input_key(base, options) != input_key(changed, resolve_options(changed))


def split_job(tmp_path, rows, recipe="sft-lora", name="train", **meta):
    """Write ``rows`` as a JSONL split file beside a job that names it."""
    lines = [row if isinstance(row, str) else json.dumps(row) for row in rows]
    data = ("\n".join(lines) + "\n").encode("utf-8")
    (tmp_path / f"dataset-{name}.jsonl").write_bytes(data)
    split = {
        "path": f"dataset-{name}.jsonl",
        "sha256": hashlib.sha256(data).hexdigest(),
        "size_bytes": len(data),
        "row_count": len(rows),
        **meta,
    }
    document = job(recipe)
    document["dataset"] = {
        "id": 3,
        "version": 2,
        "storage": "s3",
        "splits": {name: split},
    }
    return document


def test_split_files_are_read_and_converted(tmp_path):
    document = split_job(tmp_path, [SFT_ROW, "", SFT_ROW])
    validation = split_job(tmp_path, [SFT_ROW], name="validation")
    document["dataset"]["splits"]["validation"] = validation["dataset"]["splits"][
        "validation"
    ]
    loaded, options = load_job(write_job(tmp_path, document))
    train = list(iter_dataset_records(loaded, options, "train"))
    assert train == [{"messages": SFT_ROW["messages"]}] * 2
    assert len(list(iter_dataset_records(loaded, options, "validation"))) == 1
    # The resolved location stays out of the input identity.
    moved = tmp_path / "attempt-2"
    moved.mkdir()
    for name in ("dataset-train.jsonl", "dataset-validation.jsonl"):
        (moved / name).write_bytes((tmp_path / name).read_bytes())
    again, _ = load_job(write_job(moved, document))
    assert input_key(loaded, options) == input_key(again, options)


def test_split_file_checksum_is_verified(tmp_path):
    document = split_job(tmp_path, [SFT_ROW])
    (tmp_path / "dataset-train.jsonl").write_text(
        json.dumps({**SFT_ROW, "x": 1}) + "\n"
    )
    with pytest.raises(TrainingInputError, match="checksum"):
        load_job(write_job(tmp_path, document))


def test_split_file_change_after_validation_is_detected(tmp_path):
    loaded, options = load_job(write_job(tmp_path, split_job(tmp_path, [SFT_ROW])))
    (tmp_path / "dataset-train.jsonl").write_text(json.dumps(SFT_ROW) + "\n\n")
    with pytest.raises(TrainingInputError, match="checksum"):
        list(iter_dataset_records(loaded, options, "train"))


@pytest.mark.parametrize(
    "value", ["../dataset-train.jsonl", "/etc/passwd", "", "sub/../../x", None]
)
def test_split_path_must_stay_inside_the_job_directory(tmp_path, value):
    inner = tmp_path / "inputs"
    inner.mkdir()
    document = split_job(tmp_path, [SFT_ROW])
    document["dataset"]["splits"]["train"]["path"] = value
    with pytest.raises(TrainingInputError, match="inside the job directory"):
        load_job(write_job(inner, document))


def test_split_symlink_out_of_the_job_directory_is_rejected(tmp_path):
    inner = tmp_path / "inputs"
    inner.mkdir()
    document = split_job(tmp_path, [SFT_ROW])
    (inner / "dataset-train.jsonl").symlink_to(tmp_path / "dataset-train.jsonl")
    with pytest.raises(TrainingInputError, match="inside the job directory"):
        load_job(write_job(inner, document))


@pytest.mark.parametrize(
    "line, message",
    [
        ('{"messages": "SECRET-LINE"', "line 2 is not valid JSON"),
        (
            json.dumps({"messages": [{"role": "user", "content": "SECRET-LINE"}]}),
            "line 2: SFT requires a user prompt",
        ),
    ],
)
def test_bad_split_lines_name_the_line_without_content(tmp_path, line, message):
    document = split_job(tmp_path, [SFT_ROW, line])
    with pytest.raises(TrainingInputError) as raised:
        load_job(write_job(tmp_path, document))
    assert f"Dataset train {message}" in str(raised.value)
    assert "SECRET-LINE" not in str(raised.value)


@pytest.mark.parametrize(
    "dataset, message",
    [
        ({"splits": {"validation": {}}}, "no train split"),
        ({"splits": []}, "no train split"),
        ({}, "dataset is empty"),
    ],
)
def test_dataset_needs_splits_or_rows(tmp_path, dataset, message):
    document = job()
    document["dataset"] = dataset
    with pytest.raises(TrainingInputError, match=message):
        load_job(write_job(tmp_path, document))


def test_empty_split_file_is_an_empty_dataset(tmp_path):
    document = split_job(tmp_path, [""])
    with pytest.raises(TrainingInputError, match="dataset is empty"):
        load_job(write_job(tmp_path, document))


def test_evaluation_split_is_never_read(tmp_path):
    document = split_job(tmp_path, [SFT_ROW])
    document["dataset"]["splits"]["evaluation"] = {"path": "../held-out.jsonl"}
    loaded, options = load_job(write_job(tmp_path, document))
    assert len(list(iter_dataset_records(loaded, options, "train"))) == 1


def test_agentic_split_records_carry_row_task_ids(tmp_path):
    row = {**PROMPT_ROW, "facts": {"sum": "4"}}
    loaded, options = load_job(
        write_job(tmp_path, split_job(tmp_path, [row, "", row], "agentic-grpo"))
    )
    records = iter_dataset_records(loaded, options, "train")
    assert [record["task_id"] for record in records] == ["train:0", "train:1"]
