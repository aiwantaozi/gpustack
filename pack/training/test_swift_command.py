import sys
from pathlib import Path

import pytest

from swift_command import PLUGIN, LaunchPaths, swift_command, swift_environment
from training_job import resolve_options

OUTPUT = Path("/jobs/7/output")


def job(recipe, **fields):
    document = {
        "id": 7,
        "recipe": recipe,
        "attempt": 2,
        "model_id": "Qwen/Qwen2.5-0.5B-Instruct",
        "dataset": {"rows": []},
    }
    document.update(fields)
    return document


def paths(**fields):
    values = {
        "output": OUTPUT,
        "train_dataset": Path("/scratch/data/train.jsonl"),
        "validation_dataset": None,
        "model": Path("/cache/snapshots/abc"),
    }
    values.update(fields)
    return LaunchPaths(**values)


def render(recipe, options=None, bf16=True, launch=None, **fields):
    document = job(recipe, training_options=options or {}, **fields)
    return swift_command(document, resolve_options(document), launch or paths(), bf16)


def flags(argv):
    """Map ``--name value [value...]`` pairs after the subcommand."""
    values, name = {}, None
    for item in argv[5:]:
        if item.startswith("--"):
            name = item[2:]
            values[name] = []
        else:
            values[name].append(item)
    return {key: " ".join(value) for key, value in values.items()}


SUBCOMMANDS = {
    "sft-lora": "sft",
    "dpo": "rlhf",
    "grpo": "rlhf",
    "agentic-grpo": "rlhf",
    "opd": "rlhf",
}


@pytest.mark.parametrize("recipe", list(SUBCOMMANDS))
def test_every_recipe_has_the_safety_and_plugin_flags(recipe):
    launch = paths(teacher_model=Path("/cache/teacher"))
    argv = render(recipe, launch=launch)
    assert argv[:5] == [sys.executable, "-u", "-m", "swift.cli.main"] + [
        SUBCOMMANDS[recipe]
    ]
    values = flags(argv)
    assert values["tuner_type"] == "lora"
    assert values["add_version"] == "false"
    assert values["check_model"] == "false"
    assert values["external_plugins"] == str(PLUGIN)
    assert Path(values["external_plugins"]).name == "swift_plugin.py"
    assert values["callbacks"] == "gpustack_runner"
    assert values["output_dir"] == str(OUTPUT / "checkpoints")
    assert values["model"] == "/cache/snapshots/abc"
    assert values["torch_dtype"] == "bfloat16"
    assert values["report_to"] == "none"
    assert "deepspeed" not in values and "resume_from_checkpoint" not in values
    assert "trust_remote_code" not in " ".join(argv)


@pytest.mark.parametrize(
    "recipe, expected, absent",
    [
        (
            "sft-lora",
            {"loss_scale": "last_round", "truncation_strategy": "right"},
            {"rlhf_type"},
        ),
        (
            "dpo",
            {
                "rlhf_type": "dpo",
                "beta": "0.1",
                "loss_type": "sigmoid",
                "truncation_strategy": "right",
            },
            {"reward_funcs"},
        ),
        (
            "grpo",
            {
                "rlhf_type": "grpo",
                "reward_funcs": "gpustack_exact",
                "num_generations": "8",
                "per_device_eval_batch_size": "8",
                "use_vllm": "false",
                "beta": "0.04",
            },
            {"vllm_mode", "vllm_gpu_memory_utilization", "multi_turn_scheduler"},
        ),
        (
            "agentic-grpo",
            {
                "rlhf_type": "grpo",
                "reward_funcs": "gpustack_grounded",
                "multi_turn_scheduler": "gpustack_fact_lookup",
                "max_turns": "4",
            },
            {"vllm_mode"},
        ),
        (
            "opd",
            {
                "rlhf_type": "gkd",
                "teacher_model": "/cache/teacher",
                "lmbda": "1.0",
                "beta": "0.5",
                "use_vllm": "false",
            },
            {"seq_kd", "top_p", "reward_funcs"},
        ),
    ],
)
def test_recipe_arguments(recipe, expected, absent):
    values = flags(render(recipe, launch=paths(teacher_model=Path("/cache/teacher"))))
    for key, value in expected.items():
        assert values[key] == value, key
    assert not absent & set(values)


VLLM_FLAGS = {"vllm_mode", "vllm_gpu_memory_utilization"}


@pytest.mark.parametrize("recipe", ["grpo", "agentic-grpo"])
def test_vllm_rollout_flags(recipe):
    values = flags(
        render(recipe, {"use_vllm": True, "vllm_gpu_memory_utilization": 0.3})
    )
    assert values["use_vllm"] == "true"
    assert values["vllm_mode"] == "colocate"
    assert values["vllm_gpu_memory_utilization"] == "0.3"
    # The engine keeps ms-swift's defaults: the model's own context length
    # and no sleep mode.
    assert not {"vllm_max_model_len", "sleep_level", "vllm_enable_lora"} & set(values)


@pytest.mark.parametrize("recipe", ["grpo", "agentic-grpo"])
def test_transformers_rollout_has_no_vllm_flags(recipe):
    values = flags(render(recipe, {"vllm_gpu_memory_utilization": 0.3}))
    assert values["use_vllm"] == "false"
    assert not VLLM_FLAGS & set(values)


def test_opd_never_uses_vllm():
    values = flags(render("opd", launch=paths(teacher_model=Path("/cache/t"))))
    assert values["use_vllm"] == "false"
    assert not VLLM_FLAGS & set(values)


@pytest.mark.parametrize(
    "max_steps, options, present, missing",
    [
        (None, {}, ("max_steps", "5"), "num_train_epochs"),
        (40, {}, ("max_steps", "40"), "num_train_epochs"),
        (None, {"num_train_epochs": 2.0}, ("num_train_epochs", "2.0"), "max_steps"),
    ],
)
def test_epochs_or_steps(max_steps, options, present, missing):
    values = flags(render("sft-lora", options, max_steps=max_steps))
    assert values[present[0]] == present[1]
    assert missing not in values


@pytest.mark.parametrize("backend", ["zero2", "zero3"])
def test_deepspeed_backends(backend):
    values = flags(render("dpo", {"distributed": backend}))
    assert values["deepspeed"] == backend


def test_options_resume_and_validation():
    launch = paths(
        validation_dataset=Path("/scratch/data/validation.jsonl"),
        resume=OUTPUT / "checkpoints/checkpoint-10",
    )
    values = flags(
        render(
            "sft-lora",
            {
                "lr_scheduler_type": "constant",
                "target_modules": ["q_proj", "v_proj"],
                "save_steps": 10,
            },
            bf16=False,
            launch=launch,
        )
    )
    assert values["lr_scheduler_type"] == "constant_with_warmup"
    assert values["target_modules"] == "q_proj v_proj"
    assert values["torch_dtype"] == "float32"
    assert values["resume_from_checkpoint"] == str(OUTPUT / "checkpoints/checkpoint-10")
    assert values["val_dataset"] == "/scratch/data/validation.jsonl"
    assert values["eval_strategy"] == "steps"
    assert values["eval_steps"] == "10"
    assert flags(render("sft-lora"))["eval_strategy"] == "no"
    assert "val_dataset" not in flags(render("sft-lora"))


@pytest.mark.parametrize(
    "fields, expected",
    [
        ({}, "1"),
        ({"gpu_count": 2, "assigned_gpus": [{"uuid": "a"}, {"uuid": "b"}]}, "2"),
        ({"gpu_count": 8, "assigned_gpus": [{"uuid": str(i)} for i in range(8)]}, "8"),
    ],
)
def test_environment(monkeypatch, tmp_path, fields, expected):
    monkeypatch.setenv("SWIFT_TRUST_REMOTE_PLUGINS", "true")
    monkeypatch.setenv("PAI_TRAINING_JOB_ID", "x")
    monkeypatch.setenv("NPROC_PER_NODE", "3")
    document = job("sft-lora", **fields)
    stop = tmp_path / "stop"
    env = swift_environment(
        document, resolve_options(document), OUTPUT, tmp_path, stop, 12.5
    )
    assert env["NPROC_PER_NODE"] == expected
    assert env["HF_HUB_DISABLE_TELEMETRY"] == "1"
    assert env["VLLM_NO_USAGE_STATS"] == env["DO_NOT_TRACK"] == "1"
    assert env["HF_HUB_OFFLINE"] == "1"
    for key in (
        "HF_DATASETS_CACHE",
        "TRITON_CACHE_DIR",
        "TORCHINDUCTOR_CACHE_DIR",
        "TORCH_EXTENSIONS_DIR",
        "XDG_CACHE_HOME",
    ):
        assert Path(env[key]).is_relative_to(tmp_path)
    assert "SWIFT_TRUST_REMOTE_PLUGINS" not in env
    assert "PAI_TRAINING_JOB_ID" not in env
    assert env["GPUSTACK_TRAINING_OUTPUT"] == str(OUTPUT)
    assert env["GPUSTACK_TRAINING_ATTEMPT"] == "2"
    assert env["GPUSTACK_TRAINING_STOP_FILE"] == str(stop)
    assert env["GPUSTACK_TRAINING_DISTRIBUTED"] == "ddp"
    assert env["GPUSTACK_TRAINING_PROBE_STARTED_AT"] == "12.5"


@pytest.mark.parametrize("preset", [None, "worker"])
def test_environment_names_a_user_for_a_uid_without_passwd_entry(
    monkeypatch, tmp_path, preset
):
    for name in ("USER", "LOGNAME"):
        if preset is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, preset)
    document = job("sft-lora")
    env = swift_environment(
        document, resolve_options(document), OUTPUT, tmp_path, tmp_path / "s", None
    )
    expected = preset or "gpustack-training"
    assert env["USER"] == env["LOGNAME"] == expected


def test_environment_without_probe_drops_stale_start(monkeypatch, tmp_path):
    monkeypatch.setenv("GPUSTACK_TRAINING_PROBE_STARTED_AT", "1")
    document = job("sft-lora")
    env = swift_environment(
        document, resolve_options(document), OUTPUT, tmp_path, tmp_path / "s", None
    )
    assert "GPUSTACK_TRAINING_PROBE_STARTED_AT" not in env
