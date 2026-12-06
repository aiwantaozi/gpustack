import json

import pytest

from checkpoints import (
    MARKER,
    commit_checkpoint,
    files_complete,
    last_checkpoint,
    read_marker,
    resume_checkpoint,
)
from errors import TrainingInputError

COMMON = (
    "adapter_model.safetensors",
    "adapter_config.json",
    "trainer_state.json",
    "scheduler.pt",
)


def checkpoint(root, step, world_size=1, distributed="ddp", missing=(), commit=True):
    """Create the files Hugging Face Trainer writes for this backend."""
    path = root / f"checkpoint-{step}"
    path.mkdir(parents=True)
    names = list(COMMON)
    if world_size == 1:
        names.append("rng_state.pth")
    else:
        names.extend(f"rng_state_{rank}.pth" for rank in range(world_size))
    if distributed == "ddp":
        names.append("optimizer.pt")
    else:
        (path / f"global_step{step}").mkdir()
        names.extend(
            f"global_step{step}/bf16_zero_pp_rank_{rank}_mp_rank_00_optim_states.pt"
            for rank in range(world_size)
        )
    for name in names:
        if name not in missing:
            (path / name).touch()
    if commit and not missing:
        commit_checkpoint(path, step, world_size, distributed)
    return path


@pytest.mark.parametrize(
    "world_size, distributed, missing",
    [
        (1, "ddp", "rng_state.pth"),
        (2, "ddp", "rng_state_1.pth"),
        (2, "ddp", "optimizer.pt"),
        (4, "zero2", "global_step3/bf16_zero_pp_rank_3_mp_rank_00_optim_states.pt"),
        (2, "zero3", "rng_state_0.pth"),
        (1, "ddp", "adapter_model.safetensors"),
        (1, "ddp", "trainer_state.json"),
    ],
)
def test_backend_specific_completeness(tmp_path, world_size, distributed, missing):
    path = checkpoint(tmp_path, 3, world_size, distributed, commit=False)
    assert files_complete(path, world_size, distributed)
    (path / missing).unlink()
    assert not files_complete(path, world_size, distributed)
    with pytest.raises(RuntimeError, match="incomplete checkpoint at step 3"):
        commit_checkpoint(path, 3, world_size, distributed)
    assert not (path / MARKER).exists()


def test_ddp_rng_names_depend_on_world_size(tmp_path):
    single = checkpoint(tmp_path, 1, 1, commit=False)
    assert not files_complete(single, 2, "ddp")


def test_commit_records_world_size_and_backend(tmp_path):
    path = checkpoint(tmp_path, 5, 2, "zero3")
    assert read_marker(path) == {"step": 5, "world_size": 2, "distributed": "zero3"}


def test_last_checkpoint_skips_unmarked_incomplete_and_foreign(tmp_path):
    checkpoint(tmp_path, 10)
    checkpoint(tmp_path, 30, commit=False)
    checkpoint(tmp_path, 40, missing=("scheduler.pt",))
    marked = checkpoint(tmp_path, 20)
    (tmp_path / "checkpoint-50").mkdir()
    (tmp_path / "checkpoint-50" / MARKER).write_text("not json")
    (tmp_path / "checkpoint-x").mkdir()
    assert last_checkpoint(tmp_path) == marked
    # A marked checkpoint whose files were later removed is not resumable.
    (marked / "optimizer.pt").unlink()
    assert last_checkpoint(tmp_path) == tmp_path / "checkpoint-10"


def test_missing_root_has_no_checkpoint(tmp_path):
    assert last_checkpoint(tmp_path / "absent") is None


def test_resume_selection(tmp_path):
    assert resume_checkpoint(tmp_path, 1, 1, "ddp") is None
    checkpoint(tmp_path, 4, 2, "zero2")
    assert (
        resume_checkpoint(tmp_path, 2, 2, "zero2", "checkpoints/checkpoint-4")
        == tmp_path / "checkpoint-4"
    )


def test_retry_continues_from_the_recorded_checkpoint_and_drops_later_ones(
    tmp_path,
):
    for step in (140, 920):
        checkpoint(tmp_path, step)
    (tmp_path / "last-checkpoint").symlink_to("checkpoint-920")
    selected = resume_checkpoint(tmp_path, 2, 1, "ddp", "checkpoints/checkpoint-140")
    assert selected == tmp_path / "checkpoint-140"
    assert not (tmp_path / "checkpoint-920").exists()
    assert not (tmp_path / "last-checkpoint").is_symlink()


def test_first_attempt_ignores_a_recorded_checkpoint(tmp_path):
    checkpoint(tmp_path, 4)
    assert resume_checkpoint(tmp_path, 1, 1, "ddp", "checkpoints/checkpoint-2") == (
        tmp_path / "checkpoint-4"
    )


@pytest.mark.parametrize("recorded", ["checkpoints/checkpoint-7", "checkpoints/x"])
def test_missing_recorded_checkpoint_is_an_input_error(tmp_path, recorded):
    checkpoint(tmp_path, 4)
    with pytest.raises(TrainingInputError, match="recorded for this job"):
        resume_checkpoint(tmp_path, 2, 1, "ddp", recorded)
    assert (tmp_path / "checkpoint-4").exists()


def test_retry_without_recorded_checkpoint_starts_over(tmp_path):
    # An OOM retry before the first accepted save: leftovers are not resumed.
    checkpoint(tmp_path, 3)
    (tmp_path / "last-checkpoint").symlink_to("checkpoint-3")
    (tmp_path / "logging.jsonl").write_text("{}\n")
    assert resume_checkpoint(tmp_path, 2, 1, "ddp") is None
    assert not (tmp_path / "checkpoint-3").exists()
    assert not (tmp_path / "last-checkpoint").is_symlink()
    assert (tmp_path / "logging.jsonl").exists()
    assert resume_checkpoint(tmp_path / "absent", 2, 1, "ddp") is None


def test_gpu_count_change_is_an_input_error(tmp_path):
    checkpoint(tmp_path, 4, 2, "ddp")
    with pytest.raises(TrainingInputError) as raised:
        resume_checkpoint(tmp_path, 2, 4, "ddp", "checkpoints/checkpoint-4")
    assert raised.value.category == "input"
    assert "trained on 2 GPU(s)" in str(raised.value)
    assert "this attempt has 4" in str(raised.value)


def test_backend_change_is_an_input_error(tmp_path):
    checkpoint(tmp_path, 4, 2, "zero2")
    with pytest.raises(TrainingInputError, match="used zero2.*uses zero3"):
        resume_checkpoint(tmp_path, 2, 2, "zero3", "checkpoints/checkpoint-4")


def test_marker_is_valid_json(tmp_path):
    path = checkpoint(tmp_path, 1)
    assert json.loads((path / MARKER).read_text())["step"] == 1
