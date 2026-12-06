"""Checkpoint completeness, commit markers and resume selection.

ms-swift (Hugging Face ``Trainer``) writes ``checkpoint-N`` under
``--output_dir``. A checkpoint becomes eligible for continuation only after
every rank has finished writing it and rank 0 has verified the files and
written ``.complete``. The marker records the process count and distributed
backend because neither DDP RNG files nor DeepSpeed shards can be resumed by a
different number of processes.
"""

import json
import os
import re
import shutil
import tempfile
from pathlib import Path
from typing import Any, Dict, Optional

from errors import TrainingInputError

CHECKPOINT_NAME = re.compile(r"checkpoint-([1-9][0-9]*)")
MARKER = ".complete"
ADAPTER_FILES = ("adapter_model.safetensors", "adapter_config.json")
COMMON_FILES = ADAPTER_FILES + ("trainer_state.json", "scheduler.pt")


def atomic_json(path: Path, payload: Any) -> None:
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


def checkpoint_step(path: Path) -> Optional[int]:
    match = CHECKPOINT_NAME.fullmatch(path.name)
    return int(match.group(1)) if match else None


def files_complete(path: Path, world_size: int, distributed: str) -> bool:
    """Check the files every rank must have written for this backend.

    Hugging Face saves ``rng_state.pth`` for one process and
    ``rng_state_{rank}.pth`` per process otherwise. DDP keeps the optimizer in
    ``optimizer.pt``; DeepSpeed ZeRO writes ``global_step*/`` with one
    optimizer shard per rank.
    """
    if checkpoint_step(path) is None or not path.is_dir():
        return False
    if not all((path / name).is_file() for name in COMMON_FILES):
        return False
    if world_size == 1:
        rng = ["rng_state.pth"]
    else:
        rng = [f"rng_state_{rank}.pth" for rank in range(world_size)]
    if not all((path / name).is_file() for name in rng):
        return False
    if distributed == "ddp":
        return (path / "optimizer.pt").is_file()
    shards = [
        item
        for directory in path.glob("global_step*")
        if directory.is_dir()
        for item in directory.glob("*optim_states.pt")
    ]
    return len(shards) >= world_size


def read_marker(path: Path) -> Optional[Dict[str, Any]]:
    try:
        marker = json.loads((path / MARKER).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if (
        not isinstance(marker, dict)
        or type(marker.get("world_size")) is not int
        or marker.get("distributed") not in ("ddp", "zero2", "zero3")
    ):
        return None
    return marker


def commit_checkpoint(path: Path, step: int, world_size: int, distributed: str):
    """Verify a freshly saved checkpoint and mark it eligible for resume."""
    if not files_complete(path, world_size, distributed):
        raise RuntimeError(f"Trainer produced an incomplete checkpoint at step {step}.")
    atomic_json(
        path / MARKER,
        {"step": step, "world_size": world_size, "distributed": distributed},
    )


def checkpoint_complete(path: Path) -> bool:
    marker = read_marker(path)
    return marker is not None and files_complete(
        path, marker["world_size"], marker["distributed"]
    )


def last_checkpoint(root: Path) -> Optional[Path]:
    if not root.is_dir():
        return None
    candidates = [item for item in root.iterdir() if checkpoint_complete(item)]
    return max(candidates, key=checkpoint_step, default=None)


def _recorded_checkpoint(root: Path, recorded: str) -> Path:
    """Return the server-recorded checkpoint and drop later ones.

    A reclaimed attempt's container can keep training after the server stopped
    accepting its reports, leaving newer checkpoints whose metrics were never
    recorded. The job continues from the last checkpoint the server accepted;
    later directories are removed so a new save never lands in a stale one.
    """
    step = checkpoint_step(Path(recorded))
    checkpoint = root / f"checkpoint-{step}" if step is not None else None
    if checkpoint is None or not checkpoint_complete(checkpoint):
        raise TrainingInputError(
            "The checkpoint recorded for this job is missing or incomplete."
        )
    for item in root.iterdir():
        later = checkpoint_step(item)
        if later is not None and later > step and not item.is_symlink():
            shutil.rmtree(item, ignore_errors=True)
    latest = root / "last-checkpoint"
    if latest.is_symlink() and not latest.exists():
        latest.unlink()
    return checkpoint


def _discard_checkpoints(root: Path) -> None:
    if not root.is_dir():
        return
    for item in root.iterdir():
        if item.is_symlink():
            item.unlink()
        elif checkpoint_step(item) is not None:
            shutil.rmtree(item, ignore_errors=True)


def resume_checkpoint(
    root: Path,
    attempt: int,
    world_size: int,
    distributed: str,
    recorded: Optional[str] = None,
) -> Optional[Path]:
    """Select the checkpoint to continue, or None for a fresh start.

    Args:
        root: The executor's checkpoint directory.
        attempt: The attempt being started.
        world_size: Training processes in this attempt.
        distributed: The attempt's distributed backend.
        recorded: The checkpoint the server last accepted for the job, relative
            to the output directory; it wins over newer directories on disk.

    A later attempt without a recorded checkpoint starts over: the server only
    requeues such a job after a failure it retries automatically (an OOM before
    the first save), so directories left on disk were never accepted and are
    removed instead of resumed.

    Raises:
        TrainingInputError: the recorded checkpoint is missing, or it was
            written by a different GPU count or distributed backend.
    """
    if attempt > 1 and recorded:
        checkpoint = _recorded_checkpoint(root, recorded)
    elif attempt > 1:
        _discard_checkpoints(root)
        return None
    else:
        checkpoint = last_checkpoint(root)
    if checkpoint is None:
        return None
    marker = read_marker(checkpoint)
    if marker["world_size"] != world_size:
        raise TrainingInputError(
            f"The last checkpoint was trained on {marker['world_size']} GPU(s), "
            f"but this attempt has {world_size}. Optimizer and RNG state cannot "
            "be resumed on a different GPU count; use the original count."
        )
    if marker["distributed"] != distributed:
        raise TrainingInputError(
            f"The last checkpoint used {marker['distributed']}, but this attempt "
            f"uses {distributed}. Resume with the original distributed backend."
        )
    return checkpoint
