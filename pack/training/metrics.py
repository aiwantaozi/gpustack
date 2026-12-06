"""Append-only metric points in the format the Worker uploads.

Each line is ``{"attempt", "seq", "step", "name", "value"}``. ``seq`` starts at
1 for every attempt and strictly increases. Only one process writes at a time:
rank 0 of the executor while training runs, then the runner after it exits; a
new writer resumes from the highest ``seq`` already in the file.
"""

import json
import math
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

# Progress fields ms-swift adds to every log entry; they are not metrics.
_IGNORED = {
    "total_flos",
    "eval_num_tokens",
    "global_step/max_steps",
    "elapsed_time",
    "remaining_time",
    "memory(GiB)",
    "train_speed(s/it)",
}
# ms-swift names per-function reward metrics after the ORM class; keep the
# function names the job metrics used before the executor change.
_RENAMED_PREFIXES = {
    "rewards/ExactMatchReward/": "rewards/exact_reward/",
    "rewards/GroundedReward/": "rewards/grounded_reward/",
}


class MetricsWriter:
    def __init__(self, path: Path, attempt: int):
        self._path = path
        self._attempt = attempt
        self._seq = 0
        if path.is_file():
            with path.open("rb") as stream:
                for line in stream:
                    try:
                        record = json.loads(line)
                    except ValueError:
                        continue
                    if (
                        isinstance(record, dict)
                        and record.get("attempt") == attempt
                        and type(record.get("seq")) is int
                    ):
                        self._seq = max(self._seq, record["seq"])

    @property
    def seq(self) -> int:
        return self._seq

    def append(self, step: int, values: Mapping[str, float]) -> None:
        if not values:
            return
        lines = []
        for name, value in values.items():
            self._seq += 1
            lines.append(
                json.dumps(
                    {
                        "attempt": self._attempt,
                        "seq": self._seq,
                        "step": int(step),
                        "name": name,
                        "value": float(value),
                    }
                )
                + "\n"
            )
        with self._path.open("a", encoding="utf-8") as stream:
            stream.write("".join(lines))
            stream.flush()


def metric_name(key: str) -> str:
    if key.startswith("eval_"):
        name, prefix = key[5:], "eval/"
    else:
        name, prefix = key, "train/"
    for old, new in _RENAMED_PREFIXES.items():
        if name.startswith(old):
            name = new + name[len(old) :]
    return prefix + name


def trainer_log_metrics(logs: Optional[Mapping[str, Any]]) -> Dict[str, float]:
    """Map a Trainer ``on_log`` dict to job metric names.

    ``loss`` becomes ``train/loss``, ``eval_loss`` becomes ``eval/loss``, GRPO's
    ``reward`` and ``completions/mean_length`` become ``train/reward`` and
    ``train/completions/mean_length``, DPO's ``rewards/margins`` becomes
    ``train/rewards/margins`` and GKD's distillation loss is ``train/loss``.
    """
    values = {}
    for key, value in (logs or {}).items():
        if key in _IGNORED or isinstance(value, bool):
            continue
        if not isinstance(value, (int, float)) or not math.isfinite(value):
            continue
        values[metric_name(key)] = float(value)
    return values


def cuda_peaks(torch_module) -> Dict[str, float]:
    """Allocator high-water marks of this process's current device in GiB."""
    cuda = torch_module.cuda
    if not cuda.is_available() or not cuda.is_initialized():
        return {}
    return {
        "resource/cuda_peak_allocated_gib": cuda.max_memory_allocated() / 2**30,
        "resource/cuda_peak_reserved_gib": cuda.max_memory_reserved() / 2**30,
    }
