import json
from types import SimpleNamespace

import pytest

from metrics import MetricsWriter, cuda_peaks, metric_name, trainer_log_metrics


@pytest.mark.parametrize(
    "key, expected",
    [
        ("loss", "train/loss"),
        ("learning_rate", "train/learning_rate"),
        ("grad_norm", "train/grad_norm"),
        ("eval_loss", "eval/loss"),
        ("reward", "train/reward"),
        ("reward_std", "train/reward_std"),
        ("completions/mean_length", "train/completions/mean_length"),
        ("rewards/ExactMatchReward/mean", "train/rewards/exact_reward/mean"),
        ("rewards/GroundedReward/std", "train/rewards/grounded_reward/std"),
        ("eval_rewards/ExactMatchReward/mean", "eval/rewards/exact_reward/mean"),
        ("rewards/margins", "train/rewards/margins"),
    ],
)
def test_metric_names(key, expected):
    assert metric_name(key) == expected


def test_log_mapping_drops_progress_and_non_numeric_values():
    logs = {
        "loss": 1.5,
        "epoch": 0.5,
        "global_step/max_steps": "1/5",
        "elapsed_time": "3s",
        "memory(GiB)": 12.0,
        "train_speed(s/it)": 0.4,
        "total_flos": 1e12,
        "grad_norm": float("nan"),
        "learning_rate": float("inf"),
        "flag": True,
        "completions/mean_length": 42,
    }
    assert trainer_log_metrics(logs) == {
        "train/loss": 1.5,
        "train/epoch": 0.5,
        "train/completions/mean_length": 42.0,
    }
    assert trainer_log_metrics(None) == {}


def read(path):
    """Metric rows after the two pre-existing lines."""
    return [json.loads(line) for line in path.read_text().splitlines()[2:]]


def test_writer_sequence_increases_and_resumes_per_attempt(tmp_path):
    path = tmp_path / "metrics.jsonl"
    path.write_text(
        json.dumps({"attempt": 1, "seq": 9, "step": 3, "name": "x", "value": 1})
        + "\nnot json\n"
    )
    first = MetricsWriter(path, 2)
    first.append(1, {"train/loss": 2, "train/learning_rate": 0.1})
    first.append(2, {})
    resumed = MetricsWriter(path, 2)
    assert resumed.seq == 2
    resumed.append(2, {"train/loss": 1})
    rows = read(path)
    assert [row["seq"] for row in rows] == [1, 2, 3]
    assert rows[0] == {
        "attempt": 2,
        "seq": 1,
        "step": 1,
        "name": "train/loss",
        "value": 2.0,
    }
    assert MetricsWriter(path, 1).seq == 9


def test_cuda_peaks_in_gib():
    cuda = SimpleNamespace(
        is_available=lambda: True,
        is_initialized=lambda: True,
        max_memory_allocated=lambda: 2 * 2**30,
        max_memory_reserved=lambda: 3 * 2**30,
    )
    assert cuda_peaks(SimpleNamespace(cuda=cuda)) == {
        "resource/cuda_peak_allocated_gib": 2.0,
        "resource/cuda_peak_reserved_gib": 3.0,
    }
    cuda.is_initialized = lambda: False
    assert cuda_peaks(SimpleNamespace(cuda=cuda)) == {}
