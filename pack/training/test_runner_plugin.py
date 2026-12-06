import asyncio
import json
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest

import runner_plugin
import safe_loading
from checkpoints import MARKER, read_marker
from runner_plugin import (
    CALLBACK_NAME,
    EXACT_REWARD_NAME,
    GROUNDED_REWARD_NAME,
    SCHEDULER_NAME,
    FactLookupSchedulerLogic,
    GroundedRewardLogic,
    RunnerCallbackLogic,
    exact_reward,
    install,
)
from test_checkpoints import checkpoint


@pytest.fixture
def torch(monkeypatch):
    """A single-process, CPU-only torch: no process group, no CUDA."""
    cuda = SimpleNamespace(is_available=lambda: False, is_initialized=lambda: False)
    distributed = SimpleNamespace(is_available=lambda: False)
    module = SimpleNamespace(cuda=cuda, distributed=distributed)
    monkeypatch.setitem(sys.modules, "torch", module)
    return module


@pytest.fixture
def runner_env(monkeypatch, tmp_path, torch):
    output = tmp_path / "output"
    output.mkdir()
    monkeypatch.setenv("GPUSTACK_TRAINING_OUTPUT", str(output))
    monkeypatch.setenv("GPUSTACK_TRAINING_ATTEMPT", "3")
    monkeypatch.setenv("GPUSTACK_TRAINING_STOP_FILE", str(tmp_path / "stop"))
    monkeypatch.setenv("GPUSTACK_TRAINING_DISTRIBUTED", "ddp")
    monkeypatch.setenv("WORLD_SIZE", "1")
    monkeypatch.setenv("RANK", "0")
    monkeypatch.delenv("GPUSTACK_TRAINING_PROBE_STARTED_AT", raising=False)
    return output


def metrics(output):
    path = output / "metrics.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines()]


def control():
    return SimpleNamespace(should_save=False, should_training_stop=False)


@pytest.mark.parametrize("rank, written", [("0", True), ("1", False)])
def test_only_rank_zero_writes_metrics(runner_env, monkeypatch, rank, written):
    monkeypatch.setenv("RANK", rank)
    callback = RunnerCallbackLogic()
    state = SimpleNamespace(global_step=4)
    callback.on_log(None, state, control(), logs={"loss": 0.5, "reward": 1.0})
    rows = metrics(runner_env)
    if written:
        assert [(row["seq"], row["name"], row["step"]) for row in rows] == [
            (1, "train/loss", 4),
            (2, "train/reward", 4),
        ]
        assert all(row["attempt"] == 3 for row in rows)
    else:
        assert rows == []


def test_stop_file_saves_then_stops(runner_env, tmp_path):
    callback = RunnerCallbackLogic()
    args = SimpleNamespace(output_dir=str(runner_env / "checkpoints"))
    state = SimpleNamespace(global_step=2, max_steps=10)
    flags = callback.on_step_end(args, state, control())
    assert not flags.should_save
    (tmp_path / "stop").touch()
    flags = callback.on_step_end(args, state, control())
    assert flags.should_save and not flags.should_training_stop
    checkpoint(runner_env / "checkpoints", 2, commit=False)
    flags = callback.on_save(args, state, flags)
    assert flags.should_training_stop
    assert read_marker(runner_env / "checkpoints" / "checkpoint-2") == {
        "step": 2,
        "world_size": 1,
        "distributed": "ddp",
    }


def test_incomplete_save_is_never_marked(runner_env):
    callback = RunnerCallbackLogic()
    args = SimpleNamespace(output_dir=str(runner_env / "checkpoints"))
    checkpoint(runner_env / "checkpoints", 5, missing=("optimizer.pt",))
    with pytest.raises(RuntimeError):
        callback.on_save(args, SimpleNamespace(global_step=5, max_steps=10), control())
    assert not (runner_env / "checkpoints" / "checkpoint-5" / MARKER).exists()


def test_non_zero_rank_does_not_commit(runner_env, monkeypatch):
    monkeypatch.setenv("RANK", "1")
    callback = RunnerCallbackLogic()
    args = SimpleNamespace(output_dir=str(runner_env / "checkpoints"))
    checkpoint(runner_env / "checkpoints", 5, commit=False)
    callback.on_save(args, SimpleNamespace(global_step=5, max_steps=10), control())
    assert not (runner_env / "checkpoints" / "checkpoint-5" / MARKER).exists()


def test_probe_timing_metric_names(runner_env, monkeypatch):
    monkeypatch.setenv("GPUSTACK_TRAINING_PROBE_STARTED_AT", "100")
    clock = iter([103, 105, 106, 110, 111, 112, 113, 116])
    monkeypatch.setattr(runner_plugin.time, "monotonic", lambda: next(clock))
    callback = RunnerCallbackLogic()
    args = SimpleNamespace(output_dir=str(runner_env / "checkpoints"))
    for step in (1, 2):
        state = SimpleNamespace(global_step=step - 1, max_steps=2)
        callback.on_step_begin(args, state, control())
        state.global_step = step
        callback.on_step_end(args, state, control())
        checkpoint(runner_env / "checkpoints", step, commit=False)
        callback.on_save(args, state, control())
    assert [
        (row["step"], row["name"], row["value"]) for row in metrics(runner_env)
    ] == [
        (1, "timing/optimizer_step_seconds", 2.0),
        (1, "timing/startup_before_first_optimizer_step_seconds", 3.0),
        (1, "timing/checkpoint_save_seconds", 4.0),
        (2, "timing/optimizer_step_seconds", 1.0),
        (2, "timing/final_adapter_save_seconds", 3.0),
    ]


@pytest.mark.parametrize(
    "completion, solution, expected",
    [
        ("The answer is \\boxed{1,024}", "1024", 1.0),
        ("\\boxed{3} then \\boxed{Paris}", "paris", 1.0),
        ([{"role": "assistant", "content": " 42 "}], "42", 1.0),
        ("43", "42", 0.0),
        (None, "42", 0.0),
    ],
)
def test_exact_reward(completion, solution, expected):
    assert exact_reward([completion], [solution]) == [expected]


def test_exact_reward_requires_aligned_references():
    with pytest.raises(ValueError):
        exact_reward(["a", "b"], ["a"])


def test_grounded_reward_scores_rollout_infos(runner_env):
    reward = GroundedRewardLogic()
    infos = [
        {"rollout_id": "a", "fact_lookups": ["4"], "tool_calls": 2},
        {"rollout_id": "b", "fact_lookups": ["4"], "pending_tool_calls": True},
        None,
    ]
    state = SimpleNamespace(global_step=7)
    scores = reward(["4", "4", "4"], ["4"] * 3, infos, trainer_state=state)
    assert scores == [1.0, 0.25, 0.0]
    events = [
        json.loads(line)
        for line in (runner_env / "trajectories.jsonl").read_text().splitlines()
    ]
    assert [event["sequence"] for event in events] == [1, 2, 3]
    assert events[0]["event"] == "rollout_finished"
    assert events[0]["step"] == 7
    assert events[0]["detail"]["tool_calls"] == 2
    assert events[1]["detail"]["reason"] == "unfinished_tool_calls"


def test_grounded_reward_writes_trajectories_on_rank_zero_only(runner_env, monkeypatch):
    monkeypatch.setenv("RANK", "2")
    GroundedRewardLogic()(["4"], ["4"], [{"fact_lookups": ["4"]}])
    assert not (runner_env / "trajectories.jsonl").exists()


def tool_call(name, arguments):
    return SimpleNamespace(function=SimpleNamespace(name=name, arguments=arguments))


def choice(tool_calls=None, finish_reason="stop", content=""):
    message = SimpleNamespace(tool_calls=tool_calls, content=content)
    return SimpleNamespace(message=message, finish_reason=finish_reason)


@pytest.fixture
def scheduler(runner_env):
    instance = FactLookupSchedulerLogic()
    instance.max_turns = 3
    instance._setup()
    return instance


def test_scheduler_runs_tools_and_summarizes(scheduler, runner_env):
    request = SimpleNamespace(
        uuid="r1",
        messages=[{"role": "user", "content": "sum?"}],
        data_dict={"facts_json": json.dumps({"sum": "4"}), "task_id": "train:0"},
    )
    asyncio.run(scheduler.on_trajectory_start([request]))
    calls = [tool_call("list_fact_keys", ""), tool_call("lookup", '{"key": "sum"}')]
    response = choice(calls)
    info = asyncio.run(scheduler.on_turn_end(request, response, 1))
    assert info["rollout_infos"]["pending_tool_calls"] is True
    assert not scheduler.check_finished(request, response, 1)
    result = scheduler.step(request, response, 1)
    assert request.messages[-2:] == [
        {"role": "tool", "content": '["sum"]'},
        {"role": "tool", "content": "4"},
    ]
    assert result["infer_request"] is request
    summary = result["rollout_infos"]
    assert summary["fact_lookups"] == ["4"]
    assert summary["tool_calls"] == 2
    assert summary["pending_tool_calls"] is False

    final = choice(content="4")
    info = asyncio.run(scheduler.on_turn_end(request, final, 2))
    assert info["rollout_infos"]["pending_tool_calls"] is False
    assert scheduler.check_finished(request, final, 2)
    assert "r1" not in scheduler._environments
    events = [
        json.loads(line)
        for line in (runner_env / "trajectories.jsonl").read_text().splitlines()
    ]
    assert events[0]["event"] == "rollout_started"
    assert events[0]["detail"]["task_id"] == "train:0"
    assert [event["event"] for event in events[1:]] == ["tool_result"] * 2


@pytest.mark.parametrize(
    "response, turn, finished",
    [
        (choice([tool_call("lookup", "{}")], finish_reason="length"), 1, True),
        (choice([tool_call("lookup", "{}")]), 3, True),
        (choice([tool_call("lookup", "{}")]), 2, False),
    ],
)
def test_scheduler_stops_on_truncation_and_turn_limit(
    scheduler, response, turn, finished
):
    request = SimpleNamespace(uuid="r2", messages=[], data_dict={})
    assert scheduler.check_finished(request, response, turn) is finished


def test_scheduler_handles_malformed_arguments(scheduler):
    request = SimpleNamespace(uuid="r3", messages=[], data_dict=None)
    scheduler.step(request, choice([tool_call("lookup", "{not json")]), 1)
    scheduler.step(request, choice([tool_call("shell", "{}")]), 1)
    assert [message["content"] for message in request.messages] == [
        "Key must be a string.",
        "Unknown tool.",
    ]


def fake_swift(monkeypatch):
    """Minimal stand-ins for the ms-swift registries the plugin extends."""

    class Base:
        def __init__(self, *args, **kwargs):
            self.max_turns = kwargs.get("max_turns")

        def check_finished(self, request, response_choice, current_turn):
            return current_turn >= 2

    modules = {
        "swift": ModuleType("swift"),
        "swift.callbacks": ModuleType("swift.callbacks"),
        "swift.rewards": ModuleType("swift.rewards"),
        "swift.rollout": ModuleType("swift.rollout"),
        "swift.rollout.multi_turn": ModuleType("swift.rollout.multi_turn"),
    }
    modules["swift.callbacks"].TrainerCallback = type("TrainerCallback", (), {})
    modules["swift.callbacks"].callbacks_map = {}
    modules["swift.rewards"].ORM = type("ORM", (), {})
    modules["swift.rewards"].orms = {}
    modules["swift.rollout.multi_turn"].MultiTurnScheduler = Base
    modules["swift.rollout.multi_turn"].multi_turns = {}
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    return modules


def test_install_registers_every_extension(runner_env, monkeypatch):
    modules = fake_swift(monkeypatch)
    guard = Mock()
    monkeypatch.setattr(safe_loading, "force_safe_model_loading", guard)
    install()
    guard.assert_called_once_with()
    callback = modules["swift.callbacks"].callbacks_map[CALLBACK_NAME]
    assert isinstance(callback(None, None), RunnerCallbackLogic)
    orms = modules["swift.rewards"].orms
    assert orms[EXACT_REWARD_NAME]()(["\\boxed{2}"], ["2"]) == [1.0]
    assert orms[GROUNDED_REWARD_NAME]()(["x"], ["4"], [{}]) == [0.0]
    scheduler = modules["swift.rollout.multi_turn"].multi_turns[SCHEDULER_NAME](
        max_turns=5
    )
    request = SimpleNamespace(uuid="r", messages=[], data_dict={})
    # The ms-swift base decides when a tool-calling turn is the last one.
    assert not scheduler.check_finished(request, choice([tool_call("x", "")]), 1)
    assert scheduler.check_finished(request, choice([tool_call("x", "")]), 2)
