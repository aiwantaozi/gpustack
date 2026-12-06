import json

import pytest

from agentic_rl import (
    MAX_TRACE_EVENTS,
    MAX_TRACE_LINE_BYTES,
    TOOLS,
    TOOLS_JSON,
    FactEnvironment,
    TrajectoryWriter,
    grounded_score,
    validated_facts,
)


def events(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_tool_schemas_are_openai_functions():
    assert json.loads(TOOLS_JSON) == TOOLS
    assert [tool["function"]["name"] for tool in TOOLS] == ["list_fact_keys", "lookup"]
    assert TOOLS[1]["function"]["parameters"]["required"] == ["key"]


def test_environment_tools(tmp_path):
    writer = TrajectoryWriter(tmp_path / "t.jsonl", 1)
    env = FactEnvironment({"b": "2", "a": " 1 "}, writer, "train:3")
    assert env.call("list_fact_keys", {}) == '["a", "b"]'
    assert env.call("lookup", {"key": "a"}) == " 1 "
    assert env.call("lookup", {"key": "a"}) == " 1 "
    assert env.call("lookup", {"key": "zz"}) == "Key not found."
    assert env.call("lookup", None) == "Key must be a string."
    assert env.call("rm", {}) == "Unknown tool."
    assert env.summary(True) == {
        "rollout_id": env.rollout_id,
        "fact_lookups": ["1"],
        "tool_calls": 6,
        "pending_tool_calls": True,
    }
    recorded = events(tmp_path / "t.jsonl")
    assert recorded[0]["event"] == "rollout_started"
    assert recorded[0]["detail"] == {
        "environment": "tool-use-game-v1",
        "task_id": "train:3",
    }
    assert {event["rollout_id"] for event in recorded} == {env.rollout_id}
    assert [event["detail"]["ok"] for event in recorded[1:]] == [
        True,
        True,
        True,
        False,
        False,
        False,
    ]


@pytest.mark.parametrize(
    "text, lookups, pending, reward, reason",
    [
        ("4", ["4"], False, 1.0, "answered"),
        (" 4 ", ["4"], False, 1.0, "answered"),
        ("5", ["4"], False, 0.25, "answered"),
        ("4", [], False, 0.0, "answered"),
        ("", ["4"], False, 0.25, "no_answer"),
        ("4", ["4"], True, 0.25, "unfinished_tool_calls"),
    ],
)
def test_grounded_score(text, lookups, pending, reward, reason):
    score = grounded_score(text, "4", lookups, pending)
    assert score["reward"] == reward
    assert score["reason"] == reason


@pytest.mark.parametrize(
    "facts, answer",
    [({}, "4"), ({"k": "5"}, "4"), ({"": "4"}, "4"), ({"k": 4}, "4")],
)
def test_validated_facts_rejects(facts, answer):
    with pytest.raises(ValueError):
        validated_facts(facts, answer)


def test_writer_caps_events_and_line_size(tmp_path):
    path = tmp_path / "t.jsonl"
    writer = TrajectoryWriter(path, 2)
    writer.record("r", "tool_result", {"result": "x" * 20000})
    assert len(path.read_bytes()) <= MAX_TRACE_LINE_BYTES + 1
    for _ in range(MAX_TRACE_EVENTS + 5):
        writer.record("r", "tool_result", {"result": "y"})
    recorded = events(path)
    assert len(recorded) == MAX_TRACE_EVENTS
    assert [event["sequence"] for event in recorded] == list(
        range(1, MAX_TRACE_EVENTS + 1)
    )


def test_writer_resumes_sequence_for_the_same_attempt(tmp_path):
    path = tmp_path / "t.jsonl"
    TrajectoryWriter(path, 1).record("r", "e", {})
    TrajectoryWriter(path, 1).record("r", "e", {})
    TrajectoryWriter(path, 2).record("r", "e", {})
    assert [(e["attempt"], e["sequence"]) for e in events(path)] == [
        (1, 1),
        (1, 2),
        (2, 1),
    ]
