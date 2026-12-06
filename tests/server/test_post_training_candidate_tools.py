import json
from copy import deepcopy

import pytest

from gpustack.server.post_training_candidate_tools import evaluate_tool_case

_MESSAGES = [{"role": "user", "content": "Use the tools to find the color."}]
_EXPECTED = "lilac"
_FACTS = {"case-4": _EXPECTED}


def _call(name, arguments="{}", call_id="call-1"):
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": arguments},
    }


def _choice(content=None, calls=None, reason="stop"):
    return {
        "message": {"role": "assistant", "content": content, "tool_calls": calls},
        "finish_reason": reason,
    }


def _script(*responses):
    sent = []
    choices = iter(responses)

    async def complete(messages, **options):
        sent.append((deepcopy(messages), options))
        return next(choices)

    return complete, sent


@pytest.mark.asyncio
async def test_tool_eval_replays_observations_and_scores_a_grounded_answer():
    complete, sent = _script(
        _choice(calls=[_call("list_fact_keys")], reason="tool_calls"),
        _choice(
            calls=[_call("lookup", '{"key":"case-4"}', "call-2")], reason="tool_calls"
        ),
        _choice(_EXPECTED),
    )

    result = await evaluate_tool_case(complete, _MESSAGES, _EXPECTED, _FACTS)

    assert sent[0][0] == _MESSAGES
    assert _EXPECTED not in json.dumps(sent[0])
    assert {tool["function"]["name"] for tool in sent[0][1]["tools"]} == {
        "list_fact_keys",
        "lookup",
    }
    assert sent[1][0][-1] == {
        "role": "tool",
        "tool_call_id": "call-1",
        "content": '["case-4"]',
    }
    assert sent[2][0][-1] == {
        "role": "tool",
        "tool_call_id": "call-2",
        "content": _EXPECTED,
    }
    assert _MESSAGES == [
        {"role": "user", "content": "Use the tools to find the color."}
    ]
    assert result["method"] == "tool" and result["correct"]
    assert result["detail"]["stop_reason"] == "answered"
    assert [call["tool"] for call in result["detail"]["trace"]] == [
        "list_fact_keys",
        "lookup",
    ]
    assert result["metrics"] == {
        "exact_match": 1,
        "grounded_lookup": 1,
        "tool_calls": 2,
        "tool_errors": 0,
    }

    # A second arm starts with the original context and no lookup credit.
    guess, guessed = _script(_choice(_EXPECTED))
    result = await evaluate_tool_case(guess, _MESSAGES, _EXPECTED, _FACTS)
    assert guessed[0][0] == _MESSAGES
    assert result["metrics"]["exact_match"] == 1
    assert result["metrics"]["grounded_lookup"] == 0 and not result["correct"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("call", "message"),
    [
        (_call("other"), "Unknown tool."),
        (_call("lookup", '{"key":"missing"}'), "Key not found."),
        (
            _call("lookup", '{"key":"missing","key":"case-4"}'),
            "Invalid tool arguments.",
        ),
    ],
)
async def test_failed_tools_return_an_observation_without_grounding(call, message):
    complete, sent = _script(
        _choice(calls=[call], reason="tool_calls"), _choice(_EXPECTED)
    )

    result = await evaluate_tool_case(complete, _MESSAGES, _EXPECTED, _FACTS)

    assert not result["correct"] and result["metrics"]["tool_errors"] == 1
    assert sent[1][0][-1]["content"] == message
    assert not result["detail"]["trace"][0]["ok"]


@pytest.mark.asyncio
async def test_tool_eval_caps_model_actions_even_with_parallel_calls():
    actions = [_call("list_fact_keys", call_id=f"call-{i}") for i in range(4)]
    complete, sent = _script(
        _choice(calls=actions, reason="tool_calls"),
        _choice(
            calls=[_call("lookup", '{"key":"case-4"}', "next")], reason="tool_calls"
        ),
    )

    result = await evaluate_tool_case(complete, _MESSAGES, _EXPECTED, _FACTS)

    assert len(sent) == 2 and result["metrics"]["tool_calls"] == 4
    assert [row["tool_call_id"] for row in sent[1][0][-4:]] == [
        action["id"] for action in actions
    ]
    assert result["detail"]["stop_reason"] == "call_limit" and not result["correct"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("choice", "stop_reason"),
    [
        (
            _choice(calls=[{"type": "function"}], reason="tool_calls"),
            "invalid_tool_call",
        ),
        (_choice(content=_EXPECTED, reason="length"), "length"),
    ],
)
async def test_tool_eval_never_replays_a_malformed_or_truncated_turn(
    choice, stop_reason
):
    complete, sent = _script(choice)

    result = await evaluate_tool_case(complete, _MESSAGES, _EXPECTED, _FACTS)

    assert len(sent) == 1 and not result["correct"]
    assert result["detail"]["stop_reason"] == stop_reason


@pytest.mark.asyncio
async def test_duplicate_tool_call_id_stops_with_an_error_event():
    complete, sent = _script(
        _choice(calls=[_call("list_fact_keys")], reason="tool_calls"),
        _choice(calls=[_call("lookup", '{"key":"case-4"}')], reason="tool_calls"),
    )

    result = await evaluate_tool_case(complete, _MESSAGES, _EXPECTED, _FACTS)

    assert len(sent) == 2 and not result["correct"]
    assert result["detail"]["stop_reason"] == "invalid_tool_call"
    assert result["detail"]["trace"][-1]["ok"] is False
    assert result["metrics"]["tool_errors"] == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(("budget", "expected"), [(None, 128), (512, 512), (16, 128)])
async def test_tool_eval_turn_budget_never_drops_below_the_tool_call_floor(
    budget, expected
):
    complete, sent = _script(_choice(_EXPECTED))
    options = {} if budget is None else {"max_tokens": budget}

    await evaluate_tool_case(complete, _MESSAGES, _EXPECTED, _FACTS, **options)

    assert sent[0][1]["max_tokens"] == expected
