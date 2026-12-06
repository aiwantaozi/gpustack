"""Evaluate a fresh read-only fact environment over native chat tool calls."""

import json
import re
from collections.abc import Awaitable, Callable
from time import perf_counter

_MAX_ACTIONS = 4
_MAX_OUTPUT_TOKENS = 128
_MAX_ARGUMENT_CHARS = 2048
_MAX_PREVIEW_CHARS = 512
_MAX_ANSWER_CHARS = 4096
_TOOL_NAME = re.compile(r"[a-zA-Z0-9_-]{1,64}")
_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "list_fact_keys",
            "description": "List the available fact keys as a JSON array.",
            "parameters": {
                "type": "object",
                "properties": {},
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "lookup",
            "description": "Retrieve a fact by its exact key from list_fact_keys.",
            "parameters": {
                "type": "object",
                "properties": {"key": {"type": "string"}},
                "required": ["key"],
                "additionalProperties": False,
            },
        },
    },
]


def _unique_pairs(pairs: list[tuple]) -> dict:
    arguments = dict(pairs)
    if len(arguments) != len(pairs):
        raise ValueError("Duplicate tool arguments")
    return arguments


def _arguments(raw: object) -> dict | None:
    if not isinstance(raw, str) or len(raw) > _MAX_ARGUMENT_CHARS:
        return None
    try:
        args = json.loads(raw, object_pairs_hook=_unique_pairs)
    except ValueError:
        return None
    return args if isinstance(args, dict) else None


def _tool_call(call: object, call_ids: set[str]) -> tuple[str, str, dict | None]:
    if not isinstance(call, dict) or call.get("type") != "function":
        raise ValueError("Invalid tool call envelope")
    call_id, function = call.get("id"), call.get("function")
    if (
        not isinstance(call_id, str)
        or not call_id.strip()
        or len(call_id) > 128
        or call_id in call_ids
        or not isinstance(function, dict)
    ):
        raise ValueError("Invalid tool call ID or function")
    name = function.get("name")
    if not isinstance(name, str) or not _TOOL_NAME.fullmatch(name):
        raise ValueError("Invalid tool name")
    call_ids.add(call_id)
    return call_id, name, _arguments(function.get("arguments"))


def _run_tool(
    name: str, arguments: dict | None, facts: dict[str, str]
) -> tuple[bool, str, str | None]:
    if name not in ("list_fact_keys", "lookup"):
        return False, "Unknown tool.", None
    if name == "list_fact_keys" and arguments == {}:
        return True, json.dumps(sorted(facts), ensure_ascii=False), None
    if name == "lookup" and arguments and arguments.keys() == {"key"}:
        key = arguments["key"]
        if isinstance(key, str) and len(key) <= 128:
            if key in facts:
                return True, facts[key], key
            return False, "Key not found.", key
    return False, "Invalid tool arguments.", None


async def evaluate_tool_case(
    complete: Callable[..., Awaitable[dict]],
    messages: list[dict],
    expected: str,
    facts: dict[str, str],
    *,
    max_tokens: int = _MAX_OUTPUT_TOKENS,
) -> dict:
    """Score exact, tool-grounded completion from the same initial task context.

    The request callback returns one authenticated OpenAI completion choice. Each
    call gets a fresh copy of the message history. The reference answer never
    enters a request, while a successful lookup can reveal its fact value.
    ``max_tokens`` bounds each turn, never less than the tool-call budget.
    """
    turn_tokens = max(_MAX_OUTPUT_TOKENS, max_tokens)
    started = perf_counter()
    history = list(messages)
    expected = expected.strip()
    trace = []
    call_ids: set[str] = set()
    grounded = False
    output = ""
    stop_reason = "call_limit"
    for step in range(1, _MAX_ACTIONS + 2):
        choice = await complete(
            history, tools=_TOOLS, tool_choice="auto", max_tokens=turn_tokens
        )
        message = choice["message"]
        finish_reason = choice.get("finish_reason")
        calls = message.get("tool_calls")
        content = message.get("content")
        answer = content if isinstance(content, str) else ""
        if finish_reason == "length":
            stop_reason = "length"
            output = answer
            break
        if (calls is None or calls == []) and finish_reason != "tool_calls":
            output = answer
            stop_reason = (
                "answered"
                if finish_reason == "stop" and output.strip()
                else "no_answer"
            )
            break
        remaining = _MAX_ACTIONS - len(trace)
        if not remaining or (isinstance(calls, list) and len(calls) > remaining):
            break
        try:
            if not isinstance(calls, list) or not calls:
                raise ValueError("Invalid tool call list")
            parsed = [_tool_call(call, call_ids) for call in calls]
        except ValueError:
            stop_reason = "invalid_tool_call"
            trace.append(
                {
                    "round": step,
                    "tool": "invalid_tool_call",
                    "ok": False,
                    "result": "Malformed or duplicated native tool call.",
                }
            )
            break
        actions, observations = [], []
        for call_id, name, arguments in parsed:
            ok, result, key = _run_tool(name, arguments, facts)
            if name == "lookup" and ok and result.strip() == expected:
                grounded = True
            event = {
                "round": step,
                "tool": name,
                "ok": ok,
                "result": result[:_MAX_PREVIEW_CHARS],
            }
            if key is not None:
                event["key"] = key
            trace.append(event)
            actions.append(
                {
                    "id": call_id,
                    "type": "function",
                    "function": {
                        "name": name,
                        "arguments": json.dumps(
                            {"key": key} if key is not None else {}
                        ),
                    },
                }
            )
            observations.append(
                {"role": "tool", "tool_call_id": call_id, "content": result}
            )
        history = [
            *history,
            {
                "role": "assistant",
                "content": answer[:_MAX_ANSWER_CHARS] or None,
                "tool_calls": actions,
            },
            *observations,
        ]

    exact = stop_reason == "answered" and output.strip() == expected
    return {
        "output": output[:_MAX_ANSWER_CHARS],
        "correct": exact and grounded,
        "method": "tool",
        "metrics": {
            "exact_match": int(exact),
            "grounded_lookup": int(grounded),
            "tool_calls": len(trace),
            "tool_errors": sum(not row["ok"] for row in trace),
        },
        "detail": {"stop_reason": stop_reason, "trace": trace},
        "latency_ms": round((perf_counter() - started) * 1000, 3),
    }
