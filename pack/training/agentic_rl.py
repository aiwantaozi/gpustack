"""Read-only fact lookup environment and verifier for multi-turn GRPO.

The environment is executor neutral: ``runner_plugin`` drives it from an
ms-swift ``MultiTurnScheduler`` and scores trajectories in an ORM.
"""

import json
from typing import Any, Dict, Iterable, Optional
from uuid import uuid4

MAX_TRACE_EVENTS = 512
MAX_TRACE_LINE_BYTES = 8192
ENVIRONMENT = "tool-use-game-v1"
# OpenAI function schemas. ms-swift renders them with the model's agent
# template and parses the model's calls back into ``tool_calls``.
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "list_fact_keys",
            "description": "List the available fact keys as a JSON array.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "lookup",
            "description": "Retrieve the value of a fact using its exact key.",
            "parameters": {
                "type": "object",
                "properties": {
                    "key": {
                        "type": "string",
                        "description": "A fact key returned by list_fact_keys.",
                    }
                },
                "required": ["key"],
            },
        },
    },
]
TOOLS_JSON = json.dumps(TOOLS, ensure_ascii=False)


def validated_facts(facts, answer):
    if not isinstance(facts, dict) or not 1 <= len(facts) <= 32:
        raise ValueError("Agentic GRPO requires 1–32 facts per prompt.")
    for key, value in facts.items():
        if not isinstance(key, str) or not key.strip() or len(key) > 128:
            raise ValueError("Agentic GRPO facts need keys of 1–128 characters.")
        if not isinstance(value, str) or not value.strip() or len(value) > 4096:
            raise ValueError("Agentic GRPO facts need values of 1–4096 characters.")
    if len(answer) > 4096 or not any(
        value.strip() == answer.strip() for value in facts.values()
    ):
        raise ValueError("Agentic GRPO requires the answer to match a fact value.")
    return facts


class TrajectoryWriter:
    """Append trajectory events with a per-attempt sequence, capped per attempt."""

    def __init__(self, path, attempt):
        self._path = path
        self._attempt = attempt
        self._sequence = 0
        if path.is_file():
            with path.open("rb") as stream:
                for line in stream:
                    try:
                        record = json.loads(line)
                    except (UnicodeDecodeError, json.JSONDecodeError):
                        continue
                    if isinstance(record, dict) and record.get("attempt") == attempt:
                        self._sequence = max(self._sequence, record["sequence"])

    def record(self, rollout_id, event, detail, step=None):
        if self._sequence >= MAX_TRACE_EVENTS:
            return
        self._sequence += 1
        message = {
            "attempt": self._attempt,
            "sequence": self._sequence,
            "event": event,
            "rollout_id": rollout_id,
            "step": step,
            "detail": {
                key: value[:4096] if isinstance(value, str) else value
                for key, value in detail.items()
            },
        }

        def encode():
            return (json.dumps(message, ensure_ascii=False) + "\n").encode(
                "utf-8", errors="backslashreplace"
            )

        line = encode()
        if len(line) > MAX_TRACE_LINE_BYTES:
            # Reserve space for JSON escapes and multibyte characters in previews.
            message["detail"] = {
                key: value[:1024] if isinstance(value, str) else value
                for key, value in detail.items()
            }
            line = encode()
        with self._path.open("ab") as stream:
            stream.write(line)


class FactEnvironment:
    """Expose one immutable set of facts to a single rollout."""

    def __init__(self, facts: Dict[str, str], writer=None, task_id=None):
        self.facts = dict(facts)
        self.lookups = []
        self.calls = 0
        self.rollout_id = uuid4().hex
        self._writer = writer
        self._record(
            "rollout_started", {"environment": ENVIRONMENT, "task_id": task_id}
        )

    def _record(self, event, detail, step=None):
        if self._writer is not None:
            self._writer.record(self.rollout_id, event, detail, step=step)

    def call(self, name: str, arguments: Any) -> str:
        """Run one tool call and return its observation text."""
        if name == "list_fact_keys":
            result = json.dumps(sorted(self.facts), ensure_ascii=False)
            self._tool_result(name, result, ok=True)
            return result
        if name != "lookup":
            result = "Unknown tool."
            self._tool_result(str(name)[:64], result, ok=False)
            return result
        key = arguments.get("key") if isinstance(arguments, dict) else None
        if not isinstance(key, str):
            result = "Key must be a string."
            self._tool_result(name, result, ok=False)
            return result
        if key not in self.facts:
            result = "Key not found."
            self._tool_result(name, result, ok=False, key=key[:128])
            return result
        result = self.facts[key]
        if result.strip() not in self.lookups:
            self.lookups.append(result.strip())
        self._tool_result(name, result, ok=True, key=key)
        return result

    def _tool_result(self, tool, result, ok, **details):
        self.calls += 1
        self._record(
            "tool_result", {**details, "tool": tool, "ok": ok, "result": result}
        )

    def summary(self, pending_tool_calls: bool) -> Dict[str, Any]:
        """Serializable state carried to the reward function in ``rollout_infos``."""
        return {
            "rollout_id": self.rollout_id,
            "fact_lookups": list(self.lookups),
            "tool_calls": self.calls,
            "pending_tool_calls": pending_tool_calls,
        }


def grounded_score(
    text: Optional[str], answer: str, lookups: Iterable[str], pending: bool
) -> Dict[str, Any]:
    """Score a final answer: exact and grounded 1.0, grounded only 0.25."""
    if pending:
        reason, text = "unfinished_tool_calls", None
    else:
        reason = "answered" if isinstance(text, str) and text.strip() else "no_answer"
    expected = answer.strip()
    exact = isinstance(text, str) and text.strip() == expected
    grounded = expected in set(lookups)
    reward = 1.0 if exact and grounded else 0.25 if grounded else 0.0
    return {
        "reason": reason,
        "exact_match": exact,
        "grounded_lookup": grounded,
        "reward": reward,
        "final_answer": text,
    }
