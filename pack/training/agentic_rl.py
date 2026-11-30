"""Read-only tool environment and verifier for multi-turn GRPO."""

import json
from uuid import uuid4

MAX_TRACE_EVENTS = 512
MAX_TRACE_LINE_BYTES = 8192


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
                    if record["attempt"] == attempt:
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


class ToolUseGame:
    """Expose a fresh immutable set of facts for each model rollout."""

    def __init__(self, writer):
        self._writer = writer

    def reset(self, facts_json, task_id, **kwargs):
        self._facts = json.loads(facts_json)
        self._lookups = set()
        self._calls = 0
        self._rollout_id = uuid4().hex
        self._writer.record(
            self._rollout_id,
            "rollout_started",
            {"environment": "tool-use-game-v1", "task_id": task_id},
        )

    def list_fact_keys(self) -> str:
        """List the available fact keys as a JSON array."""
        result = json.dumps(sorted(self._facts), ensure_ascii=False)
        self._tool_result("list_fact_keys", result, ok=True)
        return result

    def lookup(self, key: str) -> str:
        """Retrieve the value of a fact using its exact key.

        Args:
            key: A fact key returned by list_fact_keys.
        """
        if not isinstance(key, str):
            result = "Key must be a string."
            self._tool_result("lookup", result, ok=False)
            return result
        if key not in self._facts:
            result = "Key not found."
            self._tool_result("lookup", result, ok=False, key=key[:128])
            return result
        result = self._facts[key]
        self._lookups.add(result.strip())
        self._tool_result("lookup", result, ok=True, key=key)
        return result

    def _tool_result(self, tool, result, ok, **details):
        self._calls += 1
        self._writer.record(
            self._rollout_id,
            "tool_result",
            {**details, "tool": tool, "ok": ok, "result": result},
        )

    def _finish(self, completion, answer, step):
        last = completion[-1] if completion else {}
        text = last.get("content") if last.get("role") == "assistant" else None
        if last.get("tool_calls"):
            reason = "unfinished_tool_calls"
            text = None
        else:
            reason = (
                "answered" if isinstance(text, str) and text.strip() else "no_answer"
            )
        expected = answer.strip()
        exact = isinstance(text, str) and text.strip() == expected
        grounded = expected in self._lookups
        reward = 1.0 if exact and grounded else 0.25 if grounded else 0.0
        self._writer.record(
            self._rollout_id,
            "rollout_finished",
            {
                "reason": reason,
                "exact_match": exact,
                "grounded_lookup": grounded,
                "tool_calls": self._calls,
                "reward": reward,
                "final_answer": text,
            },
            step=step,
        )
        return reward


def grounded_reward(completions, answer, environments, trainer_state, **kwargs):
    return [
        environment._finish(completion, expected, trainer_state.global_step)
        for completion, expected, environment in zip(
            completions, answer, environments, strict=True
        )
    ]
