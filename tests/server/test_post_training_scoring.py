from types import SimpleNamespace

import httpx
import pytest

from gpustack.api.exceptions import InvalidException
from gpustack.server import post_training_candidates as scoring
from gpustack.server.post_training_scoring_sandbox import ScorerTimeout


class _LocalSandbox:
    async def call(self, name, *args):
        return {
            "grade_json": scoring._grade_json,
            "grade_numeric": scoring._grade_numeric,
        }[name](*args)


def _messages(prompt):
    return [{"role": "user", "content": prompt}]


def _dataset(**updates):
    return SimpleNamespace(
        **(
            dict(
                rows=[{"messages": _messages("Training example")}],
                validation_rows=[],
                evaluation_rows=[
                    {"messages": _messages(f"Question {index}"), "answer": "2"}
                    for index in range(scoring.MINIMUM_CASES)
                ],
            )
            | updates
        )
    )


def test_default_digest_preserves_an_existing_comparison():
    dataset = _dataset()
    cases = scoring.held_out_cases(dataset)
    assert scoring.case_digest(cases) == scoring.document_digest(
        [
            {"messages": row["messages"], "expected": row["answer"]}
            for row in dataset.evaluation_rows
        ]
    )


def test_numeric_grpo_and_metadata_change_the_digest():
    dataset = _dataset()
    dataset.evaluation_rows[0].update(group="arithmetic", critical=True)
    grpo = scoring.held_out_cases(dataset, recipe="grpo")
    assert grpo[0].method == "numeric"
    assert grpo[0].group == "arithmetic" and grpo[0].critical
    dataset.evaluation_rows[0]["critical"] = False
    assert scoring.case_digest(grpo) != scoring.case_digest(
        scoring.held_out_cases(dataset, recipe="grpo")
    )


def test_preference_rows_need_distinct_candidates_without_a_reference_answer():
    dataset = _dataset()
    dataset.evaluation_rows[0] = dict(
        messages=_messages("Choose the correct expression"),
        chosen="x = 1",
        rejected="x = 2",
    )
    case = scoring.held_out_cases(dataset, recipe="dpo")[0]
    assert (case.method, case.chosen, case.rejected) == (
        "preference",
        "x = 1",
        "x = 2",
    )
    dataset.evaluation_rows[0]["rejected"] = " x = 1 "
    with pytest.raises(InvalidException) as error:
        scoring.held_out_cases(dataset, recipe="dpo")
    assert "distinct chosen and rejected responses" in error.value.message


def _worker(monkeypatch, outputs):
    runtime = scoring.ScoringInstance(
        httpx.URL("http://worker.local/v1/chat/completions"),
        "registry",
        "token",
        "served",
        "generation",
    )
    client = httpx.AsyncClient
    requests = []

    def receive(request):
        requests.append(scoring.json.loads(request.content))
        output = outputs.pop(0)
        choice = (
            output if isinstance(output, dict) else {"message": {"content": output}}
        )
        return httpx.Response(
            200,
            json=dict(
                model=runtime.served_name,
                choices=[choice],
                usage={"prompt_tokens": 10, "completion_tokens": 2},
            ),
        )

    monkeypatch.setattr(
        scoring.httpx,
        "AsyncClient",
        lambda **kwargs: client(transport=httpx.MockTransport(receive), **kwargs),
    )
    return runtime, requests


@pytest.mark.asyncio
async def test_json_reports_field_mismatches_and_separates_schema_validity(monkeypatch):
    runtime, requests = _worker(
        monkeypatch,
        [
            '{"category":"refund","priority":3}',
            '{"category":"refund","priority":true}',
            '{"category":"refund","category":"debit","priority":2}',
        ],
    )
    case = scoring.HeldOutCase(
        _messages("Classify ticket"),
        '{"category":"refund","priority":2}',
        method="json",
    )
    partial, wrong_type, duplicate = await scoring.score_cases(
        runtime, [case] * 3, _LocalSandbox()
    )
    assert partial["correct"] is False
    assert partial["metrics"]["json_valid"] == 1
    assert partial["metrics"]["schema_valid"] == 1
    assert partial["metrics"]["field_accuracy"] == 0.5
    assert partial["detail"]["incorrect_fields"] == ["priority"]
    assert wrong_type["metrics"]["schema_valid"] == 0
    assert duplicate["metrics"]["json_valid"] == 0
    assert requests[0]["messages"] == case.messages


@pytest.mark.parametrize("method", ["json", "numeric"])
@pytest.mark.asyncio
async def test_sandbox_failure_records_an_unscored_case(monkeypatch, method):
    runtime, _ = _worker(monkeypatch, ["2"])
    case = scoring.HeldOutCase(_messages("Question"), "2", method=method)

    class FailingSandbox:
        async def call(self, name, answer, expected):
            assert (name, answer, expected) == (f"grade_{method}", "2", "2")
            raise ScorerTimeout()

    [result] = await scoring.score_cases(runtime, [case], FailingSandbox())
    assert not result["valid"] and not result["correct"]


@pytest.mark.parametrize(
    ("response", "correct", "parsed"),
    [
        ("+004.00", True, True),
        ("The two addends sum to \\boxed{4.0}.", True, True),
        (r"The result is \[\boxed{4.0}\].", True, True),
        ("There are 2 and 2 so the answer is 4.", False, False),
        ("\\boxed{4} or possibly 8", False, False),
        ("\\boxed{4} then \\boxed{8}", False, True),
        ("NaN", False, False),
        ("\\boxed{1/0}", False, False),
    ],
)
@pytest.mark.asyncio
async def test_numeric_grader_needs_complete_scalar_or_final_box(
    monkeypatch, response, correct, parsed
):
    runtime, _ = _worker(monkeypatch, [response])
    case = scoring.HeldOutCase(_messages("Add"), "4", method="numeric")
    [result] = await scoring.score_cases(runtime, [case], _LocalSandbox())
    assert result["correct"] is correct
    assert bool(result["metrics"]["answer_extracted"]) is parsed


@pytest.mark.parametrize(
    ("responses", "correct"), [(["A", "B"], True), (["A", "A"], False)]
)
@pytest.mark.asyncio
async def test_preference_demands_preferred_choice_in_both_orders(
    monkeypatch, responses, correct
):
    runtime, requests = _worker(monkeypatch, responses)
    case = scoring.HeldOutCase(
        _messages("What is 2+2?"),
        "",
        method="preference",
        chosen="4",
        rejected="5",
    )
    [result] = await scoring.score_cases(runtime, [case], _LocalSandbox())
    assert result["correct"] is correct
    assert result["metrics"]["requests"] == 2
    first, second = [request["messages"][-1]["content"] for request in requests]
    assert '"A": "4", "B": "5"' in first
    assert '"A": "5", "B": "4"' in second
    assert result["metrics"]["completion_tokens"] == 4


@pytest.mark.asyncio
async def test_worker_tool_case_includes_native_history_and_measures_all_requests(
    monkeypatch,
):
    choice = {
        "finish_reason": "tool_calls",
        "message": {
            "content": None,
            "tool_calls": [
                {
                    "id": "lookup-1",
                    "type": "function",
                    "function": {"name": "lookup", "arguments": '{"key":"order"}'},
                }
            ],
        },
    }
    answer = {"finish_reason": "stop", "message": {"content": "confirmed"}}
    runtime, requests = _worker(monkeypatch, [choice, answer])
    case = scoring.HeldOutCase(
        _messages("Check the order"),
        "confirmed",
        method="tool",
        facts={"order": "confirmed"},
    )

    [result] = await scoring.score_cases(runtime, [case], _LocalSandbox())

    assert result["method"] == "tool" and result["correct"]
    assert result["metrics"]["requests"] == 2
    assert requests[0]["messages"] == case.messages
    assert "confirmed" not in scoring.json.dumps(requests[0])
    assert requests[1]["messages"][-1] == {
        "role": "tool",
        "tool_call_id": "lookup-1",
        "content": "confirmed",
    }
