import json

import httpx
import pytest

from gpustack.schemas.post_training_eval_tasks import (
    EvaluationJudge,
    EvaluationJudgeSample,
)
from gpustack.server.post_training_candidates import ScoringInstance
from gpustack.server.post_training_judge import (
    JudgeError,
    judge_case,
    parse_judge_result,
)


@pytest.fixture
def judge():
    return EvaluationJudge(
        name="Accuracy",
        model_id=1,
        prompt="Grade {{output}} against {{reference}} for {{messages}}.",
        min_score=0,
        max_score=5,
        pass_threshold=3,
    )


@pytest.mark.parametrize(
    "content, message",
    [
        ('```json\n{}\n```', "exactly"),
        ('{"score":4,"passed":true,"reason":"Good"} trailing', "one JSON object"),
        ('[]', "one JSON object"),
        ('{"score":4,"score":1,"passed":true,"reason":"Good"}', "duplicate"),
        ('{"score":4,"passed":true,"reason":"Good","extra":1}', "exactly"),
        ('{"score":4,"passed":true}', "exactly"),
        ('{"score":true,"passed":true,"reason":"Good"}', "finite number"),
        ('{"score":"4","passed":true,"reason":"Good"}', "finite number"),
        ('{"score":NaN,"passed":true,"reason":"Good"}', "finite"),
        ('{"score":1e1000,"passed":true,"reason":"Good"}', "finite number"),
        ('{"score":6,"passed":true,"reason":"Good"}', "range"),
        ('{"score":4,"passed":1,"reason":"Good"}', "boolean"),
        ('{"score":4,"passed":false,"reason":"Good"}', "threshold"),
        ('{"score":4,"passed":true,"reason":"  "}', "non-empty"),
        ('{"score":4,"passed":true,"reason":"\\ud800"}', "Unicode"),
        ('{"score":4,"passed":true,"reason":"' + 'x' * 1025 + '"}', "1024"),
        ('x' * 8193, "8 KiB"),
    ],
)
def test_result_parser_rejects_malformed_or_unbounded_output(judge, content, message):
    with pytest.raises(JudgeError, match=message):
        parse_judge_result(content, judge)


def test_result_parser_accepts_one_json_fence(judge):
    result = parse_judge_result(
        '```json\n{"score":5,"passed":true,"reason":"Good."}\n```', judge
    )
    assert result.score == 5
    assert result.passed


@pytest.mark.asyncio
async def test_judge_uses_only_the_pinned_chat_deployment(judge):
    runtime = ScoringInstance(
        httpx.URL("http://worker.invalid/v1/chat/completions"),
        "model-1-2.dns",
        "private-token",
        "local-model",
        "generation",
    )

    def handle(request):
        assert request.url == runtime.endpoint
        body = json.loads(request.content)
        assert set(body) == {
            "model",
            "messages",
            "temperature",
            "max_tokens",
            "seed",
            "stream",
            "response_format",
        }
        assert body["response_format"]["type"] == "json_schema"
        assert body["temperature"] == 0
        assert body["model"] == "local-model"
        return httpx.Response(
            200,
            json={
                "model": "local-model",
                "choices": [
                    {
                        "message": {
                            "content": '{"score":3,"passed":true,"reason":"Good"}'
                        }
                    }
                ],
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        result = await judge_case(
            client,
            runtime,
            judge,
            EvaluationJudgeSample(messages=[], reference="", output="answer"),
        )
    assert result.model_dump() == {"score": 3, "passed": True, "reason": "Good"}


@pytest.mark.asyncio
async def test_judge_rejects_a_large_serialized_sample_before_inference(judge):
    runtime = ScoringInstance(
        httpx.URL("http://worker.invalid/v1/chat/completions"),
        "model-1-2.dns",
        "private-token",
        "local-model",
        "generation",
    )
    sample = EvaluationJudgeSample(messages=[], reference="", output="答" * 25000)

    def handle(_request):
        pytest.fail("An oversized sample must not reach the worker")

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        with pytest.raises(JudgeError, match="64 KiB"):
            await judge_case(client, runtime, judge, sample)
