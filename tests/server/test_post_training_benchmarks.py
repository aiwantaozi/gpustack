import gzip
import re
from collections import Counter

import pytest

from gpustack.server import post_training_benchmarks as benchmarks


@pytest.mark.asyncio
async def test_published_splits_and_case_ids():
    counts = {
        "ifeval": 541,
        "gsm8k": 1319,
        "mmlu-pro": 12032,
        "math-500": 500,
        "mmmlu-zh-cn": 14042,
        "medmcqa": 4183,
        "mgsm": 2750,
    }
    catalog = benchmarks.baseline_catalog()
    assert {suite["id"]: suite["count"] for suite in catalog} == counts
    assert all(re.search(r"@[0-9a-f]{40}$", suite["version"]) for suite in catalog)
    for suite, count in counts.items():
        cases = await benchmarks.load_baseline_cases([suite], 100, 7)
        assert len({case["id"] for case in cases}) == count
        assert all(case["suite"] == suite for case in cases)
        assert all(case["id"].startswith(f"{suite}:") for case in cases)


@pytest.mark.asyncio
async def test_sampling_is_independent_for_each_suite():
    ids = [suite["id"] for suite in benchmarks.baseline_catalog()]
    cases = await benchmarks.load_baseline_cases(ids, 1, 41)
    assert [sum(case["suite"] == suite for case in cases) for suite in ids] == [
        6,
        14,
        121,
        5,
        141,
        42,
        28,
    ]
    assert await benchmarks.load_baseline_cases(["math-500"], 1, 41) == [
        case for case in cases if case["suite"] == "math-500"
    ]
    assert await benchmarks.load_baseline_cases(ids, 1, 41) == cases
    assert await benchmarks.load_baseline_cases(ids, 1, 42) != cases


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "ids, percent",
    [(["unknown"], 1), (["gsm8k"], 0), (["gsm8k"], 101), (["gsm8k"], float("nan"))],
)
async def test_invalid_selection_fails(ids, percent):
    with pytest.raises(ValueError):
        await benchmarks.load_baseline_cases(ids, percent, 0)


@pytest.mark.asyncio
async def test_mmlu_pro_uses_subject_matched_five_shot_cot():
    (case,) = await benchmarks.load_baseline_cases(["mmlu-pro"], 0.001, 3)
    prompt = case["messages"][0]["content"]
    assert f'about {case["metadata"]["category"]}.' in prompt
    assert prompt.count("Question: ") == 6
    assert prompt.endswith("Answer: Let's think step by step.\n\n")
    assert benchmarks.score_baseline_case(
        case, f'**The answer is ({case["reference"]})**.'
    ) == {"accuracy": 1.0}
    assert benchmarks.score_baseline_case(case, "No response.") == {"accuracy": 0.0}


@pytest.mark.parametrize(
    "response, expected",
    [("#### -1,234", 1.0), ("I calculate -1234", 0.0), ("#### 1234", 0.0)],
)
def test_gsm8k_requires_the_official_answer_delimiter(response, expected):
    case = {"suite": "gsm8k", "reference": "-1234"}
    assert benchmarks.score_baseline_case(case, response) == {"accuracy": expected}


def test_ifeval_overlapping_instructions_and_loose_response_variants():
    case = {
        "suite": "ifeval",
        "messages": [
            {"role": "user", "content": "Respond with a JSON object and no commas."}
        ],
        "metadata": {
            "instruction_ids": [
                "detectable_format:json_format",
                "punctuation:no_comma",
            ],
            "kwargs": [{}, {}],
        },
    }
    assert benchmarks.score_baseline_case(case, 'Here you go.\n{"ready": true}') == {
        "accuracy": 0.0,
        "prompt_level_strict_accuracy": 0.0,
        "prompt_level_loose_accuracy": 1.0,
        "instruction_level_strict_accuracy": 0.5,
        "instruction_level_loose_accuracy": 1.0,
    }


def test_ifeval_uses_packaged_punkt_and_language_detection():
    case = {
        "suite": "ifeval",
        "messages": [
            {"role": "user", "content": "Write at least 2 sentences in English."}
        ],
        "metadata": {
            "instruction_ids": [
                "length_constraints:number_sentences",
                "language:response_language",
            ],
            "kwargs": [
                {"num_sentences": 2, "relation": "at least"},
                {"language": "en"},
            ],
        },
    }
    assert (
        benchmarks.score_baseline_case(
            case,
            "Dr. Jones waited for the train. The weather was lovely in the afternoon.",
        )["accuracy"]
        == 1.0
    )
    assert (
        benchmarks.score_baseline_case(
            case, "Dr. Jones sat in the garden and enjoyed the afternoon sun."
        )["accuracy"]
        == 0.0
    )


@pytest.mark.asyncio
async def test_ifeval_scores_the_published_punctuation_frequency():
    cases = await benchmarks.load_baseline_cases(["ifeval"], 100, 0)
    case = next(case for case in cases if case["id"] == "ifeval:1122")
    assert (
        benchmarks.score_baseline_case(
            case, "try something new with us today #one #two #three #four"
        )["accuracy"]
        == 1.0
    )
    assert (
        benchmarks.score_baseline_case(
            case, "try something new with us today #one #two #three"
        )["accuracy"]
        == 0.0
    )


@pytest.mark.parametrize(
    "response, expected",
    [
        (r"Work \boxed{9}. Final \boxed{\dfrac{1}{4}}.", 1.0),
        (r"Final \boxed{\frac{2}{8}}.", 1.0),
        (r"Final \boxed{\frac{3}{4}}.", 0.0),
        (r"Final \boxed{\frac{1}{4}.", 0.0),
        ("1/4", 0.0),
    ],
)
def test_math500_checks_only_the_final_boxed_answer(response, expected):
    case = {"suite": "math-500", "reference": r"\frac{1}{4}"}
    assert benchmarks.score_baseline_case(case, response) == {"accuracy": expected}


@pytest.mark.asyncio
async def test_mmmlu_uses_the_complete_simplified_chinese_split():
    cases = await benchmarks.load_baseline_cases(["mmmlu-zh-cn"], 100, 0)
    assert len({case["metadata"]["subject"] for case in cases}) == 57
    case = cases[0]
    assert case["id"] == "mmmlu-zh-cn:abstract_algebra:0"
    assert case["reference"] == "B"
    assert "答案：" in case["messages"][0]["content"]
    assert all(case["reference"] in {"A", "B", "C", "D"} for case in cases)


@pytest.mark.asyncio
async def test_medmcqa_uses_the_labeled_validation_split():
    cases = await benchmarks.load_baseline_cases(["medmcqa"], 100, 0)
    case = cases[0]
    assert case["id"] == "medmcqa:45258d3d-b974-44dd-a161-c3fccbdadd88"
    assert case["reference"] == "A"
    assert "/validation@" in case["metadata"]["version"]
    assert Counter(case["reference"] for case in cases).keys() == {"A", "B", "C", "D"}
    assert "Answer: X" in case["messages"][0]["content"]
    assert case["metadata"]["subject"] == "Physiology"


@pytest.mark.asyncio
async def test_mgsm_uses_every_published_language():
    cases = await benchmarks.load_baseline_cases(["mgsm"], 100, 0)
    assert Counter(case["metadata"]["language"] for case in cases) == dict.fromkeys(
        ["bn", "de", "en", "es", "fr", "ja", "ru", "sw", "te", "th", "zh"], 250
    )
    case = next(case for case in cases if case["id"] == "mgsm:zh:0")
    assert case["reference"] == "18"
    assert "答案：" in case["messages"][0]["content"]
    assert benchmarks.score_baseline_case(case, "答案：１８") == {"accuracy": 1.0}


@pytest.mark.parametrize(
    "suite, response, expected",
    [
        ("mmmlu-zh-cn", "推理过程\n**答案：Ｂ**", 1.0),
        ("mmmlu-zh-cn", r"Answer: $\boxed{B}$", 1.0),
        ("mmmlu-zh-cn", "答案：C", 0.0),
        ("mmmlu-zh-cn", "B and C are plausible.", 0.0),
        ("medmcqa", "The reasoning goes here.\nAnswer: B", 1.0),
        ("medmcqa", "B", 1.0),
        ("medmcqa", "Answer: C", 0.0),
        ("medmcqa", "Answer: B or C", 0.0),
    ],
)
def test_choice_graders_score_a_single_final_choice(suite, response, expected):
    case = {"suite": suite, "reference": "B"}
    assert benchmarks.score_baseline_case(case, response) == {"accuracy": expected}


@pytest.mark.parametrize(
    "language, response, expected",
    [
        ("en", "Intermediate result: 18\nAnswer: 1,234.0", 1.0),
        ("ja", "答え：１２３４", 1.0),
        ("bn", "উত্তর: ১২৩৪", 1.0),
        ("en", "Answer: -1234", 0.0),
        ("en", "Answer: 1234 or 18", 0.0),
        ("en", "Answer: 1234.1", 0.0),
        ("en", "I calculated 1234.", 0.0),
    ],
)
def test_mgsm_requires_a_labeled_final_integer(language, response, expected):
    case = {
        "suite": "mgsm",
        "reference": "1234",
        "metadata": {"language": language},
    }
    assert benchmarks.score_baseline_case(case, response) == {"accuracy": expected}


def test_dataset_read_rejects_an_oversized_record(tmp_path, monkeypatch):
    monkeypatch.setattr(benchmarks, "_DATA_DIR", tmp_path)
    (tmp_path / "oversized.jsonl.gz").write_bytes(gzip.compress(b"x" * 100_000))
    with pytest.raises(ValueError, match="record"):
        benchmarks._read_rows("oversized", 1)
