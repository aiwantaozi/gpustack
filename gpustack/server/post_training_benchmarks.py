"""Published post-training benchmarks and their deterministic scoring adapters."""

import asyncio
import gzip
import hashlib
import json
import math
import re
import unicodedata
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Optional, Sequence

_DATA_DIR = Path(__file__).resolve().parents[1] / "third_party/post_training_benchmarks"
_MAX_RECORD_BYTES = 64 * 1024
_MAX_SPLIT_BYTES = 32 * 1024 * 1024
_MAX_OUTPUT_CHARS = 32 * 1024
_OPTIONS = "ABCDEFGHIJ"
_GSM_ANSWER = re.compile(r"#### (-?[0-9.,]+)")
_BOX = re.compile(r"\\(?:boxed|fbox)\s*\{")
_CHOICE_ANSWER = re.compile(r"([A-D])[.)。]?", re.IGNORECASE)
_CHOICE_BOX = re.compile(r"\$?\\boxed\{\s*([A-D])\s*\}\$?", re.IGNORECASE)
_INTEGER_ANSWER = re.compile(
    r"([+-]?(?:\d{1,18}|\d{1,3}(?:,\d{3}){1,5}))(?:\.0+)?[.。]?"
)
_CHOICE_LABELS = {"answer", "final answer", "答案", "答", "答复", "答曰"}

_MGSM_PROMPTS = {
    "bn": (
        "উত্তর",
        "সমস্যাটি সমাধান করুন। শেষ লাইনে শুধু «উত্তর: [পূর্ণসংখ্যা]» লিখুন।",
    ),
    "de": ("Antwort", "Löse die Aufgabe. Schreibe zuletzt nur „Antwort: [Ganzzahl]“."),
    "en": (
        "Answer",
        "Solve the problem. End with a line containing only “Answer: [integer]”.",
    ),
    "es": (
        "Respuesta",
        "Resuelve el problema. Termina con «Respuesta: [número entero]».",
    ),
    "fr": (
        "Réponse",
        "Résolvez le problème. Terminez par « Réponse : [nombre entier] ».",
    ),
    "ja": ("答え", "問題を解き、最後の行に「答え：[整数]」だけを書いてください。"),
    "ru": (
        "Ответ",
        "Решите задачу. На последней строке напишите «Ответ: [целое число]».",
    ),
    "sw": (
        "Jibu",
        "Tatua tatizo. Andika «Jibu: [nambari kamili]» tu kwenye mstari wa mwisho.",
    ),
    "te": (
        "సమాధానం",
        "సమస్యను పరిష్కరించండి. చివరి వరుసలో «సమాధానం: [పూర్ణాంకం]» మాత్రమే రాయండి.",
    ),
    "th": ("คำตอบ", "แก้โจทย์และเขียนเฉพาะ «คำตอบ: [จำนวนเต็ม]» ในบรรทัดสุดท้าย"),
    "zh": ("答案", "解答这道题。最后一行只写“答案：[整数]”。"),
}


@dataclass(frozen=True)
class _Suite:
    name: str
    category: str
    count: int
    description: str
    version: str
    row_id: Callable[[dict, int], str]


_SUITES = {
    "ifeval": _Suite(
        "IFEval",
        "instruction-following",
        541,
        "Verifiable instruction following with strict and loose scoring.",
        "test@e6890f85757dd84e27ca6df2dd30651dafad28e0",
        lambda row, _: str(row["key"]),
    ),
    "gsm8k": _Suite(
        "GSM8K",
        "math",
        1319,
        "Grade-school math word problems scored by exact numerical answer.",
        "main/test@3101c7d5072418e28b9008a6636bde82a006892c",
        lambda _, index: str(index),
    ),
    "mmlu-pro": _Suite(
        "MMLU-Pro",
        "knowledge",
        12032,
        "Multiple-choice reasoning across 14 subjects with five worked examples.",
        "test@b189ec765aa7ed75c8acfea42df31fdae71f97be",
        lambda row, _: str(row["question_id"]),
    ),
    "math-500": _Suite(
        "MATH-500",
        "math",
        500,
        "Competition mathematics problems scored by final boxed answer.",
        "test@6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be",
        lambda row, _: row["unique_id"],
    ),
    "mmmlu-zh-cn": _Suite(
        "MMMLU (Simplified Chinese)",
        "knowledge",
        14042,
        "OpenAI’s Simplified Chinese MMLU test questions across 57 subjects.",
        "ZH-CN/test@325a01dc3e173cac1578df94120499aaca2e2504",
        lambda row, _: row["id"],
    ),
    "medmcqa": _Suite(
        "MedMCQA",
        "medicine",
        4183,
        "Medical entrance exam questions from the labeled validation split.",
        "default/validation@91c6572c454088bf71b679ad90aa8dffcd0d5868",
        lambda row, _: row["id"],
    ),
    "mgsm": _Suite(
        "MGSM",
        "math",
        2750,
        "Grade-school math problems in 11 languages, scored by final integer.",
        "all/test@452a21ad3dae5668c06ceeac21ff073e1e40f9be",
        lambda row, _: row["id"],
    ),
}


def baseline_catalog() -> List[dict]:
    """Return the published split sizes and immutable data revisions."""
    return [
        {
            "id": suite_id,
            "name": suite.name,
            "category": suite.category,
            "count": suite.count,
            "description": suite.description,
            "version": suite.version,
        }
        for suite_id, suite in _SUITES.items()
    ]


def _read_rows(split: str, expected_count: int) -> List[dict]:
    rows = []
    total_bytes = 0
    with gzip.open(_DATA_DIR / f"{split}.jsonl.gz", "rb") as stream:
        while raw := stream.readline(_MAX_RECORD_BYTES + 1):
            if len(raw) > _MAX_RECORD_BYTES:
                raise ValueError(f"{split} contains an oversized benchmark record")
            total_bytes += len(raw)
            if total_bytes > _MAX_SPLIT_BYTES or len(rows) == expected_count:
                raise ValueError(f"{split} exceeds its benchmark split bounds")
            row = json.loads(raw)
            if not isinstance(row, dict):
                raise ValueError(f"{split} contains a malformed benchmark record")
            rows.append(row)
    if len(rows) != expected_count:
        raise ValueError(
            f"{split} contains {len(rows)} rows, expected {expected_count}"
        )
    return rows


def _gsm_answer(text: str) -> Optional[str]:
    match = _GSM_ANSWER.search(text)
    return match[1].replace(",", "") if match else None


def _mmlu_example(row: dict, cot: str) -> str:
    options = (option for option in row["options"] if option != "N/A")
    choices = "".join(
        f"{letter}. {option}\n" for letter, option in zip(_OPTIONS, options)
    )
    return f'Question: {row["question"]}\nOptions: {choices}Answer: {cot}\n\n'


def _mmlu_prefixes() -> dict[str, str]:
    examples = defaultdict(list)
    for row in _read_rows("mmlu-pro-validation", 70):
        examples[row["category"]].append(
            _mmlu_example(row, row["cot_content"].removeprefix("A: "))
        )
    if len(examples) != 14 or any(len(items) != 5 for items in examples.values()):
        raise ValueError("MMLU-Pro requires five validation examples for each subject")
    return {
        category: (
            f"The following are multiple choice questions (with answers) about {category}. "
            "Think step by step and then output the answer in the format of "
            '"The answer is (X)" '
            "at the end.\n\n" + "".join(items)
        )
        for category, items in examples.items()
    }


def _mmlu_answer(text: str) -> Optional[str]:
    # TIGER's API runner strips Markdown emphasis and tries these patterns in order.
    text = text.replace("**", "")
    match = re.search(r"answer is \(?([A-J])\)?", text) or re.search(
        r"(?m)^.*[aA]nswer:\s*([A-J])", text
    )
    if match:
        return match[1]
    choices = re.findall(r"\b[A-J]\b", text)
    return choices[-1] if choices else None


def _final_line(text: str) -> str:
    line = text.rstrip().splitlines()
    return (
        unicodedata.normalize("NFKC", line[-1]).replace("**", "").strip()
        if line
        else ""
    )


def _single_choice_answer(text: str) -> Optional[str]:
    line = _final_line(text)
    label, sep, value = line.partition(":")
    if sep and label.strip().casefold() in _CHOICE_LABELS:
        line = value.strip()
    match = _CHOICE_ANSWER.fullmatch(line) or _CHOICE_BOX.fullmatch(line)
    return match[1].upper() if match else None


def _mgsm_answer(text: str, language: str) -> Optional[str]:
    label, sep, value = _final_line(text).partition(":")
    if not sep or label.strip().casefold() != _MGSM_PROMPTS[language][0].casefold():
        return None
    match = _INTEGER_ANSWER.fullmatch(value.strip().replace("−", "-"))
    return str(int(match[1].replace(",", ""))) if match else None


def _case(
    suite_id: str, case_id: str, row: dict, mmlu_prefixes: dict[str, str]
) -> dict:
    metadata = {"version": _SUITES[suite_id].version}
    if suite_id == "ifeval":
        prompt = row["prompt"]
        reference = None
        metadata.update(
            instruction_ids=row["instruction_id_list"], kwargs=row["kwargs"]
        )
    elif suite_id == "gsm8k":
        prompt = (
            row["question"]
            + "\n\nSolve the problem. End with #### followed by a space "
            "and the numerical answer."
        )
        reference = _gsm_answer(row["answer"])
        if reference is None:
            raise ValueError(f"{case_id} has no GSM8K answer")
    elif suite_id == "mmlu-pro":
        category = row["category"]
        prompt = mmlu_prefixes[category] + _mmlu_example(
            row, "Let's think step by step."
        )
        reference = row["answer"]
        metadata.update(category=category)
    elif suite_id in {"mmmlu-zh-cn", "medmcqa"}:
        instruction = (
            "请选择最佳选项。最后一行写“答案：X”，其中 X 是 A、B、C 或 D。"
            if suite_id == "mmmlu-zh-cn"
            else "Choose the best option. End with “Answer: X”, where X is A, B, C, or D."
        )
        choices = "\n".join(
            f"{letter}) {choice}" for letter, choice in zip(_OPTIONS, row["choices"])
        )
        prompt = f'{instruction}\n\n{row["question"]}\n\n{choices}'
        reference = row["answer"]
        metadata.update(subject=row["subject"])
    elif suite_id == "mgsm":
        language = row["language"]
        _, instruction = _MGSM_PROMPTS[language]
        prompt = f'{instruction}\n\n{row["question"]}'
        reference = row["answer"]
        metadata.update(language=language)
    else:
        prompt = (
            row["problem"]
            + "\n\nSolve the problem and put the final answer in \\boxed{}."
        )
        reference = row["answer"]
        metadata.update(subject=row["subject"], level=row["level"])
    return {
        "id": case_id,
        "suite": suite_id,
        "messages": [{"role": "user", "content": prompt}],
        "reference": reference,
        "metadata": metadata,
    }


def _load_cases(suite_ids: List[str], sample_percent: float, seed: int) -> List[dict]:
    cases = []
    for suite_id in suite_ids:
        suite = _SUITES[suite_id]
        rows = _read_rows(suite_id, suite.count)
        indexed = [
            (f"{suite_id}:{suite.row_id(row, index)}", row)
            for index, row in enumerate(rows)
        ]
        if len({case_id for case_id, _ in indexed}) != suite.count:
            raise ValueError(f"{suite_id} contains duplicate benchmark case IDs")
        count = math.ceil(suite.count * sample_percent / 100)
        if count < suite.count:
            # A stable random ranking gives independent, nested samples for each suite.
            indexed.sort(
                key=lambda item: hashlib.sha256(f"{seed}:{item[0]}".encode()).digest()
            )
        prefixes = _mmlu_prefixes() if suite_id == "mmlu-pro" else {}
        cases.extend(
            _case(suite_id, case_id, row, prefixes) for case_id, row in indexed[:count]
        )
    return cases


async def load_baseline_cases(
    benchmark_ids: Sequence[str], sample_percent: float, seed: int
) -> List[dict]:
    """Load a seeded, without-replacement percentage of each selected test split."""
    suite_ids = list(dict.fromkeys(benchmark_ids))
    if not 0 < sample_percent <= 100:
        raise ValueError("sample_percent must be greater than 0 and at most 100")
    for suite_id in suite_ids:
        if suite_id not in _SUITES:
            raise ValueError(f"Unknown benchmark ID {suite_id!r}")
    return await asyncio.to_thread(_load_cases, suite_ids, sample_percent, seed)


def _last_boxed_answer(output: str) -> Optional[str]:
    last_box = None
    for box in _BOX.finditer(output):
        last_box = box
    if last_box is None:
        return None

    start = last_box.end()
    depth = 1
    for index in range(start, len(output)):
        if output[index] == "{":
            depth += 1
        elif output[index] == "}":
            depth -= 1
            if depth == 0:
                return output[start:index].strip() or None
    return None


def score_baseline_case(case: dict, output: str) -> dict[str, float]:
    """Return per-case scores on a 0–1 scale."""
    suite_id = case["suite"]
    if len(output) > _MAX_OUTPUT_CHARS:
        output = ""
    if suite_id == "ifeval":
        from gpustack.third_party.post_training_benchmarks.ifeval import score

        return score(case, output)
    if suite_id == "gsm8k":
        answer = _gsm_answer(output)
    elif suite_id == "mmlu-pro":
        answer = _mmlu_answer(output)
    elif suite_id in {"mmmlu-zh-cn", "medmcqa"}:
        answer = _single_choice_answer(output)
    elif suite_id == "mgsm":
        answer = _mgsm_answer(output, case["metadata"]["language"])
    elif suite_id == "math-500":
        from gpustack.third_party.post_training_benchmarks.math_grader import equivalent

        answer = _last_boxed_answer(output)
        return {
            "accuracy": float(
                answer is not None and equivalent(case["reference"], answer)
            )
        }
    else:
        raise ValueError(f"Unknown benchmark ID {suite_id!r}")
    return {"accuracy": float(answer is not None and answer == case["reference"])}
