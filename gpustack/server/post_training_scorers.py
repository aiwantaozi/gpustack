"""Pure scorers for post-training evaluation and candidate comparisons."""

import json
import re
from decimal import Decimal
from hashlib import sha256
from math import isfinite


def document_digest(value) -> str:
    document = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    )
    return sha256(document.encode()).hexdigest()


def _strict_json_object(value: str) -> dict | None:
    def unique_pairs(pairs):
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError("JSON contains duplicate keys")
        return result

    def finite_number(text):
        number = float(text)
        if not isfinite(number):
            raise ValueError("JSON numbers must be finite")
        return number

    try:
        result = json.loads(
            value,
            object_pairs_hook=unique_pairs,
            parse_constant=finite_number,
            parse_float=finite_number,
        )
        return result if isinstance(result, dict) else None
    except (ValueError, RecursionError):
        return None


_DECIMAL = re.compile(
    r"[+-]?(?:[0-9]{1,256}(?:\.[0-9]{0,256})?|\.[0-9]{1,256})(?:[eE][+-]?[0-9]{1,3})?"
)
_FINAL_BOX = re.compile(r"\\boxed\s*\{([^{}]*)\}\s*(?:\\[)\]]|\${1,2})?\s*\.?$")


def _decimal_answer(answer: str) -> Decimal | None:
    value = answer.strip()
    box = _FINAL_BOX.search(value)
    if box is not None:
        value = box.group(1).strip()
    if _DECIMAL.fullmatch(value) is None:
        return None
    return Decimal(value)


def _grade_numeric(output: str, expected: str) -> dict:
    value = _decimal_answer(output)
    return {
        "output": output,
        "correct": value is not None and value == _decimal_answer(expected),
        "metrics": {"answer_extracted": int(value is not None)},
        "detail": {"extracted_answer": None if value is None else str(value)},
    }


def _grade_json(output: str, expected: str) -> dict:
    reference = _strict_json_object(expected)
    if reference is None:
        raise ValueError("A JSON assessment requires an object reference")
    value = _strict_json_object(output)
    actual = value if value is not None else {}
    missing = reference.keys() - actual.keys()
    unexpected = actual.keys() - reference.keys()
    common = reference.keys() & actual.keys()
    incorrect = {
        key
        for key in common
        if document_digest(reference[key]) != document_digest(actual[key])
    }
    correct = value is not None and not (missing or unexpected or incorrect)
    schema_valid = (
        value is not None
        and not (missing or unexpected)
        and all(type(actual[key]) is type(reference[key]) for key in common)
    )
    correct_fields = len(common - incorrect)
    return {
        "output": output,
        "correct": correct,
        "metrics": {
            "json_valid": int(value is not None),
            "schema_valid": int(schema_valid),
            "fields_correct": correct_fields,
            "fields_total": len(reference),
            "field_accuracy": (
                correct_fields / len(reference) if reference else float(correct)
            ),
        },
        "detail": {
            "missing_fields": sorted(missing),
            "unexpected_fields": sorted(unexpected),
            "incorrect_fields": sorted(incorrect),
        },
    }


def _custom_scores(output: str, reference: str, scorers: list[str]) -> dict[str, float]:
    scores = {}
    for scorer in scorers:
        if scorer == "text":
            scores[scorer] = float(output.strip() == reference)
        elif scorer == "numeric":
            scores[scorer] = float(_grade_numeric(output, reference)["correct"])
        else:
            scores[scorer] = float(_grade_json(output, reference)["correct"])
    return scores
