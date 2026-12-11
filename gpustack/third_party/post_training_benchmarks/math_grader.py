"""Normalized MATH matching and symbolic answer verification."""

import re

from .math_normalize import normalize_answer

_MAX_SYMBOLIC_ANSWER = 512
_INTEGER = re.compile(r"[+-]?[0-9]+")


def equivalent(reference: str, answer: str) -> bool:
    """Compare a final boxed answer with the published reference expression."""
    gold = normalize_answer(reference)
    prediction = normalize_answer(answer)
    if not prediction:
        return False
    if gold == prediction:
        return True
    if (
        max(len(gold), len(prediction)) > _MAX_SYMBOLIC_ANSWER
        or "$" in gold + prediction
    ):
        return False
    if _INTEGER.fullmatch(gold) and _INTEGER.fullmatch(prediction):
        return int(gold) == int(prediction)

    return _verify(gold, prediction)


def _verify(gold: str, prediction: str) -> bool:
    from math_verify import LatexExtractionConfig, parse, verify

    # Only use the ANTLR LaTeX grammar for model text. The scoring sandbox
    # enforces the deadline for parsing and symbolic comparison.
    options = {
        "extraction_config": (LatexExtractionConfig(),),
        "fallback_mode": "no_fallback",
        "parsing_timeout": None,
    }
    parsed_gold = parse(f"${gold}$", **options)
    parsed_prediction = parse(f"${prediction}$", **options)
    return verify(parsed_gold, parsed_prediction, timeout_seconds=None)
