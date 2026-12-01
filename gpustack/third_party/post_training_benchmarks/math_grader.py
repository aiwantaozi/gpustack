"""Normalized MATH matching and time-limited symbolic answer verification."""

import json
import re
import subprocess
import sys

from .math_normalize import normalize_answer

_MAX_SYMBOLIC_ANSWER = 512
_SYMBOLIC_TIMEOUT = 4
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

    # Algebraic simplification on model text can take unbounded time.
    try:
        result = subprocess.run(
            [sys.executable, "-m", __name__],
            input=json.dumps([gold, prediction]),
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=_SYMBOLIC_TIMEOUT,
            check=True,
        )
    except subprocess.TimeoutExpired:
        return False
    return result.stdout == "1\n"


def _verify(gold: str, prediction: str) -> bool:
    from math_verify import LatexExtractionConfig, parse, verify

    # Only use the ANTLR LaTeX grammar for untrusted model text. The parent reaps
    # the subprocess if the parser or symbolic comparison exceeds its deadline.
    options = {
        "extraction_config": (LatexExtractionConfig(),),
        "fallback_mode": "no_fallback",
        "parsing_timeout": None,
    }
    parsed_gold = parse(f"${gold}$", **options)
    parsed_prediction = parse(f"${prediction}$", **options)
    return verify(parsed_gold, parsed_prediction, timeout_seconds=None)


if __name__ == "__main__":
    print(int(_verify(*json.load(sys.stdin))))
