"""Strict and loose scoring from Google's IFEval evaluation protocol."""

from .ifeval_registry import INSTRUCTION_DICT


def _response_variants(output: str) -> list[str]:
    lines = output.split("\n")
    stripped = [
        "\n".join(lines[1:]).strip(),
        "\n".join(lines[:-1]).strip(),
        "\n".join(lines[1:-1]).strip(),
    ]
    variants = [output, output.replace("*", ""), *stripped]
    variants.extend(text.replace("*", "") for text in stripped)
    return [text for text in dict.fromkeys(variants) if text.strip()]


def score(case: dict, output: str) -> dict[str, float]:
    """Score each supplied instruction against the strict and loose variants."""
    metadata = case["metadata"]
    variants = _response_variants(output)
    prompt = next(
        message["content"]
        for message in reversed(case["messages"])
        if message["role"] == "user"
    )
    strict = []
    loose = []
    for instruction_id, kwargs in zip(
        metadata["instruction_ids"], metadata["kwargs"], strict=True
    ):
        checker = INSTRUCTION_DICT[instruction_id](instruction_id)
        checker.build_description(**kwargs)
        args = checker.get_instruction_args()
        if args and "prompt" in args:
            checker.build_description(prompt=prompt)
        followed = bool(output.strip() and checker.check_following(output))
        strict.append(followed)
        loose.append(
            followed or any(checker.check_following(text) for text in variants[1:])
        )

    strict_prompt = float(all(strict))
    return {
        "accuracy": strict_prompt,
        "prompt_level_strict_accuracy": strict_prompt,
        "prompt_level_loose_accuracy": float(all(loose)),
        "instruction_level_strict_accuracy": sum(strict) / len(strict),
        "instruction_level_loose_accuracy": sum(loose) / len(loose),
    }
