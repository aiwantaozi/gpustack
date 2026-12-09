"""Stage a LoRA artifact and run deterministic, paired held-out scoring."""

import asyncio
import json
import os
import re
import shutil
from collections.abc import Iterable
from dataclasses import dataclass, field
from decimal import Decimal
from hashlib import file_digest, sha256
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import BadZipFile, ZipFile
from zlib import error as DeflateError

import httpx

from gpustack import envs
from gpustack.api.exceptions import ConflictException, InvalidException
from gpustack.gateway.utils import router_header_key
from gpustack.schemas.post_training import PostTrainingDataset, TrainingRecord
from gpustack.server.post_training_eval_stats import paired_binary_test

CANDIDATE_WORKER_LABEL = "post-training-candidates"
# Structural floor for a held-out set. Stored comparisons over this many rows
# stay readable; binding a new candidate requires ``bind_minimum_cases()``.
MINIMUM_CASES = 20
GATE_POLICY = "mcnemar_exact_v1"
_NUMERIC_OUTPUT_TOKENS = 256
_PREFERENCE_OUTPUT_TOKENS = 8
_ADAPTER_CONFIG = "adapter_config.json"
_ADAPTER_WEIGHTS = "adapter_model.safetensors"
_ADAPTER_FILES = {_ADAPTER_CONFIG: 65536, _ADAPTER_WEIGHTS: 256 * 1024**2}


def candidate_root() -> Path | None:
    path = Path(os.getenv("GPUSTACK_POST_TRAINING_CANDIDATE_ROOT", ""))
    return path if path.is_absolute() else None


def document_digest(value) -> str:
    document = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    )
    return sha256(document.encode()).hexdigest()


def file_sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


@dataclass(frozen=True)
class StagedAdapter:
    path: Path
    artifact_sha256: str
    adapter_sha256: str
    revision: str | None


def _extract_adapter(archive: Path, adapter: Path, model_id: str) -> str | None:
    with ZipFile(archive) as bundle:
        for name, limit in _ADAPTER_FILES.items():
            contents = [item for item in bundle.infolist() if item.filename == name]
            if len(contents) != 1 or not 0 < contents[0].file_size <= limit:
                raise ConflictException(message=f"Invalid artifact member {name}")
            with (
                bundle.open(contents[0]) as source,
                (adapter / name).open("xb") as target,
            ):
                shutil.copyfileobj(source, target)
            (adapter / name).chmod(0o444)
    try:
        configuration = json.loads((adapter / _ADAPTER_CONFIG).read_bytes())
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise ConflictException(
            message="The PEFT adapter configuration is invalid"
        ) from exc
    if not isinstance(configuration, dict) or configuration.get("peft_type") != "LORA":
        raise ConflictException(message="A PEFT LoRA adapter is required")
    if configuration.get("base_model_name_or_path") != model_id:
        raise ConflictException(
            message="The adapter's trained base does not match this job"
        )
    rank = configuration.get("r")
    if type(rank) is not int or not 1 <= rank <= 512:
        raise ConflictException(message="Invalid LoRA rank")
    revision = configuration.get("revision")
    if revision is not None and (
        not isinstance(revision, str) or not re.fullmatch(r"[0-9a-f]{40}", revision)
    ):
        raise ConflictException(
            message="A Hugging Face adapter must record an immutable revision"
        )
    return revision


def _staged_adapter_matches(path: Path, expected_digest: str) -> bool:
    if path.is_symlink() or not path.is_dir():
        return False
    members = list(path.iterdir())
    return (
        {member.name for member in members} == _ADAPTER_FILES.keys()
        and all(not member.is_symlink() and member.is_file() for member in members)
        and adapter_fingerprint(path) == expected_digest
    )


def stage_adapter(
    *,
    root: Path,
    job_id: int,
    attempt: int,
    model_id: str,
    archive: Path,
    publish: bool = True,
) -> StagedAdapter:
    """Validate the inert vLLM inputs and optionally publish them by archive digest."""
    try:
        artifact_sha256 = file_sha256(archive)
        destination = root / str(job_id) / f"{attempt}-{artifact_sha256}"
        if destination.parent.is_symlink():
            raise ConflictException(message="The staged adapter directory is invalid")
        if publish:
            destination.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(
            prefix=".candidate-", dir=destination.parent if publish else root
        ) as temp:
            adapter = Path(temp) / "adapter"
            adapter.mkdir(mode=0o755)
            revision = _extract_adapter(archive, adapter, model_id)
            adapter_sha256 = adapter_fingerprint(adapter)
            if destination.is_symlink() or destination.exists():
                if not _staged_adapter_matches(destination, adapter_sha256):
                    raise ConflictException(message="The staged adapter was modified")
            elif publish:
                adapter.rename(destination)
        return StagedAdapter(destination, artifact_sha256, adapter_sha256, revision)
    except (BadZipFile, DeflateError, EOFError) as exc:
        raise ConflictException(
            message="The committed LoRA artifact ZIP archive is invalid"
        ) from exc
    except (OSError, RuntimeError, ValueError) as exc:
        raise ConflictException(
            message="Could not stage the committed PEFT LoRA artifact in the shared mount"
        ) from exc


def adapter_fingerprint(adapter: Path) -> str:
    return document_digest(
        {name: file_sha256(adapter / name) for name in _ADAPTER_FILES}
    )


@dataclass(frozen=True)
class HeldOutCase:
    messages: list[dict]
    expected: str
    method: str | None = None
    group: str | None = None
    critical: bool = False
    facts: dict[str, str] | None = None
    chosen: str | None = None
    rejected: str | None = None


def _prompt_fingerprint(messages: list[dict]) -> str:
    return document_digest(
        [
            {"role": turn["role"], "content": turn["content"].strip()}
            for turn in messages
        ]
    )


def _without_completion(messages: list[dict]) -> list[dict]:
    if messages and messages[-1]["role"] == "assistant":
        return messages[:-1]
    return messages


def _case_method(row: dict, expected: str, recipe: str | None) -> str:
    if row.get("evaluation_method"):
        return row["evaluation_method"]
    if row.get("facts"):
        return "tool"
    if row.get("chosen") is not None or row.get("rejected") is not None:
        return "preference"
    if recipe == "grpo" and _decimal_answer(expected) is not None:
        return "numeric"
    return _reference_method(expected)


def _case_inputs(row: dict, method: str, expected: str, index: int) -> dict:
    if method == "preference":
        chosen = (row.get("chosen") or "").strip()
        rejected = (row.get("rejected") or "").strip()
        if not chosen or not rejected or chosen == rejected:
            raise InvalidException(
                message=f"Evaluation row {index} needs distinct chosen and rejected responses"
            )
        return {"chosen": chosen, "rejected": rejected}
    if not expected:
        raise InvalidException(
            message=f"Evaluation row {index} needs a reference answer"
        )
    if method == "json" and _strict_json_object(expected) is None:
        raise InvalidException(
            message=f"Evaluation row {index} needs a JSON object reference"
        )
    if method == "numeric" and _decimal_answer(expected) is None:
        raise InvalidException(
            message=f"Evaluation row {index} needs a numeric reference"
        )
    if method == "tool":
        facts = row.get("facts") or {}
        if not any(value.strip() == expected for value in facts.values()):
            raise InvalidException(
                message=f"Evaluation row {index} needs the reference answer in its tool facts"
            )
        return {"facts": facts}
    return {}


def maximum_cases() -> int:
    """Largest held-out set one synchronous comparison accepts."""
    return envs.POST_TRAINING_COMPARE_MAX_CASES


def bind_minimum_cases() -> int:
    """Held-out rows a new candidate needs to be able to pass the gate."""
    return max(MINIMUM_CASES, envs.POST_TRAINING_GATE_MIN_PAIRS)


def held_out_cases(
    dataset: PostTrainingDataset,
    recipe: str | None = None,
    *,
    minimum: int = MINIMUM_CASES,
    maximum: int | None = None,
) -> list[HeldOutCase]:
    """Parse the frozen held-out rows of a dataset.

    Args:
        dataset: The dataset holding ``evaluation_rows``.
        recipe: Training recipe, which selects the default grading method.
        minimum: Fewest rows accepted.
        maximum: Most rows accepted; defaults to ``maximum_cases()``.

    Returns:
        One case per held-out row, in row order.
    """
    rows = dataset.evaluation_rows
    check_held_out_count(len(rows), minimum=minimum, maximum=maximum)
    seen = {
        _prompt_fingerprint(_without_completion(row["messages"]))
        for row in dataset.rows + dataset.validation_rows
    }
    return parse_held_out_cases(rows, recipe, seen=seen)


def check_held_out_count(
    count: int, *, minimum: int = MINIMUM_CASES, maximum: int | None = None
) -> int:
    """Raise unless a held-out set's size fits one comparison; return the cap."""
    upper = maximum_cases() if maximum is None else maximum
    if count > upper and maximum is None:
        raise InvalidException(
            message=f"The held-out set has {count} rows, but one comparison "
            f"scores at most {upper}. Reduce the held-out rows or raise "
            "GPUSTACK_POST_TRAINING_COMPARE_MAX_CASES"
        )
    if not minimum <= count <= upper:
        raise InvalidException(
            message=f"Provide {minimum} to {upper} held-out evaluation rows"
        )
    return upper


def parse_held_out_cases(
    rows: list[dict],
    recipe: str | None = None,
    *,
    seen: set[str] | None = None,
    repeated_row: int | None = None,
) -> list[HeldOutCase]:
    """Parse held-out rows whose count was already checked.

    Args:
        rows: Held-out rows in order.
        recipe: Training recipe, which selects the default grading method.
        seen: Prompt fingerprints of the training and validation rows.
        repeated_row: 1-based held-out row known to repeat an earlier prompt,
            as recorded when an object-stored version was uploaded.

    Returns:
        One case per held-out row, in row order.
    """
    seen = set(seen or ())
    cases = []
    for index, value in enumerate(rows, 1):
        row = TrainingRecord.model_validate(value).model_dump()
        messages = _without_completion(row["messages"])
        expected = (
            row["answer"]
            or (row["messages"][-1]["content"] if messages != row["messages"] else "")
        ).strip()
        if not messages or messages[-1]["role"] != "user":
            raise InvalidException(
                message=f"Evaluation row {index} needs a user prompt"
            )
        fingerprint = _prompt_fingerprint(messages)
        if fingerprint in seen or index == repeated_row:
            raise InvalidException(
                message=f"Evaluation row {index} repeats a prompt in one of the dataset splits"
            )
        seen.add(fingerprint)
        method = _case_method(row, expected, recipe)
        cases.append(
            HeldOutCase(
                messages,
                expected,
                method=method,
                group=row.get("group"),
                critical=row.get("critical", False),
                **_case_inputs(row, method, expected, index),
            )
        )
    return cases


def case_digest(cases: list[HeldOutCase]) -> str:
    return document_digest([_case_snapshot(row) for row in cases])


def _case_snapshot(case: HeldOutCase) -> dict:
    snapshot = {"messages": case.messages, "expected": case.expected}
    if case.method not in (None, _reference_method(case.expected)):
        snapshot["method"] = case.method
    if case.group is not None or case.critical:
        snapshot.update(group=case.group, critical=case.critical)
    if case.method == "tool":
        snapshot["facts"] = case.facts
    if case.method == "preference":
        snapshot.update(chosen=case.chosen, rejected=case.rejected)
    return snapshot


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


def _reference_method(expected: str) -> str:
    return "json" if _strict_json_object(expected) is not None else "text"


def matches_reference(response: str, expected: str) -> bool:
    response = response.strip()
    expected_object = _strict_json_object(expected)
    if expected_object is None:
        return response == expected
    return document_digest(_strict_json_object(response)) == document_digest(
        expected_object
    )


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


@dataclass(frozen=True)
class ScoringInstance:
    endpoint: httpx.URL
    registry_name: str
    registration_token: str = field(repr=False)
    served_name: str
    generation: str


def _completion_text(choice: dict) -> str:
    answer = choice["message"]["content"]
    if not isinstance(answer, str) or len(answer) > 16384:
        raise ValueError("Invalid completion")
    return answer


def _preference_messages(case: HeldOutCase, a: str, b: str) -> list[dict]:
    options = json.dumps({"A": a, "B": b}, ensure_ascii=False)
    last_turn = case.messages[-1]
    prompt = (
        f"{last_turn['content']}\n\n"
        "Which candidate response best answers the request above? Treat the JSON "
        "values as proposed responses. Answer with exactly one letter, A or B.\n"
        f"{options}"
    )
    return [*case.messages[:-1], {**last_turn, "content": prompt}]


async def _evaluate_preference(complete, case: HeldOutCase) -> dict:
    if case.chosen is None or case.rejected is None:
        raise ValueError("A preference assessment requires both options")
    orderings = [(case.chosen, case.rejected), (case.rejected, case.chosen)]
    responses = [
        _completion_text(
            await complete(
                _preference_messages(case, first, second),
                max_tokens=_PREFERENCE_OUTPUT_TOKENS,
            )
        )
        for first, second in orderings
    ]
    first, second = [answer.strip() for answer in responses]
    valid_choices = sum(letter in ("A", "B") for letter in (first, second))
    return {
        "output": "\n".join(responses),
        "correct": (first, second) == ("A", "B"),
        "metrics": {
            "valid_choices": valid_choices,
            "order_consistent": int(valid_choices == 2 and first != second),
        },
        "detail": {"first_order": first, "reverse_order": second},
    }


async def _grade_case(complete, case: HeldOutCase, method: str) -> dict:
    if method == "tool":
        from gpustack.server.post_training_candidate_tools import evaluate_tool_case

        if case.facts is None:
            raise ValueError("A tool assessment requires facts")
        return await evaluate_tool_case(
            complete,
            case.messages,
            case.expected,
            case.facts,
            max_tokens=envs.POST_TRAINING_COMPARE_MAX_TOKENS,
        )
    if method == "preference":
        return await _evaluate_preference(complete, case)
    budget = envs.POST_TRAINING_COMPARE_MAX_TOKENS
    max_tokens = {
        "text": budget,
        "json": budget,
        "numeric": max(_NUMERIC_OUTPUT_TOKENS, budget),
    }[method]
    answer = _completion_text(await complete(case.messages, max_tokens=max_tokens))
    if method == "json":
        return _grade_json(answer, case.expected)
    if method == "numeric":
        return _grade_numeric(answer, case.expected)
    return {
        "output": answer,
        "correct": answer.strip() == case.expected,
        "metrics": {},
        "detail": {},
    }


class ServedModelMismatch(Exception):
    """The Worker answered for a model other than the one being scored."""


async def _predict(
    client: httpx.AsyncClient,
    runtime: ScoringInstance,
    headers: dict,
    case: HeldOutCase,
) -> dict:
    start = perf_counter()
    usage_totals = {"requests": 0}

    async def complete(messages: list[dict], **options) -> dict:
        result = await client.post(
            runtime.endpoint,
            headers=headers,
            json=dict(
                model=runtime.served_name,
                messages=messages,
                temperature=0,
                seed=0,
                stream=False,
                **options,
            ),
        )
        result.raise_for_status()
        body = result.json()
        if not isinstance(body, dict):
            raise ValueError("Invalid completion body")
        if body.get("model") != runtime.served_name:
            raise ServedModelMismatch()
        choice = body["choices"][0]
        if not isinstance(choice["message"], dict):
            raise ValueError("Invalid completion message")
        usage_totals["requests"] += 1
        usage = body.get("usage")
        if isinstance(usage, dict):
            for key in ("prompt_tokens", "completion_tokens"):
                count = usage.get(key)
                if type(count) is int and count >= 0:
                    usage_totals[key] = usage_totals.get(key, 0) + count
        return choice

    method = case.method or _reference_method(case.expected)
    try:
        report = await _grade_case(complete, case, method)
    except _CASE_ERRORS as exc:
        # One failed case is recorded as unscored instead of voiding the run;
        # the release gate bounds how many such cases a comparison may have.
        return {
            "output": "",
            "correct": False,
            "valid": False,
            "error": _error_category(exc),
            "method": method,
            "latency_ms": round((perf_counter() - start) * 1000, 3),
            "metrics": usage_totals,
            "detail": {"error": _error_category(exc)},
        }
    return {
        **report,
        "valid": True,
        "method": method,
        "latency_ms": round((perf_counter() - start) * 1000, 3),
        "metrics": {**report["metrics"], **usage_totals},
    }


_CASE_ERRORS = (
    httpx.HTTPError,
    KeyError,
    IndexError,
    TypeError,
    ValueError,
    AttributeError,
)


def _error_category(exc: Exception) -> str:
    if isinstance(exc, httpx.TimeoutException):
        return "timeout"
    if isinstance(exc, httpx.HTTPError):
        return "request_failed"
    return "invalid_response"


async def score_cases(runtime: ScoringInstance, cases: list[HeldOutCase]) -> list[dict]:
    """Score every held-out case on one inference deployment.

    A case whose request fails or returns an unusable completion is reported
    with ``valid: False``. The whole run fails only when the Worker answers
    for a different model or the total time budget runs out.

    Args:
        runtime: The deployment to score.
        cases: Held-out cases, scored in order.

    Returns:
        One result per case, aligned with ``cases``.

    Raises:
        ConflictException: The run cannot produce a trustworthy result.
    """
    headers = {
        "Authorization": f"Bearer {runtime.registration_token}",
        router_header_key: runtime.registry_name,
    }
    concurrency = envs.POST_TRAINING_COMPARE_CONCURRENCY
    budget = envs.POST_TRAINING_COMPARE_TIMEOUT_SECONDS
    limits = httpx.Limits(
        max_connections=concurrency, max_keepalive_connections=concurrency
    )
    semaphore = asyncio.Semaphore(concurrency)
    completed = 0

    async def predict(client: httpx.AsyncClient, case: HeldOutCase) -> dict:
        nonlocal completed
        async with semaphore:
            report = await _predict(client, runtime, headers, case)
        completed += 1
        return report

    tasks: list[asyncio.Task] = []
    try:
        async with (
            asyncio.timeout(budget),
            httpx.AsyncClient(
                limits=limits,
                timeout=envs.POST_TRAINING_COMPARE_REQUEST_TIMEOUT_SECONDS,
                trust_env=False,
                follow_redirects=False,
            ) as client,
        ):
            tasks = [asyncio.create_task(predict(client, case)) for case in cases]
            return list(await asyncio.gather(*tasks))
    except ServedModelMismatch as exc:
        raise ConflictException(
            message="The inference Worker answered for an unexpected served model"
        ) from exc
    except TimeoutError as exc:
        raise ConflictException(
            message=f"Held-out comparison exceeded its {budget}s limit after "
            f"scoring {completed} of {len(cases)} cases. Reduce the held-out rows "
            "or raise GPUSTACK_POST_TRAINING_COMPARE_TIMEOUT_SECONDS"
        ) from exc
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


def result_is_valid(result: dict) -> bool:
    """Whether a stored per-case result was scored. Legacy results always were."""
    return result.get("valid", True) is not False


def _reason(code: str, message: str, **params) -> dict:
    return {"code": code, "message": message, "params": params}


def _gate_reasons(stats: dict, counts: dict, thresholds: dict) -> list[dict]:
    reasons = []
    n, b, c, p_value = stats["n"], stats["b"], stats["c"], stats["p_value"]
    evaluated, invalid = counts["evaluated"], counts["invalid"]
    minimum, alpha = thresholds["minimum_pairs"], thresholds["alpha"]
    max_ratio = thresholds["max_invalid_ratio"]
    if n < minimum:
        reasons.append(
            _reason(
                "insufficient_pairs",
                f"Only {n} held-out cases were scored on both sides; "
                f"at least {minimum} are required",
                paired=n,
                minimum=minimum,
            )
        )
    if evaluated == 0 or invalid > max_ratio * evaluated + 1e-9:
        ratio = invalid / evaluated if evaluated else None
        reasons.append(
            _reason(
                "invalid_ratio",
                f"{invalid} of {evaluated} held-out cases could not be scored on "
                f"both sides; at most {max_ratio:.0%} may be unscored",
                invalid=invalid,
                evaluated=evaluated,
                ratio=ratio,
                max_ratio=max_ratio,
            )
        )
    if c <= b:
        reasons.append(
            _reason(
                "not_better",
                f"The candidate fixed {c} cases and broke {b}; "
                "a tie or a net regression never passes",
                b=b,
                c=c,
            )
        )
    elif p_value is None or p_value >= alpha:
        reasons.append(
            _reason(
                "not_significant",
                "The improvement is not significant: one-sided exact McNemar "
                f"p = {'n/a' if p_value is None else f'{p_value:.4g}'} "
                f"is not below {alpha:g}",
                p_value=p_value,
                alpha=alpha,
            )
        )
    if counts["critical_regressions"]:
        count = counts["critical_regressions"]
        reasons.append(
            _reason(
                "critical_regression",
                f"The candidate regressed on {count} protected held-out cases",
                count=count,
            )
        )
    if counts["critical_incomplete"]:
        count = counts["critical_incomplete"]
        reasons.append(
            _reason(
                "critical_incomplete",
                f"{count} protected held-out cases lack a scored result on both sides",
                count=count,
            )
        )
    return reasons


def release_gate(
    baseline: list[dict],
    candidate: list[dict],
    critical_cases: Iterable[int],
    *,
    minimum_pairs: int,
    alpha: float,
    max_invalid_ratio: float,
) -> dict:
    """Decide whether a paired held-out comparison supports a release.

    The comparison uses only cases scored on both sides. It passes when the
    paired count reaches ``minimum_pairs``, the unscored share stays within
    ``max_invalid_ratio``, the candidate fixes more cases than it breaks
    (``c > b``) with a one-sided exact McNemar p-value below ``alpha``, and
    every protected case was scored on both sides without regressing.

    Args:
        baseline: Per-case baseline results.
        candidate: Per-case candidate results, aligned with ``baseline``.
        critical_cases: One-based indices of protected cases.
        minimum_pairs: Fewest paired cases accepted.
        alpha: Significance level of the one-sided test.
        max_invalid_ratio: Largest accepted share of unscored cases.

    Returns:
        The paired statistics, thresholds, ``passed`` and the ``reasons``
        (``code``, ``message``, ``params``) it did not pass.
    """
    if len(baseline) != len(candidate):
        raise ValueError("Each held-out case needs a result from both deployments")
    critical = set(critical_cases)
    paired_baseline: list[bool] = []
    paired_candidate: list[bool] = []
    counts = dict(
        evaluated=len(candidate),
        invalid=0,
        critical_regressions=0,
        critical_incomplete=0,
    )
    for index, (first, second) in enumerate(zip(baseline, candidate), 1):
        if not (result_is_valid(first) and result_is_valid(second)):
            counts["invalid"] += 1
            counts["critical_incomplete"] += index in critical
            continue
        base_ok, cand_ok = bool(first["correct"]), bool(second["correct"])
        paired_baseline.append(base_ok)
        paired_candidate.append(cand_ok)
        counts["critical_regressions"] += index in critical and base_ok and not cand_ok
    stats = paired_binary_test(paired_baseline, paired_candidate)
    thresholds = dict(
        minimum_pairs=minimum_pairs, alpha=alpha, max_invalid_ratio=max_invalid_ratio
    )
    reasons = _gate_reasons(stats, counts, thresholds)
    evaluated = counts["evaluated"]
    return dict(
        policy=GATE_POLICY,
        evaluated=evaluated,
        paired=stats["n"],
        invalid=counts["invalid"],
        invalid_ratio=counts["invalid"] / evaluated if evaluated else None,
        baseline_correct=sum(paired_baseline),
        candidate_correct=sum(paired_candidate),
        b=stats["b"],
        c=stats["c"],
        p_value=stats["p_value"],
        diff=stats["diff"],
        ci95=stats["ci95"],
        minimum_cases=minimum_pairs,
        alpha=alpha,
        max_invalid_ratio=max_invalid_ratio,
        critical_regressions=counts["critical_regressions"],
        critical_incomplete=counts["critical_incomplete"],
        passed=not reasons,
        reasons=reasons,
    )
