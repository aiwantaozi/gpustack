"""Stage a LoRA artifact and run deterministic, paired held-out scoring."""

import asyncio
import json
import os
import re
import shutil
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

from gpustack.api.exceptions import ConflictException, InvalidException
from gpustack.gateway.utils import router_header_key
from gpustack.schemas.post_training import PostTrainingDataset, TrainingRecord

CANDIDATE_WORKER_LABEL = "post-training-candidates"
MINIMUM_CASES = 20
MAXIMUM_CASES = 200
MAX_OUTPUT_TOKENS = 64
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


def held_out_cases(
    dataset: PostTrainingDataset, recipe: str | None = None
) -> list[HeldOutCase]:
    rows = dataset.evaluation_rows
    if not MINIMUM_CASES <= len(rows) <= MAXIMUM_CASES:
        raise InvalidException(
            message=f"Provide {MINIMUM_CASES} to {MAXIMUM_CASES} held-out evaluation rows"
        )
    seen = {
        _prompt_fingerprint(_without_completion(row["messages"]))
        for row in dataset.rows + dataset.validation_rows
    }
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
        if fingerprint in seen:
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
            complete, case.messages, case.expected, case.facts
        )
    if method == "preference":
        return await _evaluate_preference(complete, case)
    max_tokens = {
        "text": MAX_OUTPUT_TOKENS,
        "json": MAX_OUTPUT_TOKENS,
        "numeric": _NUMERIC_OUTPUT_TOKENS,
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
        if not isinstance(body, dict) or body.get("model") != runtime.served_name:
            raise ValueError("Worker returned an unexpected served model")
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
    report = await _grade_case(complete, case, method)
    return {
        **report,
        "method": method,
        "latency_ms": round((perf_counter() - start) * 1000, 3),
        "metrics": {**report["metrics"], **usage_totals},
    }


async def score_cases(runtime: ScoringInstance, cases: list[HeldOutCase]) -> list[dict]:
    headers = {
        "Authorization": f"Bearer {runtime.registration_token}",
        router_header_key: runtime.registry_name,
    }
    limits = httpx.Limits(max_connections=4, max_keepalive_connections=4)
    try:
        async with (
            asyncio.timeout(180),
            httpx.AsyncClient(
                limits=limits, timeout=45, trust_env=False, follow_redirects=False
            ) as client,
        ):

            reports = []
            for index in range(0, len(cases), 4):
                tasks = [
                    asyncio.create_task(_predict(client, runtime, headers, case))
                    for case in cases[index : index + 4]
                ]
                try:
                    reports.extend(await asyncio.gather(*tasks))
                finally:
                    for task in tasks:
                        task.cancel()
                    await asyncio.gather(*tasks, return_exceptions=True)
            return reports
    except (
        httpx.HTTPError,
        TimeoutError,
        KeyError,
        IndexError,
        TypeError,
        ValueError,
    ) as exc:
        raise ConflictException(
            message="Held-out comparison could not complete on the selected inference Worker"
        ) from exc
