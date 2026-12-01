"""Stage a LoRA artifact and run deterministic, paired held-out scoring."""

import asyncio
import json
import os
import re
import shutil
from dataclasses import dataclass, field
from hashlib import file_digest, sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZipFile

import httpx

from gpustack.api.exceptions import ConflictException, InvalidException
from gpustack.gateway.utils import router_header_key
from gpustack.schemas.post_training import PostTrainingDataset, TrainingRecord

CANDIDATE_WORKER_LABEL = "post-training-candidates"
MINIMUM_CASES = 20
MAXIMUM_CASES = 200
MAX_OUTPUT_TOKENS = 64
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
                raise ValueError(f"Invalid artifact member {name}")
            with (
                bundle.open(contents[0]) as source,
                (adapter / name).open("xb") as target,
            ):
                shutil.copyfileobj(source, target)
            (adapter / name).chmod(0o444)
    configuration = json.loads((adapter / _ADAPTER_CONFIG).read_bytes())
    if not isinstance(configuration, dict) or configuration.get("peft_type") != "LORA":
        raise ValueError("A PEFT LoRA adapter is required")
    if configuration.get("base_model_name_or_path") != model_id:
        raise ValueError("The adapter trained base does not match this job")
    rank = configuration.get("r")
    if type(rank) is not int or not 1 <= rank <= 512:
        raise ValueError("Invalid LoRA rank")
    revision = configuration.get("revision")
    if revision is not None and (
        not isinstance(revision, str) or not re.fullmatch(r"[0-9a-f]{40}", revision)
    ):
        raise ValueError("A Hugging Face adapter must record an immutable revision")
    return revision


def stage_adapter(
    *, root: Path, job_id: int, attempt: int, model_id: str, archive: Path
) -> StagedAdapter:
    """Read a committed archive. Materialize only the two inert vLLM inputs."""
    try:
        artifact_sha256 = file_sha256(archive)
        destination = root / str(job_id) / f"{attempt}-{artifact_sha256}"
        destination.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".candidate-", dir=destination.parent) as temp:
            adapter = Path(temp) / "adapter"
            adapter.mkdir(mode=0o755)
            revision = _extract_adapter(archive, adapter, model_id)
            adapter_sha256 = adapter_fingerprint(adapter)
            if destination.exists():
                if adapter_fingerprint(destination) != adapter_sha256:
                    raise ConflictException(message="The staged adapter was modified")
            else:
                adapter.rename(destination)
        return StagedAdapter(destination, artifact_sha256, adapter_sha256, revision)
    except (BadZipFile, OSError, RuntimeError, ValueError) as exc:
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


def held_out_cases(dataset: PostTrainingDataset) -> list[HeldOutCase]:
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
        expected = row["answer"] or (
            row["messages"][-1]["content"] if messages != row["messages"] else ""
        )
        if not messages or messages[-1]["role"] != "user" or not expected.strip():
            raise InvalidException(
                message=f"Evaluation row {index} needs a user prompt and reference answer"
            )
        fingerprint = _prompt_fingerprint(messages)
        if fingerprint in seen:
            raise InvalidException(
                message=f"Evaluation row {index} repeats a prompt in one of the dataset splits"
            )
        seen.add(fingerprint)
        cases.append(HeldOutCase(messages, expected.strip()))
    return cases


def case_digest(cases: list[HeldOutCase]) -> str:
    return document_digest(
        [{"messages": row.messages, "expected": row.expected} for row in cases]
    )


def _strict_json_object(value: str) -> dict | None:
    def unique_pairs(pairs):
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError("JSON contains duplicate keys")
        return result

    try:
        result = json.loads(value, object_pairs_hook=unique_pairs)
        return result if isinstance(result, dict) else None
    except ValueError:
        return None


def matches_reference(response: str, expected: str) -> bool:
    response = response.strip()
    expected_object = _strict_json_object(expected)
    if expected_object is None:
        return response == expected
    return document_digest(_strict_json_object(response)) == document_digest(
        expected_object
    )


@dataclass(frozen=True)
class ScoringInstance:
    endpoint: httpx.URL
    registry_name: str
    registration_token: str = field(repr=False)
    served_name: str
    generation: str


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

            async def predict(case: HeldOutCase) -> dict:
                result = await client.post(
                    runtime.endpoint,
                    headers=headers,
                    json=dict(
                        model=runtime.served_name,
                        messages=case.messages,
                        max_tokens=MAX_OUTPUT_TOKENS,
                        temperature=0,
                        seed=0,
                        stream=False,
                    ),
                )
                result.raise_for_status()
                body = result.json()
                answer = body["choices"][0]["message"]["content"]
                if not isinstance(answer, str) or len(answer) > 16384:
                    raise ValueError("Invalid completion")
                if body.get("model") != runtime.served_name:
                    raise ValueError("Worker returned an unexpected served model")
                return {
                    "output": answer,
                    "correct": matches_reference(answer, case.expected),
                }

            reports = []
            for index in range(0, len(cases), 4):
                tasks = [
                    asyncio.create_task(predict(case))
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
