"""Validate uploaded dataset splits and store them as immutable versions."""

import asyncio
import hashlib
import json
import logging
import shutil
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from pydantic import ValidationError
from sqlalchemy import func
from sqlmodel import col, select
from sqlmodel.ext.asyncio.session import AsyncSession

from fastapi.responses import JSONResponse

from gpustack.api.exceptions import (
    ConflictException,
    HTTPException,
    InvalidException,
    ServiceUnavailableException,
)
from gpustack.config.config import get_global_config
from gpustack.schemas.post_training import (
    COLUMN_SPLITS,
    DATASET_VERSION_SPLITS,
    PostTrainingDataset,
    PostTrainingDatasetVersion,
    PostTrainingJob,
    TrainingRecord,
)
from gpustack.schemas.post_training_eval_tasks import PostTrainingEvaluationTask
from gpustack.server.object_store import ObjectStore, ObjectStoreError
from gpustack.server.post_training_candidates import (
    _prompt_fingerprint,
    _without_completion,
)
from gpustack.server.post_training_dataset_store import (
    RecipeFacts,
    inline_jsonl,
    prompt_chars,
    require_object_store,
)

logger = logging.getLogger(__name__)

MAX_UPLOAD_ERRORS = 20
# A TrainingRecord holds at most 64 messages of 16 KiB characters.
MAX_LINE_BYTES = 8 * 1024**2
ACTIVE_JOB_STATES = ("queued", "claimed", "running", "cancelling")
_ACTIVE_EVALUATION_STATES = ("queued", "running")


def upload_root() -> Path:
    """Scratch space for uploads, inside the server's data directory."""
    root = Path(get_global_config().data_dir) / "post-training-uploads"
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    return root


def make_upload_dir() -> Path:
    return Path(tempfile.mkdtemp(prefix="dataset-", dir=upload_root()))


async def remove_upload_dir(path: Path) -> None:
    await asyncio.to_thread(shutil.rmtree, path, True)


def object_key(prefix: str, dataset_id: int, sha256: str) -> str:
    """Content-addressed key of one split's JSONL object."""
    parts = [prefix.strip("/")] if prefix.strip("/") else []
    return "/".join([*parts, "datasets", str(dataset_id), f"{sha256}.jsonl"])


# --- Ingesting splits ----------------------------------------------------------


@dataclass
class SplitFile:
    path: Path
    sha256: str
    size_bytes: int
    row_count: int


@dataclass
class IngestResult:
    splits: dict[str, SplitFile] = field(default_factory=dict)
    facts: dict = field(default_factory=dict)
    errors: list[dict] = field(default_factory=list)


def _error_text(error: ValidationError) -> str:
    # Never include the input: a record may hold private training data.
    parts = []
    for item in error.errors(include_url=False, include_input=False)[:3]:
        location = ".".join(str(part) for part in item.get("loc", ())) or "record"
        parts.append(f"{location}: {item.get('msg', 'invalid value')}")
    return "; ".join(parts)


def _raw_lines(path: Path):
    """Yield ``(line_number, bytes | None)``; ``None`` marks an over-long line."""
    with path.open("rb") as stream:
        number = 0
        while True:
            line = stream.readline(MAX_LINE_BYTES + 1)
            if not line:
                return
            number += 1
            if len(line) > MAX_LINE_BYTES and not line.endswith(b"\n"):
                while line and not line.endswith(b"\n"):
                    line = stream.readline(MAX_LINE_BYTES)
                yield number, None
                continue
            yield number, line


def _parse_line(line: bytes) -> dict:
    try:
        text = line.decode("utf-8-sig" if line.startswith(b"\xef\xbb\xbf") else "utf-8")
    except UnicodeDecodeError:
        raise ValueError("is not valid UTF-8") from None
    try:
        value = json.loads(text)
    except json.JSONDecodeError as error:
        raise ValueError(f"is not valid JSON ({error.msg})") from None
    if not isinstance(value, dict):
        raise ValueError("must be a JSON object")
    try:
        return TrainingRecord.model_validate(value).model_dump(
            mode="json", exclude_none=True
        )
    except ValidationError as error:
        raise ValueError(_error_text(error)) from None


class _Ingest:
    """One pass over each uploaded split, computing everything a version stores."""

    def __init__(self, out_dir: Path):
        self.out_dir = out_dir
        self.result = IngestResult()
        self.recipes = RecipeFacts()
        self.max_chars = 0
        self.longest: dict[str, int] = {}
        self.longest_chars: dict[str, int] = {}
        self.evaluation_prompts: list[str] = []
        self.evaluation_set: set[str] = set()
        self.repeated: set[str] = set()

    def error(self, split: str, line: int, message: str) -> None:
        if len(self.result.errors) < MAX_UPLOAD_ERRORS:
            self.result.errors.append(
                {"split": split, "line": line, "message": message}
            )

    def _observe(self, split: str, row: dict, index: int) -> None:
        prompt = _without_completion(row["messages"])
        fingerprint = _prompt_fingerprint(prompt) if prompt else None
        if split == "evaluation":
            self.evaluation_prompts.append(fingerprint)
            if fingerprint is not None:
                self.evaluation_set.add(fingerprint)
            return
        if fingerprint is not None and fingerprint in self.evaluation_set:
            self.repeated.add(fingerprint)
        self.recipes.add(row, split, index)
        chars = prompt_chars(row)
        self.max_chars = max(self.max_chars, chars)
        if chars > self.longest_chars.get(split, -1):
            self.longest_chars[split] = chars
            self.longest[split] = index - 1

    def split(self, split: str, raw: Path) -> None:
        target = self.out_dir / f"{split}.jsonl"
        digest = hashlib.sha256()
        size = rows = 0
        with target.open("wb") as output:
            for number, line in _raw_lines(raw):
                if len(self.result.errors) >= MAX_UPLOAD_ERRORS:
                    return
                if line is None:
                    self.error(split, number, "line exceeds 8 MiB")
                    continue
                if not line.strip():
                    continue
                try:
                    row = _parse_line(line)
                except ValueError as error:
                    self.error(split, number, f"record {error}")
                    continue
                rows += 1
                self._observe(split, row, rows)
                if self.result.errors:
                    continue
                data = (
                    json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n"
                ).encode("utf-8")
                digest.update(data)
                size += len(data)
                output.write(data)
        if rows:
            self.result.splits[split] = SplitFile(
                target, digest.hexdigest(), size, rows
            )
        elif split == "train":
            self.error(split, 0, "the train split has no records")

    def finish(self) -> IngestResult:
        overlap = None
        seen: set[str] = set()
        for index, fingerprint in enumerate(self.evaluation_prompts, 1):
            if fingerprint is None:
                continue
            if fingerprint in self.repeated or fingerprint in seen:
                overlap = index
                break
            seen.add(fingerprint)
        self.result.facts = {
            "recipes": self.recipes.summary(),
            "max_chars": self.max_chars,
            "longest_rows": self.longest,
            "evaluation_overlap_row": overlap,
        }
        return self.result


def ingest_splits(raw: dict[str, Path], out_dir: Path) -> IngestResult:
    """Validate uploaded JSONL splits and write their normalized form.

    Runs in a worker thread. Each line is validated as a ``TrainingRecord``; at
    most ``MAX_UPLOAD_ERRORS`` errors are kept, each with its 1-based line
    number and without the line's content. Valid rows are re-serialized as
    compact JSONL; the SHA-256 and size describe exactly those bytes. The
    evaluation split is read first so training prompts repeating a held-out
    prompt are found in the same pass.

    Args:
        raw: Uploaded file per split name.
        out_dir: Directory for the normalized files.

    Returns:
        Split files, facts and errors.
    """
    ingest = _Ingest(out_dir)
    for split in ("evaluation", "train", "validation"):
        if split in raw:
            ingest.split(split, raw[split])
    return ingest.finish()


def write_inline_splits(rows_by_split: dict[str, list[dict]], out_dir: Path) -> dict:
    """Write JSON-submitted rows as JSONL files ready for ``ingest_splits``."""
    paths = {}
    for split, rows in rows_by_split.items():
        if rows:
            path = out_dir / f"submitted-{split}.jsonl"
            path.write_bytes(inline_jsonl(rows))
            paths[split] = path
    return paths


def raise_upload_errors(result: IngestResult) -> None:
    if result.errors:
        count = len(result.errors)
        more = "+" if count >= MAX_UPLOAD_ERRORS else ""
        first = result.errors[0]
        raise InvalidException(
            message=(
                f"The dataset has {count}{more} invalid records; first: "
                f"{first['split']} line {first['line']}: {first['message']}"
            ),
            details={"errors": result.errors},
        )


def upload_error_response(error: HTTPException) -> Optional[JSONResponse]:
    """Render record errors at the top level as ``errors`` for upload clients."""
    errors = (error.details or {}).get("errors")
    if errors is None:
        return None
    return JSONResponse(
        status_code=error.status_code,
        content={
            "code": error.status_code,
            "reason": error.reason,
            "message": error.message,
            "errors": errors,
            "details": error.details,
        },
    )


# --- Creating versions ---------------------------------------------------------


async def _store_split(store: ObjectStore, dataset_id: int, split: SplitFile) -> dict:
    key = object_key(store.prefix, dataset_id, split.sha256)
    try:
        existing = await store.head(key)
        if existing != split.size_bytes:
            await store.put_file(key, split.path)
    except ObjectStoreError as error:
        raise ServiceUnavailableException(message=str(error)) from None
    return {
        "key": key,
        "sha256": split.sha256,
        "size_bytes": split.size_bytes,
        "row_count": split.row_count,
    }


async def store_ingested(dataset_id: int, result: IngestResult) -> dict:
    """Upload each split unless an identical object already exists.

    Returns:
        The version's ``splits`` document.
    """
    store = require_object_store()
    return {
        split: await _store_split(store, dataset_id, result.splits[split])
        for split in DATASET_VERSION_SPLITS
        if split in result.splits
    }


def _inline_split_summary(rows: list[dict]) -> dict:
    data = inline_jsonl(rows)
    return {
        "sha256": hashlib.sha256(data).hexdigest(),
        "size_bytes": len(data),
        "row_count": len(rows),
    }


def _inline_facts(dataset: PostTrainingDataset) -> dict:
    recipes = RecipeFacts()
    longest: dict[str, int] = {}
    max_chars = 0
    for split, rows in (
        ("train", dataset.rows or []),
        ("validation", dataset.validation_rows or []),
    ):
        best = -1
        for index, row in enumerate(rows, 1):
            recipes.add(row, split, index)
            chars = prompt_chars(row)
            max_chars = max(max_chars, chars)
            if chars > best:
                best, longest[split] = chars, index - 1
    return {
        "recipes": recipes.summary(),
        "max_chars": max_chars,
        "longest_rows": longest,
        "evaluation_overlap_row": None,
    }


async def _next_version(session: AsyncSession, dataset: PostTrainingDataset) -> int:
    latest = await session.scalar(
        select(func.max(PostTrainingDatasetVersion.version)).where(
            PostTrainingDatasetVersion.dataset_id == dataset.id
        )
    )
    if latest is not None:
        return latest + 1
    if dataset.row_count or dataset.rows:
        # Keep the inline rows addressable as v1 before the first upload.
        session.add(
            PostTrainingDatasetVersion(
                dataset_id=dataset.id,
                version=1,
                storage="inline",
                state="ready",
                splits={
                    COLUMN_SPLITS[column]: _inline_split_summary(rows)
                    for column, rows in (
                        ("rows", dataset.rows or []),
                        ("validation_rows", dataset.validation_rows or []),
                        ("evaluation_rows", dataset.evaluation_rows or []),
                    )
                    if rows
                },
                facts=_inline_facts(dataset),
                source=dataset.sources,
                created_by=dataset.owner_principal_id,
                created_at=dataset.created_at,
            )
        )
        return 2
    return 1


async def add_version(
    session: AsyncSession,
    dataset: PostTrainingDataset,
    splits: dict,
    facts: dict,
    *,
    source: Optional[dict],
    created_by: Optional[int],
) -> PostTrainingDatasetVersion:
    """Record a new ready version and make it the dataset's latest.

    The caller holds the dataset row lock, which serializes version numbers.
    """
    version = PostTrainingDatasetVersion(
        dataset_id=dataset.id,
        version=await _next_version(session, dataset),
        storage="s3",
        state="ready",
        splits=splits,
        facts=facts,
        source=source,
        created_by=created_by,
    )
    session.add(version)
    await session.flush()
    apply_latest(dataset, version)
    return version


def apply_latest(
    dataset: PostTrainingDataset, version: PostTrainingDatasetVersion
) -> None:
    """Point a dataset at its newest version and mirror its row counts."""
    splits = version.splits or {}
    dataset.latest_version_id = version.id
    dataset.row_count = splits.get("train", {}).get("row_count", 0)
    dataset.validation_row_count = splits.get("validation", {}).get("row_count", 0)
    dataset.evaluation_row_count = splits.get("evaluation", {}).get("row_count", 0)
    dataset.sources = version.source


async def ingest_upload(raw: dict[str, Path], work_dir: Path) -> IngestResult:
    """Validate uploaded splits in a worker thread; raise on invalid records."""
    out_dir = work_dir / "normalized"
    out_dir.mkdir(exist_ok=True)
    result = await asyncio.to_thread(ingest_splits, raw, out_dir)
    raise_upload_errors(result)
    return result


# --- Deleting versions ---------------------------------------------------------


async def _active_evaluation_references(
    session: AsyncSession, dataset_id: int, version_id: Optional[int]
) -> bool:
    tasks = (
        await session.exec(
            select(PostTrainingEvaluationTask).where(
                col(PostTrainingEvaluationTask.state).in_(_ACTIVE_EVALUATION_STATES)
            )
        )
    ).all()
    for task in tasks:
        config = task.config or {}
        if config.get("dataset_id") != dataset_id:
            continue
        if version_id is None or config.get("dataset_version_id") in (
            None,
            version_id,
        ):
            return True
    return False


async def assert_unreferenced(
    session: AsyncSession,
    dataset_id: int,
    version: Optional[PostTrainingDatasetVersion],
) -> None:
    """Refuse to delete data an unfinished job or running evaluation reads.

    Args:
        dataset_id: The dataset.
        version: The version to delete, or ``None`` for the whole dataset.
    """
    condition = PostTrainingJob.dataset_id == dataset_id
    if version is not None:
        reads = PostTrainingJob.dataset_version_id == version.id
        if version.storage == "inline":
            reads = reads | col(PostTrainingJob.dataset_version_id).is_(None)
        condition = condition & reads
    job = (
        await session.exec(
            select(PostTrainingJob.id)
            .where(condition, col(PostTrainingJob.state).in_(ACTIVE_JOB_STATES))
            .limit(1)
        )
    ).first()
    if job is not None:
        raise ConflictException(
            message=f"Training job {job} still uses this dataset version"
        )
    if await _active_evaluation_references(
        session, dataset_id, version.id if version is not None else None
    ):
        raise ConflictException(
            message="A running evaluation still uses this dataset version"
        )


async def delete_objects(store: Optional[ObjectStore], keys: set[str]) -> None:
    """Delete objects no ready version still points to; missing keys are fine."""
    if not keys:
        return
    if store is None:
        raise ServiceUnavailableException(
            message="Object storage for post-training datasets is not configured"
        )
    for key in sorted(keys):
        try:
            await store.delete(key)
        except ObjectStoreError as error:
            raise ServiceUnavailableException(message=str(error)) from None


async def keys_still_used(
    session: AsyncSession, dataset_id: int, exclude: set[int]
) -> set[str]:
    versions = (
        await session.exec(
            select(PostTrainingDatasetVersion).where(
                PostTrainingDatasetVersion.dataset_id == dataset_id,
                PostTrainingDatasetVersion.state == "ready",
            )
        )
    ).all()
    return {
        item.get("key")
        for version in versions
        if version.id not in exclude
        for item in (version.splits or {}).values()
        if item.get("key")
    }


def version_keys(version: PostTrainingDatasetVersion) -> set[str]:
    return {item["key"] for item in (version.splits or {}).values() if item.get("key")}
