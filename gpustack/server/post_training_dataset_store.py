"""Read post-training dataset versions from the database or object storage.

Every server-side consumer of dataset rows goes through this module, so an
inline dataset (rows stored in the database, read as a virtual version 1) and
a version stored in S3-compatible object storage look the same to callers.
"""

import json
import logging
from contextlib import aclosing
from dataclasses import dataclass, field
from datetime import datetime
from typing import AsyncIterator, Optional, get_args

from cachetools import LRUCache
from sqlmodel import col, select
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.api.exceptions import (
    ConflictException,
    InvalidException,
    NotFoundException,
    ServiceUnavailableException,
)
from gpustack.config.config import get_global_config
from gpustack.schemas.post_training import (
    DATASET_VERSION_SPLITS,
    SPLIT_COLUMNS,
    DatasetSplitObject,
    DatasetSplitPublic,
    PostTrainingDataset,
    PostTrainingDatasetInput,
    PostTrainingDatasetObjects,
    PostTrainingDatasetPublic,
    PostTrainingDatasetVersion,
    PostTrainingDatasetVersionPublic,
    PostTrainingJob,
    RecipeName,
)
from gpustack.server.post_training_candidates import (
    MINIMUM_CASES,
    HeldOutCase,
    _prompt_fingerprint,
    _without_completion,
    check_held_out_count,
    parse_held_out_cases,
)
from gpustack.server.object_store import (
    ObjectStore,
    ObjectStoreError,
    get_object_store,
)

logger = logging.getLogger(__name__)

RECIPES: tuple[str, ...] = get_args(RecipeName)
INLINE_DATASET_BYTES = 1024**2
# Rows the job-sizing prompt sample reads from each split. Inline datasets hold
# at most this many rows per split, so they are always sampled whole.
SIZING_SAMPLE_ROWS = 1000
# Small objects are kept in memory once read; keys are content addressed.
_CACHE_OBJECT_BYTES = 4 * 1024**2
_object_cache: LRUCache = LRUCache(maxsize=64 * 1024**2, getsizeof=len)


# --- Recipe input rules --------------------------------------------------------


def validate_job_record(recipe: str, row: dict, split: str, index: int) -> None:
    """Raise ``InvalidException`` when one record cannot train ``recipe``.

    Args:
        recipe: Training recipe.
        row: A validated ``TrainingRecord`` as a dict.
        split: ``train`` or ``validation``, used in the message.
        index: 1-based record number within the split.
    """
    last_role = row["messages"][-1]["role"]
    if recipe == "sft-lora" and last_role != "assistant":
        raise InvalidException(
            message=f"SFT {split} record {index} must end with an assistant message"
        )
    if recipe in ("grpo", "agentic-grpo", "opd", "dpo") and last_role != "user":
        raise InvalidException(
            message=f"{recipe.upper()} {split} record {index} must end "
            "with a user message"
        )
    if recipe in ("grpo", "agentic-grpo") and not (row.get("answer") or "").strip():
        raise InvalidException(
            message=f"{recipe.upper()} {split} record {index} needs a reference answer"
        )
    if recipe == "agentic-grpo":
        _validate_agentic_record(row, split, index)
    if recipe == "dpo":
        chosen = (row.get("chosen") or "").strip()
        rejected = (row.get("rejected") or "").strip()
        if not chosen or not rejected or chosen == rejected:
            raise InvalidException(
                message=(
                    f"DPO {split} record {index} needs distinct "
                    "chosen and rejected responses"
                )
            )


def _validate_agentic_record(row: dict, split: str, index: int) -> None:
    answer = row["answer"].strip()
    facts = row.get("facts") or {}
    if not facts:
        raise InvalidException(
            message=f"Agentic GRPO {split} record {index} needs tool facts"
        )
    if len(row["answer"]) > 4096 or not any(
        text.strip() == answer for text in facts.values()
    ):
        raise InvalidException(
            message=f"Agentic GRPO {split} record {index} needs the reference in a fact"
        )


def validate_job_dataset(
    recipe: str, rows: list[dict], validation_rows: list[dict]
) -> None:
    """Check every training and validation record against a recipe."""
    for split, records in (("train", rows), ("validation", validation_rows)):
        for index, row in enumerate(records, 1):
            validate_job_record(recipe, row, split, index)


def prompt_chars(row: dict) -> int:
    """Characters of a record's prompt, i.e. its messages before a completion."""
    messages = row["messages"]
    if messages and messages[-1]["role"] == "assistant":
        messages = messages[:-1]
    return sum(len(message["content"]) for message in messages)


class RecipeFacts:
    """Accumulate per-recipe validity over a stream of records."""

    def __init__(self):
        self.errors: dict[str, Optional[str]] = {recipe: None for recipe in RECIPES}

    def add(self, row: dict, split: str, index: int) -> None:
        for recipe, error in self.errors.items():
            if error is not None:
                continue
            try:
                validate_job_record(recipe, row, split, index)
            except InvalidException as invalid:
                self.errors[recipe] = invalid.message

    def summary(self) -> dict:
        return {
            recipe: {"ok": True} if error is None else {"ok": False, "error": error}
            for recipe, error in self.errors.items()
        }


# --- Version views -------------------------------------------------------------


@dataclass
class DatasetVersionView:
    """A dataset version as consumers see it, regardless of where rows live."""

    dataset_id: int
    version: int
    storage: str
    state: str
    splits: dict[str, dict]
    version_id: Optional[int] = None
    facts: Optional[dict] = None
    source: Optional[dict] = None
    created_by: Optional[int] = None
    created_at: Optional[datetime] = None
    # Rows of an inline version by split name.
    inline: dict[str, list[dict]] = field(default_factory=dict)

    def row_count(self, split: str) -> int:
        return (self.splits.get(split) or {}).get("row_count", 0)

    @property
    def virtual(self) -> bool:
        return self.version_id is None


def inline_view(dataset: PostTrainingDataset) -> DatasetVersionView:
    """The virtual version 1 of a dataset whose rows live in the database."""
    inline = {
        split: list(getattr(dataset, column) or [])
        for split, column in SPLIT_COLUMNS.items()
    }
    return DatasetVersionView(
        dataset_id=dataset.id,
        version=1,
        storage="inline",
        state="ready",
        splits={
            split: {"row_count": len(rows)} for split, rows in inline.items() if rows
        },
        source=getattr(dataset, "sources", None),
        created_by=getattr(dataset, "owner_principal_id", None),
        created_at=getattr(dataset, "created_at", None),
        inline=inline,
    )


def version_view(
    dataset: PostTrainingDataset, version: PostTrainingDatasetVersion
) -> DatasetVersionView:
    inline = {}
    if version.storage == "inline":
        inline = {
            split: list(getattr(dataset, column) or [])
            for split, column in SPLIT_COLUMNS.items()
        }
    return DatasetVersionView(
        dataset_id=version.dataset_id,
        version_id=version.id,
        version=version.version,
        storage=version.storage,
        state=version.state,
        splits=dict(version.splits or {}),
        facts=version.facts,
        source=version.source,
        created_by=version.created_by,
        created_at=version.created_at,
        inline=inline,
    )


async def _dataset(
    session: AsyncSession, dataset_id: int, dataset: Optional[PostTrainingDataset]
) -> PostTrainingDataset:
    if dataset is None:
        dataset = await session.get(PostTrainingDataset, dataset_id)
    if dataset is None:
        raise NotFoundException(message="Training dataset not found")
    return dataset


async def resolve_version(
    session: AsyncSession,
    dataset_id: int,
    version_id: Optional[int],
    *,
    dataset: Optional[PostTrainingDataset] = None,
) -> DatasetVersionView:
    """Return a version of a dataset, or its newest one when ``version_id`` is None.

    A dataset without version rows returns its inline rows as virtual v1. The
    caller is responsible for checking that the dataset is visible.
    """
    dataset = await _dataset(session, dataset_id, dataset)
    if version_id is None:
        version_id = dataset.latest_version_id
        if version_id is None:
            return inline_view(dataset)
    version = await session.get(PostTrainingDatasetVersion, version_id)
    if version is None or version.dataset_id != dataset.id:
        raise NotFoundException(message="Training dataset version not found")
    return version_view(dataset, version)


async def resolve_job_version(
    session: AsyncSession,
    job: PostTrainingJob,
    *,
    dataset: Optional[PostTrainingDataset] = None,
) -> DatasetVersionView:
    """Return the version a job trained on; jobs without one read inline rows."""
    dataset = await _dataset(session, job.dataset_id, dataset)
    version_id = getattr(job, "dataset_version_id", None)
    if version_id is None:
        return inline_view(dataset)
    return await resolve_version(session, dataset.id, version_id, dataset=dataset)


async def list_version_rows(
    session: AsyncSession, dataset_id: int
) -> list[PostTrainingDatasetVersion]:
    return list(
        (
            await session.exec(
                select(PostTrainingDatasetVersion)
                .where(PostTrainingDatasetVersion.dataset_id == dataset_id)
                .order_by(col(PostTrainingDatasetVersion.version))
            )
        ).all()
    )


async def version_by_number(
    session: AsyncSession, dataset: PostTrainingDataset, number: int
) -> DatasetVersionView:
    """Find a version by its number; v1 of an unversioned dataset is virtual."""
    if dataset.latest_version_id is None:
        if number == 1:
            return inline_view(dataset)
        raise NotFoundException(message="Training dataset version not found")
    version = (
        await session.exec(
            select(PostTrainingDatasetVersion).where(
                PostTrainingDatasetVersion.dataset_id == dataset.id,
                PostTrainingDatasetVersion.version == number,
            )
        )
    ).first()
    if version is None:
        raise NotFoundException(message="Training dataset version not found")
    return version_view(dataset, version)


def require_ready(view: DatasetVersionView) -> None:
    if view.state != "ready":
        raise ConflictException(message="The training dataset version was deleted")


# --- Reading rows --------------------------------------------------------------


def require_object_store() -> ObjectStore:
    store = get_object_store()
    if store is None:
        raise ServiceUnavailableException(
            message="Object storage for post-training datasets is not configured"
        )
    return store


def _split_object(view: DatasetVersionView, split: str) -> Optional[dict]:
    item = view.splits.get(split)
    if item is None or not item.get("key"):
        return None
    return item


async def _object_chunks(item: dict) -> AsyncIterator[bytes]:
    key = item["key"]
    cached = _object_cache.get(key)
    if cached is not None:
        yield cached
        return
    store = require_object_store()
    small = (item.get("size_bytes") or 0) <= _CACHE_OBJECT_BYTES
    buffer = bytearray() if small else None
    try:
        async with aclosing(store.open_stream(key)) as stream:
            async for chunk in stream:
                if buffer is not None:
                    buffer.extend(chunk)
                yield chunk
    except ObjectStoreError as error:
        raise ServiceUnavailableException(message=str(error)) from None
    if buffer is not None:
        _object_cache[key] = bytes(buffer)


async def _object_lines(item: dict) -> AsyncIterator[bytes]:
    pending = b""
    async with aclosing(_object_chunks(item)) as chunks:
        async for chunk in chunks:
            pending += chunk
            *lines, pending = pending.split(b"\n")
            for line in lines:
                if line.strip():
                    yield line
    if pending.strip():
        yield pending


async def iter_rows(view: DatasetVersionView, split: str) -> AsyncIterator[dict]:
    """Yield every row of a split in order without holding the split in memory."""
    if view.storage == "inline":
        for row in view.inline.get(split) or []:
            yield row
        return
    item = _split_object(view, split)
    if item is None:
        return
    async with aclosing(_object_lines(item)) as lines:
        async for line in lines:
            yield json.loads(line)


async def read_rows(
    view: DatasetVersionView,
    split: str,
    *,
    offset: int = 0,
    limit: Optional[int] = None,
) -> list[dict]:
    """Return rows ``[offset, offset + limit)`` of a split; ``None`` reads all.

    Callers bound ``limit`` themselves: an object-stored split may be large.
    """
    if view.storage == "inline":
        rows = view.inline.get(split) or []
        return list(rows[offset : None if limit is None else offset + limit])
    rows = []
    if limit == 0:
        return rows
    index = 0
    item = _split_object(view, split)
    if item is None:
        return rows
    async with aclosing(_object_lines(item)) as lines:
        async for line in lines:
            if index >= offset:
                rows.append(json.loads(line))
                if limit is not None and len(rows) >= limit:
                    break
            index += 1
    return rows


def inline_jsonl(rows: list[dict]) -> bytes:
    """Serialize inline rows as the JSONL the download endpoint returns."""
    return "".join(
        json.dumps(
            {key: value for key, value in row.items() if value is not None},
            ensure_ascii=False,
            separators=(",", ":"),
        )
        + "\n"
        for row in rows
    ).encode("utf-8")


async def split_bytes(view: DatasetVersionView, split: str) -> AsyncIterator[bytes]:
    """Stream a split as JSONL bytes for download."""
    if view.storage == "inline":
        yield inline_jsonl(view.inline.get(split) or [])
        return
    item = _split_object(view, split)
    if item is None:
        return
    async for chunk in _object_chunks(item):
        yield chunk


# --- Consumers -----------------------------------------------------------------


def check_recipe(view: DatasetVersionView, recipe: str) -> None:
    """Raise when a version's training splits cannot train ``recipe``.

    Inline rows are checked directly; object-stored versions use the facts
    computed by the same rules when they were uploaded.
    """
    require_ready(view)
    if view.storage == "inline":
        validate_job_dataset(
            recipe, view.inline.get("train") or [], view.inline.get("validation") or []
        )
        return
    fact = ((view.facts or {}).get("recipes") or {}).get(recipe)
    if fact is None:
        raise InvalidException(
            message="The dataset version has no validation facts for this recipe"
        )
    if not fact.get("ok"):
        raise InvalidException(message=fact.get("error") or "Invalid dataset")


async def sizing_rows(view: DatasetVersionView) -> tuple[list[dict], list[dict], int]:
    """Rows sampled for prompt-length measurement and the split's total rows.

    An inline version is sampled whole. An object-stored version contributes
    the first ``SIZING_SAMPLE_ROWS`` rows of each split plus each split's
    longest prompt recorded at upload, so the longest prompt is always measured.
    """
    total = view.row_count("train") + view.row_count("validation")
    if view.storage == "inline":
        return (
            list(view.inline.get("train") or []),
            list(view.inline.get("validation") or []),
            total,
        )
    longest = (view.facts or {}).get("longest_rows") or {}
    samples = []
    for split in ("train", "validation"):
        rows = await read_rows(view, split, limit=SIZING_SAMPLE_ROWS)
        offset = longest.get(split)
        if isinstance(offset, int) and offset >= SIZING_SAMPLE_ROWS:
            rows += await read_rows(view, split, offset=offset, limit=1)
        samples.append(rows)
    return samples[0], samples[1], total


async def held_out_cases_for(
    view: DatasetVersionView,
    recipe: Optional[str] = None,
    *,
    minimum: int = MINIMUM_CASES,
    maximum: Optional[int] = None,
) -> list[HeldOutCase]:
    """Parse a version's held-out split for a paired comparison.

    The row count is checked before any row is read. Inline versions compare
    prompts against their training rows directly; object-stored versions use
    the repeated-prompt row recorded when they were uploaded.
    """
    check_held_out_count(view.row_count("evaluation"), minimum=minimum, maximum=maximum)
    rows = await read_rows(view, "evaluation")
    if view.storage == "inline":
        seen = {
            _prompt_fingerprint(_without_completion(row["messages"]))
            for split in ("train", "validation")
            for row in view.inline.get(split) or []
        }
        return parse_held_out_cases(rows, recipe, seen=seen)
    return parse_held_out_cases(
        rows, recipe, repeated_row=(view.facts or {}).get("evaluation_overlap_row")
    )


def presign_expiry_seconds() -> int:
    config = get_global_config()
    return getattr(config, "post_training_s3_presign_expires_seconds", None) or 3600


async def training_dataset_payload(
    session: AsyncSession, job: PostTrainingJob
) -> PostTrainingDatasetInput | PostTrainingDatasetObjects:
    """Dataset section of a training claim.

    Inline versions keep the ``rows``/``validation_rows`` shape. Object-stored
    versions hand out presigned GET URLs for ``train`` and ``validation`` only;
    the held-out evaluation split never reaches a training Worker.
    """
    dataset = await _dataset(session, job.dataset_id, None)
    view = await resolve_job_version(session, job, dataset=dataset)
    if view.storage == "inline":
        return PostTrainingDatasetInput(
            id=dataset.id,
            rows=view.inline.get("train") or [],
            validation_rows=view.inline.get("validation") or [],
        )
    store = require_object_store()
    expires = presign_expiry_seconds()
    splits = {}
    for split in ("train", "validation"):
        item = _split_object(view, split)
        if item is None:
            continue
        splits[split] = DatasetSplitObject(
            url=store.presign_get(item["key"], expires),
            sha256=item["sha256"],
            size_bytes=item["size_bytes"],
            row_count=item["row_count"],
        )
    return PostTrainingDatasetObjects(
        id=dataset.id, version=view.version, storage="s3", splits=splits
    )


# --- Public views --------------------------------------------------------------


def split_publics(splits: dict) -> dict[str, DatasetSplitPublic]:
    return {
        split: DatasetSplitPublic(
            row_count=item.get("row_count", 0),
            size_bytes=item.get("size_bytes"),
            sha256=item.get("sha256"),
        )
        for split, item in (splits or {}).items()
        if split in DATASET_VERSION_SPLITS
    }


def version_public(
    view: DatasetVersionView, latest_id: Optional[int]
) -> PostTrainingDatasetVersionPublic:
    return PostTrainingDatasetVersionPublic(
        id=view.version_id,
        dataset_id=view.dataset_id,
        version=view.version,
        storage=view.storage,
        state=view.state,
        splits=split_publics(view.splits),
        facts=view.facts,
        source=view.source,
        created_by=view.created_by,
        created_at=view.created_at,
        latest=view.version_id == latest_id,
    )


def dataset_public(
    dataset: PostTrainingDataset,
    latest: Optional[PostTrainingDatasetVersion] = None,
) -> PostTrainingDatasetPublic:
    """Describe a dataset with its newest version's storage and split sizes."""
    public = PostTrainingDatasetPublic.model_validate(dataset, from_attributes=True)
    if latest is not None:
        public.latest_version = latest.version
        public.storage = latest.storage
        public.splits = split_publics(latest.splits)
    return public


async def dataset_publics(
    session: AsyncSession, datasets: list[PostTrainingDataset]
) -> list[PostTrainingDatasetPublic]:
    ids = [item.latest_version_id for item in datasets if item.latest_version_id]
    latest = {}
    if ids:
        latest = {
            version.id: version
            for version in (
                await session.exec(
                    select(PostTrainingDatasetVersion).where(
                        col(PostTrainingDatasetVersion.id).in_(ids)
                    )
                )
            ).all()
        }
    return [
        dataset_public(item, latest.get(item.latest_version_id)) for item in datasets
    ]


async def job_version_numbers(
    session: AsyncSession, jobs: list[PostTrainingJob]
) -> dict[int, int]:
    """Map each job id to its dataset version number; inline rows are v1."""
    ids = {job.dataset_version_id for job in jobs if job.dataset_version_id}
    numbers = {}
    if ids:
        numbers = dict(
            (
                await session.exec(
                    select(
                        PostTrainingDatasetVersion.id,
                        PostTrainingDatasetVersion.version,
                    ).where(col(PostTrainingDatasetVersion.id).in_(ids))
                )
            ).all()
        )
    return {
        job.id: numbers.get(job.dataset_version_id, 1)
        for job in jobs
        if job.dataset_version_id is None or job.dataset_version_id in numbers
    }
