"""Find comparable, completed CUDA observations inside one tenant's training history."""

import math
import re
from collections import defaultdict
from typing import Optional

from sqlalchemy import func
from sqlmodel import col, select
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.schemas.post_training import (
    PostTrainingJob,
    PostTrainingMetric,
    resolve_training_options,
)
from gpustack.schemas.post_training_calibration import TrainingCalibrationRuntime
from gpustack.schemas.workers import Worker, WorkerStateEnum
from gpustack.utils.gpu import compare_compute_capability
from gpustack.utils.post_training import is_training_worker, pinnable_training_devices
from gpustack.utils.post_training_calibration import calibration_device_signature

PEAK_RESERVED_METRIC = "resource/cuda_peak_reserved_gib"
_RESERVED = PEAK_RESERVED_METRIC
_OOM_SCAN_LIMIT = 64


def _candidate_signatures(workers):
    """Unknown/offline hardware prevents certifying a cluster-wide floor."""
    by_precision = defaultdict(set)
    for worker in workers:
        if not is_training_worker(worker):
            continue
        if worker.unreachable or worker.state != WorkerStateEnum.READY:
            return {}
        devices = pinnable_training_devices(worker)
        if not devices:
            return {}
        for device in devices:
            dtype = (
                "bf16"
                if compare_compute_capability(device.compute_capability, "8.0") >= 0
                else "fp32"
            )
            by_precision[dtype].add(
                calibration_device_signature(
                    device, worker.status.training_image_digest
                )
            )
    return by_precision


def executor_identity(executor: dict | None) -> tuple | None:
    """Return the executor name/version that determines allocator behavior."""
    if not executor or not executor.get("name"):
        return None
    return executor.get("name"), executor.get("version")


def _job_training_options(job) -> dict | None:
    """Return resolved options for a stored job, converting legacy rows."""
    if job.training_options is not None:
        return job.training_options
    try:
        return resolve_training_options(
            job.recipe,
            None,
            job.opd_options or job.dpo_options,
            job.gpu_count or 1,
        ).model_dump(mode="json")
    except (KeyError, ValueError):
        return None


def _comparable(job, options, gpu_count, executor) -> bool:
    identity = executor_identity(executor)
    return (
        identity is not None
        and executor_identity(job.executor) == identity
        and (job.gpu_count or 1) == gpu_count
        and _job_training_options(job) == options
    )


def _observed_runtime(job):
    value = (job.assigned_gpu or {}).get("calibration_runtime")
    try:
        return TrainingCalibrationRuntime.model_validate(value) if value else None
    except ValueError:
        return None


def _hub_revision_matches(job, runtime, model_revision, teacher_model_revision):
    def matches(source, model, actual, expected):
        return bool(
            source in (None, "huggingface")
            and model
            and not model.startswith("/")
            and expected
            and re.fullmatch(r"[0-9a-f]{40}", expected)
            and actual == expected
        )

    if runtime is None or not matches(
        job.model_source, job.model_id, runtime.model_revision, model_revision
    ):
        return False
    return job.recipe != "opd" or matches(
        job.teacher_model_source,
        job.teacher_model_id,
        runtime.teacher_model_revision,
        teacher_model_revision,
    )


def _summarize(rows, workers, model_revision, teacher_model_revision):
    candidates = _candidate_signatures(workers)
    observed = defaultdict(set)
    samples = []
    for job, peak in rows:
        if not math.isfinite(peak) or peak <= 0:
            continue
        runtime = _observed_runtime(job)
        dtype = runtime.precision if runtime else "unknown"
        signature = None
        if _hub_revision_matches(job, runtime, model_revision, teacher_model_revision):
            signature = runtime.signature
            if signature:
                observed[dtype].add(signature)
        samples.append((dtype, peak, signature))
    groups = {}
    for dtype, peak, signature in samples:
        eligible = candidates.get(dtype, set())
        qualified = bool(
            signature and signature in eligible and eligible <= observed[dtype]
        )
        key = (dtype, qualified)
        if key not in groups:
            groups[key] = {
                "precision": dtype,
                "qualified": qualified,
                "peak_reserved_gib": peak,
                "sample_count": 0,
            }
        group = groups[key]
        group["peak_reserved_gib"] = max(peak, group["peak_reserved_gib"])
        group["sample_count"] += 1
    return list(groups.values())


async def collect_training_observations(
    session: AsyncSession,
    *,
    owner_id: int | None,
    cluster_id: int,
    dataset_id: int,
    recipe: str,
    model_id: str,
    model_source: str | None,
    teacher_model_id: str | None,
    teacher_model_source: str | None,
    options: dict | None,
    max_steps: int | None,
    model_revision: str | None,
    teacher_model_revision: str | None,
    gpu_count: int = 1,
    executor: dict | None = None,
) -> list[dict]:
    """Return maximum PyTorch-reserved GiB and coverage from up to 64 recent jobs.

    A qualified group covers every current device of that precision using
    matching pinned model revisions, immutable runner, GPU identity and driver.
    Samples come only from jobs with the same resolved ``training_options``,
    GPU count and executor name/version; rows without an executor (the legacy
    runner) never match. A fresh run can use these allocator observations only
    to raise a static floor. Failed, resumed and ownerless attempts do not
    supply samples.
    """
    if owner_id is None or executor_identity(executor) is None:
        return []
    jobs = (
        await session.exec(
            select(PostTrainingJob)
            .where(
                PostTrainingJob.owner_principal_id == owner_id,
                PostTrainingJob.cluster_id == cluster_id,
                PostTrainingJob.dataset_id == dataset_id,
                PostTrainingJob.recipe == recipe,
                PostTrainingJob.model_id == model_id,
                PostTrainingJob.model_source == model_source,
                PostTrainingJob.teacher_model_id == teacher_model_id,
                PostTrainingJob.teacher_model_source == teacher_model_source,
                PostTrainingJob.max_steps == max_steps,
                PostTrainingJob.gpu_count == gpu_count,
                PostTrainingJob.state == "succeeded",
                PostTrainingJob.attempt == 1,
                col(PostTrainingJob.deleted_at).is_(None),
            )
            .order_by(col(PostTrainingJob.id).desc())
            .limit(64)
        )
    ).all()
    comparable = {
        job.id: job for job in jobs if _comparable(job, options, gpu_count, executor)
    }
    if not comparable:
        return []
    peaks = (
        await session.exec(
            select(PostTrainingMetric.job_id, func.max(PostTrainingMetric.value))
            .where(
                col(PostTrainingMetric.job_id).in_(comparable),
                PostTrainingMetric.name == _RESERVED,
                PostTrainingMetric.attempt == 1,
            )
            .group_by(PostTrainingMetric.job_id)
        )
    ).all()
    if not peaks:
        return []
    workers = []
    if model_revision and any(
        _hub_revision_matches(
            comparable[job_id],
            _observed_runtime(comparable[job_id]),
            model_revision,
            teacher_model_revision,
        )
        for job_id, _ in peaks
    ):
        workers = (
            await session.exec(
                select(Worker).where(
                    Worker.cluster_id == cluster_id, col(Worker.deleted_at).is_(None)
                )
            )
        ).all()
    return _summarize(
        [(comparable[job_id], peak) for job_id, peak in peaks],
        workers,
        model_revision,
        teacher_model_revision,
    )


async def oom_floor_gib(
    session: AsyncSession,
    recipe: str,
    training_options: dict | None,
    gpu_count: int,
    executor: dict | None,
    *,
    owner_id: int | None,
    dataset_id: int,
    model_id: str,
    model_source: str | None = None,
    teacher_model_id: str | None = None,
    teacher_model_source: str | None = None,
) -> Optional[int]:
    """Return the per-GPU floor (GiB) implied by earlier out-of-memory failures.

    A comparable job is one of the same owner, dataset, model(s), recipe,
    resolved ``training_options``, GPU count and executor name/version that
    ran out of memory on a GPU of ``oom_gpu_memory_gib``. Its configuration
    cannot fit that capacity, so the floor is one GiB above the largest such
    capacity among up to 64 recent comparable jobs.

    Args:
        session: The database session.
        recipe: The training recipe.
        training_options: Resolved training options of the new job.
        gpu_count: GPUs requested by the new job.
        executor: Executor identity of the new job (``name``/``version``).
        owner_id: Owner principal; observations never cross owners.
        dataset_id: The training dataset.
        model_id: The student model.
        model_source: The student model source.
        teacher_model_id: The teacher model, for OPD.
        teacher_model_source: The teacher model source.

    Returns:
        The floor in GiB, or ``None`` without a comparable OOM observation.
    """
    if owner_id is None or executor_identity(executor) is None:
        return None
    jobs = (
        await session.exec(
            select(PostTrainingJob)
            .where(
                PostTrainingJob.owner_principal_id == owner_id,
                PostTrainingJob.dataset_id == dataset_id,
                PostTrainingJob.recipe == recipe,
                PostTrainingJob.model_id == model_id,
                PostTrainingJob.model_source == model_source,
                PostTrainingJob.teacher_model_id == teacher_model_id,
                PostTrainingJob.teacher_model_source == teacher_model_source,
                PostTrainingJob.gpu_count == gpu_count,
                col(PostTrainingJob.oom_gpu_memory_gib).is_not(None),
                col(PostTrainingJob.deleted_at).is_(None),
            )
            .order_by(col(PostTrainingJob.id).desc())
            .limit(_OOM_SCAN_LIMIT)
        )
    ).all()
    capacities = [
        job.oom_gpu_memory_gib
        for job in jobs
        if _comparable(job, training_options, gpu_count, executor)
    ]
    return max(capacities) + 1 if capacities else None
