"""Find comparable, completed CUDA observations inside one tenant's training history."""

import math
import re
from collections import defaultdict

from sqlalchemy import func
from sqlmodel import col, select
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.schemas.post_training import PostTrainingJob, PostTrainingMetric
from gpustack.schemas.post_training_calibration import TrainingCalibrationRuntime
from gpustack.schemas.workers import Worker, WorkerStateEnum
from gpustack.utils.gpu import compare_compute_capability
from gpustack.utils.post_training import is_training_worker, pinnable_training_devices
from gpustack.utils.post_training_calibration import calibration_device_signature

_RESERVED = "resource/cuda_peak_reserved_gib"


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
    max_steps: int,
    model_revision: str | None,
    teacher_model_revision: str | None,
) -> list[dict]:
    """Return maximum PyTorch-reserved GiB and coverage from up to 64 recent jobs.

    A qualified group covers every current device of that precision using
    matching pinned model revisions, immutable runner, GPU identity and driver.
    A fresh run can use these allocator observations only to raise a static
    floor. Failed, resumed and ownerless attempts do not supply samples.
    """
    if owner_id is None:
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
                PostTrainingJob.state == "succeeded",
                PostTrainingJob.attempt == 1,
                col(PostTrainingJob.deleted_at).is_(None),
            )
            .order_by(col(PostTrainingJob.id).desc())
            .limit(64)
        )
    ).all()
    comparable = {
        job.id: job
        for job in jobs
        if (job.opd_options or job.dpo_options or {}) == (options or {})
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
