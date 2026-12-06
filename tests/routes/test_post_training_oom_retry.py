"""Automatic requeue on a larger GPU after a training attempt runs out of memory."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
import pytest_asyncio
from pydantic import ValidationError
from sqlalchemy.ext.asyncio import create_async_engine
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.api.exceptions import ConflictException
from gpustack.routes import post_training
from gpustack.schemas.post_training import (
    PostTrainingClaim,
    PostTrainingClaimsRequest,
    PostTrainingDataset,
    PostTrainingJob,
    PostTrainingJobCreate,
    PostTrainingJobPublic,
    PostTrainingMetric,
    PostTrainingWorkerReport,
)
from gpustack.schemas.workers import (
    GPUDeviceStatus,
    MemoryInfo,
    Worker,
    WorkerStateEnum,
    WorkerStatus,
)
from gpustack.utils.post_training import GIB

_ROWS = [{"messages": [{"role": "user", "content": "1 + 1?"}], "answer": "2"}]
_PEAK = "resource/cuda_peak_reserved_gib"


def _gpu(index, gib):
    return GPUDeviceStatus(
        type="cuda",
        index=index,
        uuid=f"GPU-{index:04}",
        name=f"GPU {index}",
        memory=MemoryInfo(total=int(gib * GIB)),
        compute_capability="8.0",
    )


def _worker(*devices, worker_id=9):
    return Worker(
        id=worker_id,
        name=f"trainer-{worker_id}",
        labels={"post-training": "enabled"},
        cluster_id=2,
        hostname="node",
        ip=f"10.0.0.{worker_id}",
        ifname="eth0",
        port=10150,
        worker_uuid=f"w{worker_id}",
        state=WorkerStateEnum.READY,
        unreachable=False,
        status=WorkerStatus(
            gpu_devices=list(devices), supports_training_gpu_pinning=True
        ),
    )


def _job(job_id=1, **updates):
    fields = dict(
        id=job_id,
        cluster_id=2,
        dataset_id=3,
        name=f"Job {job_id}",
        recipe="sft-lora",
        model_id="owner/model",
        max_steps=2,
        state="queued",
        attempt=0,
        worker_id=None,
        min_gpu_memory_gib=20,
    )
    return PostTrainingJob(**(fields | updates))


def _report(**fields):
    return PostTrainingWorkerReport.model_validate(
        {"worker_id": 9, "job_id": 1, "attempt": 1, "state": "running"} | fields
    )


def _oom(**fields):
    return _report(
        **(
            {"state": "failed", "error": "CUDA out of memory", "error_category": "oom"}
            | fields
        )
    )


@pytest_asyncio.fixture
async def database():
    engine = create_async_engine("sqlite+aiosqlite://")
    async with engine.begin() as connection:
        for table in (Worker, PostTrainingDataset, PostTrainingJob, PostTrainingMetric):
            await connection.run_sync(table.__table__.create)
    async with AsyncSession(engine, expire_on_commit=False) as session:
        session.add(
            PostTrainingDataset(
                id=3,
                name="Rows",
                rows=_ROWS,
                validation_rows=[],
                evaluation_rows=[],
                row_count=1,
                validation_row_count=0,
                evaluation_row_count=0,
            )
        )
        await session.commit()
        yield session
    await engine.dispose()


async def _cluster(monkeypatch, session, *workers):
    """Persist the Workers and let them authenticate and claim."""
    session.add_all(workers)
    await session.commit()
    by_id = {worker.id: worker for worker in workers}
    monkeypatch.setattr(
        post_training,
        "_worker",
        AsyncMock(side_effect=lambda _, __, worker_id: by_id[worker_id]),
    )
    monkeypatch.setattr(
        post_training, "_busy_with_inference", AsyncMock(return_value=False)
    )


async def _claims(session, worker_id=9):
    request = PostTrainingClaimsRequest(worker_id=worker_id, supports_gpu_pinning=True)
    response = await post_training.claim_training_jobs(request, session, Mock())
    return [PostTrainingClaim.model_validate(item) for item in response["attempts"]]


async def _start(monkeypatch, session, *devices, **job_fields):
    await _cluster(monkeypatch, session, _worker(*devices))
    session.add(_job(**job_fields))
    await session.commit()
    claims = await _claims(session)
    assert [claim.id for claim in claims] == [1]
    return claims[0]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("peak", "floor"),
    [
        # Above the 24 GiB GPU even when 1.25x the previous floor is not.
        (None, 25),
        # 1.25x the measured reserved peak, rounded up.
        (22.0, 28),
        (40.0, 50),
    ],
)
async def test_oom_requeues_with_a_floor_above_the_failed_gpu(
    monkeypatch, database, peak, floor
):
    claim = await _start(monkeypatch, database, _gpu(0, 24), _gpu(1, 80))
    assert [gpu.index for gpu in claim.assigned_gpus] == [0]
    if peak is not None:
        metric = {"seq": 1, "step": 1, "name": _PEAK, "value": peak - 1}
        await post_training.report_training_job(
            _report(metrics=[metric]), database, Mock()
        )
        metric = {"seq": 2, "step": 2, "name": _PEAK, "value": peak}
        requeued = await post_training.report_training_job(
            _oom(metrics=[metric]), database, Mock()
        )
    else:
        requeued = await post_training.report_training_job(_oom(), database, Mock())

    assert requeued.state == "queued"
    assert requeued.worker_id is None and requeued.assigned_gpus is None
    assert requeued.error is None and requeued.error_category is None
    assert requeued.attempt == 1 and requeued.oom_retries == 1
    assert requeued.min_gpu_memory_gib == floor > 24
    assert requeued.oom_gpu_memory_gib == 24
    assert requeued.retry_note.startswith(
        f"Out of GPU memory on 24.0 GiB GPU; requeued with a {floor} GiB per-GPU floor"
    )

    # The superseded attempt is no longer active, so its Worker cleans it up.
    with pytest.raises(ConflictException):
        await post_training.report_training_job(_oom(), database, Mock())

    retried = (await _claims(database))[0]
    assert retried.attempt == 2 and retried.state == "claimed"
    assert [gpu.index for gpu in retried.assigned_gpus] == [1]
    assert retried.min_gpu_memory_gib == floor


@pytest.mark.asyncio
async def test_requeue_with_checkpoint_stays_on_its_worker_and_keeps_it(
    monkeypatch, database
):
    other = _worker(_gpu(0, 80), worker_id=10)
    await _cluster(monkeypatch, database, _worker(_gpu(0, 24), _gpu(1, 48)), other)
    database.add(_job())
    await database.commit()
    await _claims(database)
    requeued = await post_training.report_training_job(
        _oom(checkpoint="checkpoints/checkpoint-50"), database, Mock()
    )
    assert requeued.state == "queued" and requeued.worker_id == 9
    assert "resumes from checkpoints/checkpoint-50" in requeued.retry_note

    assert await _claims(database, worker_id=10) == []
    retried = (await _claims(database))[0]
    assert retried.attempt == 2 and retried.checkpoint == "checkpoints/checkpoint-50"
    assert [gpu.index for gpu in retried.assigned_gpus] == [1]


@pytest.mark.asyncio
async def test_retry_limit_ends_in_an_oom_failure(monkeypatch, database):
    await _start(monkeypatch, database, _gpu(0, 24), _gpu(1, 48), _gpu(2, 80))
    await post_training.report_training_job(_oom(), database, Mock())
    await _claims(database)
    failed = await post_training.report_training_job(
        _oom(attempt=2, error="CUDA out of memory again"), database, Mock()
    )
    assert failed.state == "failed" and failed.error_category == "oom"
    assert failed.error == "CUDA out of memory again"
    assert failed.oom_retries == failed.oom_retry_limit == 1
    assert failed.oom_gpu_memory_gib == 48 and failed.worker_id == 9


@pytest.mark.asyncio
@pytest.mark.parametrize("gpu_count", [1, 2])
async def test_no_larger_gpu_fails_with_advice(monkeypatch, database, gpu_count):
    # One 48 GiB GPU cannot host a two-GPU retry.
    await _start(
        monkeypatch,
        database,
        _gpu(0, 24),
        _gpu(1, 24),
        _gpu(2, 48),
        gpu_count=gpu_count,
        min_gpu_memory_gib=40 if gpu_count == 1 else 20,
    )
    failed = await post_training.report_training_job(_oom(), database, Mock())
    assert failed.state == "failed" and failed.error_category == "oom"
    assert "no larger GPU in the cluster" in failed.error
    assert "ZeRO-3" in failed.error and failed.error.endswith("CUDA out of memory")
    assert failed.oom_retries == 0 and failed.retry_note is None
    assert failed.worker_id == 9


@pytest.mark.asyncio
async def test_cancelling_job_is_not_retried(monkeypatch, database):
    await _start(monkeypatch, database, _gpu(0, 24), _gpu(1, 80))
    job = await database.get(PostTrainingJob, 1)
    job.state = "cancelling"
    await database.commit()
    cancelled = await post_training.report_training_job(_oom(), database, Mock())
    assert cancelled.state == "cancelled" and cancelled.oom_retries == 0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("category", "limit"), [("device", 1), ("executor", 3), ("oom", 0)]
)
async def test_other_failures_or_disabled_retries_fail_normally(
    monkeypatch, database, category, limit
):
    await _start(monkeypatch, database, _gpu(0, 24), _gpu(1, 80), oom_retry_limit=limit)
    failed = await post_training.report_training_job(
        _report(state="failed", error="boom", error_category=category),
        database,
        Mock(),
    )
    assert failed.state == "failed" and failed.error_category == category
    assert failed.oom_retries == 0 and failed.min_gpu_memory_gib == 20


@pytest.mark.parametrize(
    ("value", "valid"),
    [(None, True), (0, True), (3, True), (-1, False), (4, False), ("1", False)],
)
def test_retry_limit_defaults_to_one_and_is_bounded(value, valid):
    fields = {"name": "Job", "dataset_id": 3, "recipe": "sft-lora"}
    if value is not None:
        fields["oom_retry_limit"] = value
    if not valid:
        with pytest.raises(ValidationError):
            PostTrainingJobCreate.model_validate(fields)
        return
    created = PostTrainingJobCreate.model_validate(fields)
    assert created.oom_retry_limit == (1 if value is None else value)


@pytest.mark.parametrize(
    ("stored", "expected"),
    [
        ({}, (1, 0, None)),
        ({"oom_retry_limit": None, "oom_retries": None}, (1, 0, None)),
        (
            {"oom_retry_limit": 3, "oom_retries": 2, "retry_note": "requeued"},
            (3, 2, "requeued"),
        ),
    ],
)
def test_public_job_reports_retry_fields(stored, expected):
    job = _job(**stored).model_dump()
    job |= {key: value for key, value in stored.items() if value is None}
    public = PostTrainingJobPublic.model_validate(
        job
        | {"created_at": "2026-12-05T00:00:00Z", "updated_at": "2026-12-05T00:00:00Z"}
    )
    assert (public.oom_retry_limit, public.oom_retries, public.retry_note) == expected


def _creation(monkeypatch, estimate, floor):
    monkeypatch.setenv("GPUSTACK_POST_TRAINING_RECIPES", "sft-lora")
    monkeypatch.setenv("GPUSTACK_POST_TRAINING_MODEL_ID", "owner/model")
    dataset = PostTrainingDataset(
        id=3,
        name="SFT",
        rows=[
            {
                "messages": [
                    {"role": "user", "content": "1 + 1?"},
                    {"role": "assistant", "content": "2"},
                ]
            }
        ],
        validation_rows=[],
        owner_principal_id=4,
    )
    monkeypatch.setattr(
        post_training,
        "require_active_training_dataset",
        AsyncMock(return_value=dataset),
    )
    monkeypatch.setattr(
        post_training, "_target_cluster", AsyncMock(return_value=SimpleNamespace(id=2))
    )
    monkeypatch.setattr(post_training, "_executor", lambda: {"name": "ms-swift"})
    monkeypatch.setattr(
        post_training, "compute_job_estimate", AsyncMock(return_value=estimate)
    )
    lookup = AsyncMock(return_value=floor)
    monkeypatch.setattr(post_training, "oom_floor_gib", lookup)
    monkeypatch.setattr(
        post_training, "_saved", AsyncMock(side_effect=lambda _, job: job)
    )
    session = Mock(commit=AsyncMock())
    session.exec = AsyncMock(return_value=Mock(all=Mock(return_value=[])))
    return session, lookup


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("estimate", "floor", "expected_estimate", "minimum"),
    [
        (
            {"method": "static_v1", "bf16_gib": 20, "fp32_gib": 40, "assumptions": []},
            33,
            {"bf16_gib": 33, "fp32_gib": 40},
            None,
        ),
        (
            {"method": "static_v1", "bf16_gib": 20, "fp32_gib": 40, "assumptions": []},
            None,
            {"bf16_gib": 20, "fp32_gib": 40},
            None,
        ),
        ({"method": "unavailable", "assumptions": []}, 33, {}, 33),
    ],
)
async def test_creation_keeps_estimates_above_gpus_that_ran_out_of_memory(
    monkeypatch, estimate, floor, expected_estimate, minimum
):
    session, lookup = _creation(monkeypatch, estimate, floor)
    job = await post_training.create_training_job(
        PostTrainingJobCreate.model_validate(
            {"name": "Job", "dataset_id": 3, "recipe": "sft-lora", "oom_retry_limit": 2}
        ),
        session,
        SimpleNamespace(current_principal_id=4),
    )
    assert job.oom_retry_limit == 2 and job.oom_retries == 0
    assert job.min_gpu_memory_gib == minimum
    assert expected_estimate.items() <= job.resource_estimate.items()
    noted = any(
        "ran out of memory" in item for item in job.resource_estimate["assumptions"]
    )
    assert noted is (floor is not None)
    args, kwargs = lookup.call_args
    assert args[0] is session and args[1:3] == ("sft-lora", job.training_options)
    assert args[3] == 1 and kwargs["owner_id"] == 4 and kwargs["dataset_id"] == 3
