"""GRPO jobs with vLLM rollout run only on Workers whose image ships vLLM."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
import pytest_asyncio
from sqlalchemy.ext.asyncio import create_async_engine
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.routes import post_training
from gpustack.schemas.post_training import (
    GrpoTrainingOptions,
    PostTrainingClaimsRequest,
    PostTrainingDataset,
    PostTrainingJob,
    PostTrainingJobClaimRequest,
)
from gpustack.schemas.workers import GPUDeviceStatus, MemoryInfo, WorkerStateEnum
from gpustack.utils.post_training import GIB

_ROWS = [{"messages": [{"role": "user", "content": "1 + 1?"}], "answer": "2"}]


def _options(use_vllm):
    return GrpoTrainingOptions(
        use_vllm=use_vllm, gradient_accumulation_steps=8
    ).model_dump(mode="json")


def _gpu(index):
    return GPUDeviceStatus(
        type="cuda",
        index=index,
        uuid=f"GPU-{index}",
        name=f"GPU {index}",
        memory=MemoryInfo(total=80 * GIB),
        compute_capability="8.0",
    )


def _worker(worker_id):
    return SimpleNamespace(
        id=worker_id,
        name=f"trainer-{worker_id}",
        state=WorkerStateEnum.READY,
        unreachable=False,
        deleted_at=None,
        labels={"post-training": "enabled"},
        cluster_id=2,
        status=SimpleNamespace(
            gpu_devices=[_gpu(0), _gpu(1)], supports_training_gpu_pinning=True
        ),
    )


def _job(job_id, use_vllm):
    return PostTrainingJob(
        id=job_id,
        cluster_id=2,
        dataset_id=3,
        name=f"Job {job_id}",
        recipe="grpo",
        model_id="owner/model",
        max_steps=2,
        state="queued",
        attempt=0,
        min_gpu_memory_gib=20,
        training_options=_options(use_vllm),
    )


@pytest.fixture(autouse=True)
def workers(monkeypatch):
    known = {9: _worker(9), 10: _worker(10)}
    monkeypatch.setattr(post_training, "_vllm_workers", {})
    monkeypatch.setattr(
        post_training,
        "_worker",
        AsyncMock(side_effect=lambda _, __, worker_id: known[worker_id]),
    )
    monkeypatch.setattr(
        post_training, "_busy_with_inference", AsyncMock(return_value=False)
    )
    return known


@pytest_asyncio.fixture
async def database():
    engine = create_async_engine("sqlite+aiosqlite://")
    async with engine.begin() as connection:
        await connection.run_sync(PostTrainingDataset.__table__.create)
        await connection.run_sync(PostTrainingJob.__table__.create)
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


async def _claimed_ids(session, worker_id, vllm_rollout, max_new=2):
    request = PostTrainingClaimsRequest(
        worker_id=worker_id,
        supports_gpu_pinning=True,
        vllm_rollout=vllm_rollout,
        max_new=max_new,
    )
    response = await post_training.claim_training_jobs(request, session, Mock())
    return [item["id"] for item in response["attempts"]]


def test_claims_request_defaults_to_no_vllm():
    assert PostTrainingClaimsRequest(worker_id=9).vllm_rollout is False


@pytest.mark.asyncio
async def test_claims_admit_vllm_jobs_only_to_vllm_workers(database):
    database.add_all([_job(1, use_vllm=True), _job(2, use_vllm=False)])
    await database.commit()

    assert await _claimed_ids(database, 9, vllm_rollout=False) == [2]
    assert (await database.get(PostTrainingJob, 1)).state == "queued"

    assert await _claimed_ids(database, 10, vllm_rollout=True) == [1]
    job = await database.get(PostTrainingJob, 1)
    assert job.state == "claimed" and job.worker_id == 10


@pytest.mark.asyncio
async def test_a_vllm_worker_also_runs_plain_jobs(database):
    database.add_all([_job(1, use_vllm=False), _job(2, use_vllm=True)])
    await database.commit()
    assert await _claimed_ids(database, 9, vllm_rollout=True) == [1, 2]


@pytest.mark.asyncio
async def test_legacy_claim_never_admits_vllm_jobs(database):
    database.add_all([_job(1, use_vllm=True), _job(2, use_vllm=False)])
    await database.commit()
    request = PostTrainingJobClaimRequest(worker_id=9, supports_gpu_pinning=True)
    claim = await post_training.claim_training_job(request, database, Mock())
    assert claim["id"] == 2
    assert (
        await post_training.claim_training_job(
            PostTrainingJobClaimRequest(worker_id=10, supports_gpu_pinning=True),
            database,
            Mock(),
        )
        is None
    )
    assert (await database.get(PostTrainingJob, 1)).state == "queued"


@pytest.mark.asyncio
async def test_queue_reason_names_the_missing_vllm_worker(database, workers):
    database.add_all([_job(1, use_vllm=True), _job(2, use_vllm=False)])
    await database.commit()

    def session_for(*rows):
        return SimpleNamespace(
            exec=AsyncMock(side_effect=[Mock(all=lambda: rows), Mock(all=lambda: [])])
        )

    vllm_job = await database.get(PostTrainingJob, 1)
    plain_job = await database.get(PostTrainingJob, 2)
    # Workers that have not polled yet, or polled without vLLM, cannot run it.
    reason = await post_training._queue_reason(session_for(workers[9]), vllm_job)
    assert reason == "no_vllm_training_worker"
    await _claimed_ids(database, 9, vllm_rollout=False, max_new=0)
    reason = await post_training._queue_reason(session_for(workers[9]), vllm_job)
    assert reason == "no_vllm_training_worker"
    reason = await post_training._queue_reason(session_for(workers[9]), plain_job)
    assert reason == "waiting_for_assignment"

    await _claimed_ids(database, 10, vllm_rollout=True, max_new=0)
    reason = await post_training._queue_reason(
        session_for(workers[9], workers[10]), vllm_job
    )
    assert reason == "waiting_for_assignment"
