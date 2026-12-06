from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from unittest.mock import Mock

import pytest
import pytest_asyncio
from sqlalchemy.ext.asyncio import create_async_engine
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.api.exceptions import ConflictException
from gpustack.routes import post_training
from gpustack.routes.workers import _assert_training_workers_idle
from gpustack.schemas.post_training import (
    PostTrainingJob,
    PostTrainingWorkerReport,
)
from gpustack.server import post_training_lease
from gpustack.server.post_training_lease import (
    PostTrainingLeaseController,
    expire_overlong_attempts,
    reclaim_lost_attempts,
)

_NOW = datetime(2026, 12, 5, 12, tzinfo=timezone.utc)
_LEASE = 300


def _job(job_id, state, *, heartbeat=None, updated=None, started=None, **fields):
    values = dict(
        id=job_id,
        cluster_id=2,
        dataset_id=3,
        name=f"Job {job_id}",
        recipe="sft-lora",
        model_id="owner/model",
        max_steps=5,
        state=state,
        attempt=1,
        worker_id=9,
        heartbeat_at=heartbeat,
        started_at=started,
        checkpoint="checkpoint-4",
    )
    if updated is not None:
        values["updated_at"] = values["created_at"] = updated
    return PostTrainingJob(**(values | fields))


@pytest_asyncio.fixture
async def engine():
    engine = create_async_engine("sqlite+aiosqlite://")
    async with engine.begin() as connection:
        await connection.run_sync(PostTrainingJob.__table__.create)
    yield engine
    await engine.dispose()


@pytest_asyncio.fixture
async def session(engine):
    async with AsyncSession(engine, expire_on_commit=False) as session:
        yield session


async def _states(session):
    rows = (
        await session.exec(
            PostTrainingJob.__table__.select().order_by(PostTrainingJob.id)
        )
    ).all()
    return {row.id: (row.state, row.error_category) for row in rows}


@pytest.mark.asyncio
async def test_expired_leases_are_sealed_by_state(session):
    stale = _NOW - timedelta(seconds=_LEASE + 1)
    fresh = _NOW - timedelta(seconds=_LEASE - 1)
    session.add_all(
        [
            _job(1, "running", heartbeat=stale),
            _job(2, "claimed", heartbeat=stale),
            _job(3, "cancelling", heartbeat=stale),
            _job(4, "running", heartbeat=fresh),
            # Rows written before heartbeats existed fall back to updated_at.
            _job(5, "running", updated=stale),
            _job(6, "running", updated=fresh),
            _job(7, "queued", heartbeat=stale),
            _job(8, "succeeded", heartbeat=stale),
        ]
    )
    await session.commit()

    sealed = await reclaim_lost_attempts(session, _NOW, _LEASE)

    assert sorted(sealed) == [1, 2, 3, 5]
    assert await _states(session) == {
        1: ("failed", "worker_lost"),
        2: ("failed", "worker_lost"),
        3: ("cancelled", "worker_lost"),
        4: ("running", None),
        5: ("failed", "worker_lost"),
        6: ("running", None),
        7: ("queued", None),
        8: ("succeeded", None),
    }
    job = await session.get(PostTrainingJob, 1, populate_existing=True)
    assert "stopped reporting" in job.error
    # A reclaimed attempt keeps its checkpoint so it can be resumed.
    assert job.checkpoint == "checkpoint-4"
    assert await reclaim_lost_attempts(session, _NOW, _LEASE) == []


@pytest.mark.asyncio
async def test_a_heartbeat_after_the_scan_keeps_the_attempt(session, monkeypatch):
    stale = _NOW - timedelta(seconds=_LEASE + 1)
    session.add(_job(1, "running", heartbeat=stale))
    await session.commit()
    original = session.exec

    async def heartbeat_then_update(statement, *args, **kwargs):
        # Simulate a Worker report landing between the scan and the update.
        if statement.is_dml:
            await original(
                PostTrainingJob.__table__.update()
                .where(PostTrainingJob.__table__.c.id == 1)
                .values(heartbeat_at=_NOW)
            )
        return await original(statement, *args, **kwargs)

    monkeypatch.setattr(session, "exec", heartbeat_then_update)
    assert await reclaim_lost_attempts(session, _NOW, _LEASE) == []
    assert (await _states(session))[1] == ("running", None)


@pytest.mark.asyncio
async def test_runtime_limit_asks_attempts_to_cancel(session):
    session.add_all(
        [
            _job(1, "running", heartbeat=_NOW, started=_NOW - timedelta(hours=3)),
            _job(2, "running", heartbeat=_NOW, started=_NOW - timedelta(minutes=5)),
            _job(3, "cancelling", heartbeat=_NOW, started=_NOW - timedelta(hours=3)),
        ]
    )
    await session.commit()
    assert await expire_overlong_attempts(session, _NOW, None) == []
    assert await expire_overlong_attempts(session, _NOW, 3600) == [1]
    states = await _states(session)
    assert states[1] == ("cancelling", "timeout")
    assert states[2] == ("running", None) and states[3] == ("cancelling", None)


@pytest.mark.asyncio
async def test_late_report_after_reclaim_is_rejected_and_worker_can_be_removed(
    session, monkeypatch
):
    stale = _NOW - timedelta(seconds=_LEASE + 1)
    session.add(_job(1, "running", heartbeat=stale))
    await session.commit()
    with pytest.raises(ConflictException):
        await _assert_training_workers_idle(session, [9])

    await reclaim_lost_attempts(session, _NOW, _LEASE)
    await _assert_training_workers_idle(session, [9])

    worker = Mock(id=9, cluster_id=2)
    monkeypatch.setattr(post_training, "_worker", lambda *_: _async(worker))
    report = PostTrainingWorkerReport(worker_id=9, job_id=1, attempt=1, state="running")
    with pytest.raises(ConflictException):
        await post_training.report_training_job(report, session, Mock())

    resumed = await post_training.resume_training_job(1, session, Mock())
    assert resumed.state == "queued" and resumed.error_category is None
    assert resumed.heartbeat_at is None and resumed.assigned_gpus is None


async def _async(value):
    return value


@pytest.mark.asyncio
async def test_controller_sweep_uses_configured_lease(engine, monkeypatch):
    async with AsyncSession(engine, expire_on_commit=False) as session:
        session.add_all(
            [
                _job(1, "running", heartbeat=_NOW - timedelta(seconds=90)),
                _job(2, "running", heartbeat=_NOW, started=_NOW - timedelta(hours=2)),
            ]
        )
        await session.commit()

    @asynccontextmanager
    async def factory():
        async with AsyncSession(engine, expire_on_commit=False) as session:
            yield session

    monkeypatch.setattr(post_training_lease, "async_session", factory)
    monkeypatch.setattr(post_training_lease.envs, "POST_TRAINING_LEASE_SECONDS", 60)
    monkeypatch.setattr(
        post_training_lease.envs, "POST_TRAINING_MAX_RUNTIME_SECONDS", 3600
    )
    await PostTrainingLeaseController().sweep(_NOW)
    async with AsyncSession(engine) as session:
        assert await _states(session) == {
            1: ("failed", "worker_lost"),
            2: ("cancelling", "timeout"),
        }
