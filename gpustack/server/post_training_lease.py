"""Leader-only reclamation of post-training attempts whose Worker went silent."""

import asyncio
import logging
from datetime import datetime, timedelta, timezone
from typing import Optional

from sqlalchemy import and_, or_, update
from sqlmodel import col, select
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack import envs
from gpustack.schemas.post_training import PostTrainingJob
from gpustack.server.db import async_session

logger = logging.getLogger(__name__)

ACTIVE_STATES = ("claimed", "running", "cancelling")
_CANCELLING_STATES = ("cancelling",)
WORKER_LOST_ERROR = (
    "The training worker stopped reporting. "
    "Resume from the last checkpoint after the worker is back."
)


def _silent_since(cutoff: datetime):
    """Match rows whose last heartbeat (or, before any, last update) is old."""
    heartbeat = col(PostTrainingJob.heartbeat_at)
    return or_(
        heartbeat < cutoff,
        and_(heartbeat.is_(None), col(PostTrainingJob.updated_at) < cutoff),
    )


async def reclaim_lost_attempts(
    session: AsyncSession, now: datetime, lease_seconds: int
) -> list[int]:
    """Seal active attempts whose lease expired.

    Each row is updated with its observed state and attempt in the WHERE
    clause, so a heartbeat or report committed after the scan wins and the row
    is left alone.

    Args:
        session: The database session; committed before returning.
        now: The scan time.
        lease_seconds: The heartbeat lease.

    Returns:
        IDs of the jobs that were sealed.
    """
    cutoff = now - timedelta(seconds=lease_seconds)
    expired = (
        await session.exec(
            select(
                PostTrainingJob.id, PostTrainingJob.attempt, PostTrainingJob.state
            ).where(
                col(PostTrainingJob.state).in_(ACTIVE_STATES), _silent_since(cutoff)
            )
        )
    ).all()
    sealed = []
    for job_id, attempt, state in expired:
        result = await session.exec(
            update(PostTrainingJob)
            .where(
                PostTrainingJob.id == job_id,
                PostTrainingJob.attempt == attempt,
                PostTrainingJob.state == state,
                _silent_since(cutoff),
            )
            .values(
                state="cancelled" if state in _CANCELLING_STATES else "failed",
                error_category="worker_lost",
                error=WORKER_LOST_ERROR,
            )
        )
        if result.rowcount:
            sealed.append(job_id)
    await session.commit()
    return sealed


async def expire_overlong_attempts(
    session: AsyncSession, now: datetime, max_runtime_seconds: Optional[int]
) -> list[int]:
    """Ask attempts running past the runtime budget to cancel.

    Args:
        session: The database session; committed before returning.
        now: The scan time.
        max_runtime_seconds: The budget, or ``None`` for no budget.

    Returns:
        IDs of the jobs moved to ``cancelling``.
    """
    if max_runtime_seconds is None:
        return []
    cutoff = now - timedelta(seconds=max_runtime_seconds)
    overdue = (
        await session.exec(
            select(PostTrainingJob.id, PostTrainingJob.attempt).where(
                col(PostTrainingJob.state).in_(("claimed", "running")),
                col(PostTrainingJob.started_at) < cutoff,
            )
        )
    ).all()
    expired = []
    for job_id, attempt in overdue:
        result = await session.exec(
            update(PostTrainingJob)
            .where(
                PostTrainingJob.id == job_id,
                PostTrainingJob.attempt == attempt,
                col(PostTrainingJob.state).in_(("claimed", "running")),
            )
            .values(
                state="cancelling",
                error_category="timeout",
                error=f"The training attempt exceeded the {max_runtime_seconds}s "
                "runtime limit.",
            )
        )
        if result.rowcount:
            expired.append(job_id)
    await session.commit()
    return expired


class PostTrainingLeaseController:
    """Run lease and runtime checks on the leader every scan interval."""

    def __init__(self, interval: Optional[int] = None):
        self._interval = interval or envs.POST_TRAINING_LEASE_SCAN_INTERVAL

    async def start(self) -> None:
        while True:
            try:
                await self.sweep()
            except Exception as exc:
                logger.error("Post-training lease scan failed (%s)", type(exc).__name__)
            await asyncio.sleep(self._interval)

    async def sweep(self, now: Optional[datetime] = None) -> None:
        now = now or datetime.now(timezone.utc)
        async with async_session() as session:
            lost = await reclaim_lost_attempts(
                session, now, envs.POST_TRAINING_LEASE_SECONDS
            )
            overdue = await expire_overlong_attempts(
                session, now, envs.POST_TRAINING_MAX_RUNTIME_SECONDS
            )
        if lost:
            logger.warning("Reclaimed training jobs from lost workers: %s", lost)
        if overdue:
            logger.info("Cancelling training jobs over the runtime limit: %s", overdue)
