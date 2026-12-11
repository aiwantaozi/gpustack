"""Optimistic leases shared by the post-training evaluation queues."""

from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Optional
from uuid import uuid4

from sqlalchemy import and_, func, literal, or_, union_all, update
from sqlmodel import SQLModel, select
from sqlmodel.ext.asyncio.session import AsyncSession


class EvaluationInterrupted(Exception):
    """The run is cancelled or belongs to a different execution."""


@dataclass(frozen=True)
class EvalLease:
    model: type[SQLModel]
    id: int
    run_token: str
    runner_id: str


@dataclass(frozen=True)
class ClaimableWork:
    model: type[SQLModel]
    id: int
    state: str
    run_token: Optional[str]
    lease_expires_at: Optional[datetime] = None


def _visible(model: type[SQLModel]):
    if "deleted_at" in model.__table__.c:
        return model.deleted_at.is_(None)
    return literal(True)


def _claimable(model: type[SQLModel], now: datetime):
    return and_(
        _visible(model),
        or_(
            model.state == "queued",
            and_(
                model.state == "running",
                or_(model.lease_expires_at.is_(None), model.lease_expires_at < now),
            ),
        ),
    )


def _leased(model: type[SQLModel], now: datetime):
    return and_(
        _visible(model),
        model.state == "running",
        model.lease_expires_at >= now,
    )


def _active_owners(models: tuple[type[SQLModel], ...], now: datetime):
    return union_all(
        *(
            select(model.owner_principal_id.label("owner")).where(_leased(model, now))
            for model in models
        )
    ).subquery()


async def find_claimable(
    session: AsyncSession,
    models: tuple[type[SQLModel], ...],
    now: datetime,
    limit: int,
    owner_limit: int,
) -> list[ClaimableWork]:
    """Find a bounded set of eligible jobs in owner, queue priority and ID order."""
    pending = union_all(
        *(
            select(
                literal(priority).label("priority"),
                model.id.label("id"),
                model.state.label("state"),
                model.run_token.label("run_token"),
                model.owner_principal_id.label("owner"),
                model.lease_expires_at.label("lease_expires_at"),
            ).where(_claimable(model, now))
            for priority, model in enumerate(models)
        )
    ).subquery()
    owners = _active_owners(models, now)
    running = (
        select(owners.c.owner, func.count().label("job_count"))
        .group_by(owners.c.owner)
        .subquery()
    )
    occupancy = func.coalesce(running.c.job_count, 0)
    statement = (
        select(
            pending.c.priority,
            pending.c.id,
            pending.c.state,
            pending.c.run_token,
            pending.c.lease_expires_at,
        )
        .select_from(pending)
        .outerjoin(
            running,
            or_(
                pending.c.owner == running.c.owner,
                and_(pending.c.owner.is_(None), running.c.owner.is_(None)),
            ),
        )
        .order_by(occupancy, pending.c.priority, pending.c.id)
        .limit(limit)
    )
    if owner_limit:
        statement = statement.where(occupancy < owner_limit)
    return [
        ClaimableWork(models[priority], row_id, state, token, expires_at)
        for priority, row_id, state, token, expires_at in (
            await session.exec(statement)
        ).all()
    ]


async def claim_lease(
    session: AsyncSession,
    seen: ClaimableWork,
    runner_id: str,
    now: datetime,
    lease_seconds: float,
) -> Optional[tuple[SQLModel, EvalLease]]:
    """Claim exactly the observed token. The caller commits the claim."""
    model = seen.model
    lease = EvalLease(model, seen.id, uuid4().hex, runner_id)
    result = await session.exec(
        update(model)
        .where(
            model.id == seen.id,
            model.run_token == seen.run_token,
            _claimable(model, now),
        )
        .values(
            state="running",
            run_token=lease.run_token,
            runner_id=lease.runner_id,
            lease_expires_at=now + timedelta(seconds=lease_seconds),
        )
        .execution_options(synchronize_session=False)
    )
    if result.rowcount != 1:
        return None
    row = await session.get(model, seen.id, populate_existing=True)
    return row, lease


async def owner_over_limit(
    session: AsyncSession,
    models: tuple[type[SQLModel], ...],
    owner_id: Optional[int],
    now: datetime,
    limit: int,
) -> bool:
    """Check the shared owner cap after the optimistic claim."""
    if not limit:
        return False
    owners = _active_owners(models, now)
    count = await session.exec(
        select(func.count()).select_from(owners).where(owners.c.owner == owner_id)
    )
    return count.one() > limit


def _held_conditions(lease: EvalLease):
    model = lease.model
    return (
        model.id == lease.id,
        model.run_token == lease.run_token,
        model.state == "running",
        _visible(model),
    )


async def lock_lease(session: AsyncSession, lease: EvalLease) -> bool:
    """Lock a held lease to fence associated writes in the same transaction."""
    statement = select(lease.model.id).where(*_held_conditions(lease)).with_for_update()
    return (await session.exec(statement)).first() is not None


def _held_update(lease: EvalLease):
    return (
        update(lease.model)
        .where(*_held_conditions(lease))
        .execution_options(synchronize_session=False)
    )


async def requeue_lease(
    session: AsyncSession, lease: EvalLease, seen: ClaimableWork
) -> None:
    """Make the run claimable again if this runner still holds its token."""
    await session.exec(
        _held_update(lease).values(
            state=seen.state,
            run_token=None,
            runner_id=None,
            lease_expires_at=seen.lease_expires_at if seen.state == "running" else None,
        )
    )


async def renew_lease(
    session: AsyncSession, lease: EvalLease, now: datetime, lease_seconds: float
) -> bool:
    """Extend the lease if the token is still current. The caller commits it."""
    result = await session.exec(
        _held_update(lease).values(
            lease_expires_at=now + timedelta(seconds=lease_seconds),
            updated_at=lease.model.updated_at,
        )
    )
    return result.rowcount == 1
