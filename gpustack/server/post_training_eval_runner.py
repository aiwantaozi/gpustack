"""Process supervision and shared queue scheduling for post-training evaluations."""

import asyncio
import logging
import os
import pickle
import signal
import socket
import subprocess
import sys
from datetime import datetime, timezone
from time import monotonic
from typing import Optional
from uuid import uuid4

from gpustack import envs
from gpustack.config.config import Config, set_global_config
from gpustack.logging import setup_logging
from gpustack.schemas.post_training_candidates import PostTrainingCandidateComparison
from gpustack.schemas.post_training_eval_tasks import PostTrainingEvaluationTask
from gpustack.server import db
from gpustack.server.db import async_session
from gpustack.server.init_db import init_db_engine, listen_events
from gpustack.server.post_training_eval_lease import (
    ClaimableWork,
    EvalLease,
    EvaluationInterrupted,
    claim_lease,
    find_claimable,
    lock_lease,
    owner_over_limit,
    renew_lease,
    requeue_lease,
)
from gpustack.server.post_training_eval_tasks import record_evaluation_log
from gpustack.server.post_training_subprocess import parent_is_alive
from gpustack.utils.db import patch_pg_version_info

logger = logging.getLogger(__name__)

# The model order breaks ties between work items with the same owner occupancy.
_QUEUES = (PostTrainingCandidateComparison, PostTrainingEvaluationTask)
_WorkItem = PostTrainingCandidateComparison | PostTrainingEvaluationTask


async def _release_claim(lease: EvalLease, seen: ClaimableWork) -> None:
    """Release the claim in a fresh transaction after a failed handoff."""
    try:
        async with async_session() as session:
            await requeue_lease(session, lease, seen)
            await session.commit()
    except Exception as exc:
        logger.warning("Evaluation claim release failed (%s)", type(exc).__name__)


class EvalRunner:
    """Run work from both queues with independent lease heartbeats."""

    def __init__(self, sandbox, *, runner_id: Optional[str] = None):
        from gpustack.server.post_training_candidate_comparisons import (
            CandidateComparisonExecutor,
        )
        from gpustack.server.post_training_eval_tasks import EvaluationTaskExecutor

        suffix = f":{os.getpid()}:{uuid4().hex[:8]}"
        self.runner_id = (
            runner_id or f"{socket.gethostname()[:64 - len(suffix)]}{suffix}"
        )
        self.lease_seconds = envs.POST_TRAINING_EVAL_LEASE_SECONDS
        self.executors = {
            PostTrainingCandidateComparison: CandidateComparisonExecutor(sandbox),
            PostTrainingEvaluationTask: EvaluationTaskExecutor(sandbox),
        }

    async def claim(self) -> Optional[tuple[_WorkItem, EvalLease]]:
        """Choose one work item, re-scanning owner occupancy for each slot."""
        owner_limit = envs.POST_TRAINING_EVAL_MAX_RUNNING_PER_OWNER
        async with async_session() as session:
            candidates = await find_claimable(
                session,
                _QUEUES,
                datetime.now(timezone.utc),
                envs.POST_TRAINING_EVAL_RUNNER_SLOTS,
                owner_limit,
            )

        for seen in candidates:
            lease = None
            try:
                async with async_session() as session:
                    now = datetime.now(timezone.utc)
                    result = await claim_lease(
                        session, seen, self.runner_id, now, self.lease_seconds
                    )
                    if result is None:
                        continue
                    row, lease = result
                    # A fresh transaction can see another runner's committed claim.
                    await session.commit()
                    if await owner_over_limit(
                        session,
                        _QUEUES,
                        row.owner_principal_id,
                        datetime.now(timezone.utc),
                        owner_limit,
                    ):
                        await requeue_lease(session, lease, seen)
                        await session.commit()
                        continue
                    if isinstance(row, PostTrainingEvaluationTask):
                        if not await lock_lease(session, lease):
                            continue
                        record_evaluation_log(
                            session,
                            row.id,
                            (
                                "task_resumed"
                                if seen.state == "running"
                                else "task_started"
                            ),
                            completed=row.completed_cases,
                            total=row.case_count,
                        )
                    await session.commit()
                    return row, lease
            except (Exception, asyncio.CancelledError):
                if lease is not None:
                    await _release_claim(lease, seen)
                raise
        return None

    async def _heartbeat(self, lease: EvalLease) -> None:
        while True:
            await asyncio.sleep(self.lease_seconds / 3)
            try:
                async with async_session() as session:
                    if not await renew_lease(
                        session, lease, datetime.now(timezone.utc), self.lease_seconds
                    ):
                        return
                    await session.commit()
            except Exception as exc:
                logger.warning(
                    "Evaluation lease renewal failed (%s)", type(exc).__name__
                )
                return

    async def execute(self, row: _WorkItem, lease: EvalLease) -> None:
        """Cancel the executor when its lease can no longer be renewed."""
        work = asyncio.create_task(self.executors[lease.model].execute(row, lease))
        heartbeat = asyncio.create_task(self._heartbeat(lease))
        try:
            done, _ = await asyncio.wait(
                (work, heartbeat), return_when=asyncio.FIRST_COMPLETED
            )
            if work in done:
                work.result()
        except EvaluationInterrupted:
            pass
        except Exception as exc:
            logger.error("Evaluation run failed (%s)", type(exc).__name__)
        finally:
            for task in (work, heartbeat):
                task.cancel()
            await asyncio.gather(work, heartbeat, return_exceptions=True)

    async def run(self) -> None:
        """Fill free slots until stopped."""
        active = set()
        try:
            while True:
                for _ in range(envs.POST_TRAINING_EVAL_RUNNER_SLOTS - len(active)):
                    try:
                        result = await self.claim()
                    except Exception as exc:
                        logger.warning(
                            "Evaluation claim failed (%s)", type(exc).__name__
                        )
                        break
                    if result is None:
                        break
                    task = asyncio.create_task(self.execute(*result))
                    active.add(task)
                    task.add_done_callback(active.discard)
                await asyncio.sleep(envs.POST_TRAINING_EVAL_RUNNER_POLL_SECONDS)
        finally:
            pending = list(active)
            for task in pending:
                task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)


def _spawn_runner(cfg: Config) -> subprocess.Popen[bytes]:
    payload = pickle.dumps(cfg, protocol=pickle.HIGHEST_PROTOCOL)
    process = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "gpustack.server.post_training_eval_runner_entry",
            str(os.getpid()),
        ],
        stdin=subprocess.PIPE,
    )
    try:
        # The config may contain credentials, so pass it through a private pipe.
        with process.stdin as stream:
            stream.write(payload)
    except BaseException:
        process.kill()
        process.wait()
        raise
    return process


class RunnerSupervisor:
    """Keep the server's evaluation runner alive and reap it on shutdown."""

    def __init__(self, cfg: Config):
        self._cfg = cfg

    async def run(self) -> None:
        delay = 1
        while True:
            try:
                process = _spawn_runner(self._cfg)
            except Exception:
                logger.warning("Evaluation runner did not start")
            else:
                started_at = monotonic()
                try:
                    while process.poll() is None:
                        await asyncio.sleep(1)
                    if monotonic() - started_at >= 60:
                        delay = 1
                    logger.warning(
                        "Evaluation runner exited with code %s", process.returncode
                    )
                finally:
                    await self._stop(process)
            await asyncio.sleep(delay)
            delay = min(2 * delay, 60)

    @staticmethod
    async def _stop(process: subprocess.Popen[bytes]) -> None:
        reaping = asyncio.get_running_loop().run_in_executor(None, _terminate, process)
        cancelled = False
        while not reaping.done():
            try:
                await asyncio.shield(reaping)
            except asyncio.CancelledError:
                cancelled = True
        reaping.result()
        if cancelled:
            raise asyncio.CancelledError


def _terminate(process: subprocess.Popen[bytes]) -> None:
    if process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


async def _watch_parent(parent_pid: int) -> None:
    """Detect a server exit that bypasses its shutdown handlers."""
    while parent_is_alive(parent_pid):
        await asyncio.sleep(1)


async def _run_queue(cfg: Config) -> None:
    from gpustack.server.post_training_scoring_sandbox import ScoringSandbox

    # The spawned process does not execute the Alembic environment.
    patch_pg_version_info()
    engine = await init_db_engine(cfg.get_database_url())
    db.engine = engine
    try:
        # SQL parameters can include run tokens and inference evidence.
        engine.echo = False
        listen_events(engine)
        sandbox = ScoringSandbox()
        try:
            await sandbox.start()
            await EvalRunner(sandbox).run()
        finally:
            await sandbox.aclose()
    finally:
        await engine.dispose()
        db.engine = None


async def _run(cfg: Config, parent_pid: int) -> None:
    stopped = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, stopped.set)
        except NotImplementedError:
            signal.signal(sig, lambda *_: loop.call_soon_threadsafe(stopped.set))

    tasks = [
        asyncio.create_task(_run_queue(cfg)),
        asyncio.create_task(stopped.wait()),
        asyncio.create_task(_watch_parent(parent_pid)),
    ]
    try:
        done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        for task in done:
            task.result()
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


def run_eval_runner(cfg: Config, *, parent_pid: int) -> None:
    """Initialize the spawned process without API or leader services."""
    set_global_config(cfg)
    setup_logging(cfg.debug)
    try:
        asyncio.run(_run(cfg, parent_pid))
    except Exception as exc:
        logger.error("Evaluation runner stopped (%s)", type(exc).__name__)
        raise SystemExit(1) from None
