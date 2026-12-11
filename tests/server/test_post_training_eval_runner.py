import asyncio
import os
import pickle
import subprocess
import threading
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, Mock

import pytest
import pytest_asyncio
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import create_async_engine
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.schemas import PostTrainingEvaluationLog, PostTrainingEvaluationTask
from gpustack.server import db, post_training_eval_runner

_NOW = datetime(2026, 12, 9, tzinfo=timezone.utc)


@pytest_asyncio.fixture
async def engine(monkeypatch, tmp_path):
    from gpustack.schemas import PostTrainingCandidateComparison

    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'eval.db'}")
    async with engine.begin() as connection:
        for model in (
            PostTrainingEvaluationTask,
            PostTrainingEvaluationLog,
            PostTrainingCandidateComparison,
        ):
            await connection.run_sync(model.__table__.create)
    monkeypatch.setattr(db, "engine", engine)
    try:
        yield engine
    finally:
        await engine.dispose()


def _task(task_id, owner_id, **fields):
    return PostTrainingEvaluationTask(
        id=task_id,
        name=f"Evaluation {task_id}",
        mode="custom",
        config={},
        targets=[],
        owner_principal_id=owner_id,
        **fields,
    )


async def _insert(engine, *rows):
    async with AsyncSession(engine) as session:
        session.add_all(rows)
        await session.commit()


@pytest.mark.asyncio
async def test_two_runners_cannot_claim_the_same_snapshot_and_stale_lease_is_fenced(
    engine,
):
    from gpustack.server.post_training_eval_lease import (
        claim_lease,
        find_claimable,
        renew_lease,
        requeue_lease,
    )

    await _insert(engine, _task(1, 1, state="running", run_token="legacy"))
    async with db.async_session() as session:
        (seen,) = await find_claimable(
            session, (PostTrainingEvaluationTask,), _NOW, 1, 0
        )

    async def claim(runner_id):
        async with db.async_session() as session:
            result = await claim_lease(session, seen, runner_id, _NOW, 30)
            await session.commit()
            return result

    attempts = await asyncio.gather(claim("runner-1"), claim("runner-2"))
    assert attempts.count(None) == 1
    task, first = next(attempt for attempt in attempts if attempt is not None)
    assert task.run_token != "legacy"
    async with db.async_session() as session:
        assert await renew_lease(session, first, _NOW + timedelta(seconds=10), 30)
        await session.commit()
    async with db.async_session() as session:
        assert not await find_claimable(
            session, (PostTrainingEvaluationTask,), _NOW + timedelta(seconds=35), 1, 0
        )
        expired = _NOW + timedelta(seconds=41)
        (seen,) = await find_claimable(
            session, (PostTrainingEvaluationTask,), expired, 1, 0
        )
        new_runner = "runner-1" if first.runner_id == "runner-2" else "runner-2"
        _, second = await claim_lease(session, seen, new_runner, expired, 30)
        assert not await renew_lease(session, first, expired, 30)
        assert second.run_token != first.run_token
        await requeue_lease(session, first, seen)
        await session.commit()
        assert await renew_lease(session, second, expired, 30)


@pytest.mark.asyncio
@pytest.mark.parametrize("owner_limit", [0, 1, 2])
async def test_claims_balance_owners_and_prioritize_comparisons(
    engine, monkeypatch, owner_limit
):
    from gpustack.schemas import PostTrainingCandidateComparison

    await _insert(
        engine,
        *(_task(task_id, 1) for task_id in range(1, 6)),
        _task(6, 2),
        PostTrainingCandidateComparison(
            candidate_id=7,
            job_id=7,
            owner_principal_id=1,
            stage="baseline",
            candidate_version=1,
            case_digest="cases",
            case_count=1,
            created_by=1,
        ),
    )
    monkeypatch.setattr(
        post_training_eval_runner.envs,
        "POST_TRAINING_EVAL_MAX_RUNNING_PER_OWNER",
        owner_limit,
    )
    runner = post_training_eval_runner.EvalRunner(Mock(), runner_id="runner")
    first, _ = await runner.claim()
    second, _ = await runner.claim()
    assert isinstance(first, PostTrainingCandidateComparison)
    assert second.owner_principal_id == 2
    if owner_limit != 1:
        third, _ = await runner.claim()
        assert third.owner_principal_id == 1
    if owner_limit:
        assert await runner.claim() is None


@pytest.mark.asyncio
@pytest.mark.parametrize("initial_state", ["queued", "running"])
async def test_claim_over_owner_limit_restores_observed_state(
    engine, monkeypatch, initial_state
):
    expired = (
        datetime.now(timezone.utc) - timedelta(minutes=5)
        if initial_state == "running"
        else None
    )
    await _insert(engine, _task(1, 1, state=initial_state, lease_expires_at=expired))

    async def over_limit(*_):
        async with db.async_session() as observer:
            committed = await observer.get(PostTrainingEvaluationTask, 1)
            assert committed.state == "running"
            return True

    with monkeypatch.context() as patches:
        patches.setattr(post_training_eval_runner, "owner_over_limit", over_limit)
        runner = post_training_eval_runner.EvalRunner(Mock(), runner_id="runner")
        assert await runner.claim() is None
    async with db.async_session() as session:
        row = await session.get(PostTrainingEvaluationTask, 1)
        assert row.state == initial_state
        assert row.run_token is row.runner_id is None
        assert row.lease_expires_at == expired

    next_runner = post_training_eval_runner.EvalRunner(Mock(), runner_id="next")
    assert await next_runner.claim() is not None
    async with db.async_session() as session:
        event = (await session.exec(select(PostTrainingEvaluationLog.event))).one()
        assert event == (
            "task_resumed" if initial_state == "running" else "task_started"
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("failure_point", ["owner_over_limit", "lock_lease", "commit"])
async def test_claim_releases_lease_when_post_claim_step_fails(
    engine, monkeypatch, failure_point
):
    await _insert(engine, _task(1, 1))
    runner = post_training_eval_runner.EvalRunner(Mock(), runner_id="runner")

    with monkeypatch.context() as patches:
        if failure_point == "commit":
            # A missing required event makes the log insert fail during commit.
            patches.setattr(
                post_training_eval_runner,
                "record_evaluation_log",
                lambda session, task_id, *args, **kwargs: session.add(
                    PostTrainingEvaluationLog(task_id=task_id, level="info")
                ),
            )
            error = IntegrityError
        else:
            patches.setattr(
                post_training_eval_runner,
                failure_point,
                AsyncMock(side_effect=RuntimeError(failure_point)),
            )
            error = RuntimeError
        with pytest.raises(error):
            await runner.claim()

    async with db.async_session() as session:
        row = await session.get(PostTrainingEvaluationTask, 1)
        assert row.state == "queued"
        assert row.run_token is row.runner_id is row.lease_expires_at is None

    next_runner = post_training_eval_runner.EvalRunner(Mock(), runner_id="next")
    assert await next_runner.claim() is not None


@pytest.mark.asyncio
async def test_lost_heartbeat_cancels_in_flight_execution(engine, monkeypatch):
    await _insert(engine, _task(1, 1))
    runner = post_training_eval_runner.EvalRunner(Mock(), runner_id="runner")
    runner.lease_seconds = 0.03
    task, lease = await runner.claim()
    started = asyncio.Event()
    stopped = asyncio.Event()

    async def execute(*_):
        started.set()
        try:
            await asyncio.Future()
        finally:
            stopped.set()

    monkeypatch.setattr(
        runner.executors[PostTrainingEvaluationTask], "execute", execute
    )
    running = asyncio.create_task(runner.execute(task, lease))
    try:
        await asyncio.wait_for(started.wait(), 1)
        async with db.async_session() as session:
            current = await session.get(PostTrainingEvaluationTask, task.id)
            current.state = "cancelled"
            current.run_token = None
            await session.commit()
        await asyncio.wait_for(running, 1)
        assert stopped.is_set()
    finally:
        running.cancel()
        await asyncio.gather(running, return_exceptions=True)


@pytest.mark.asyncio
async def test_supervisor_restarts_with_capped_backoff(monkeypatch):
    sleeps = []
    process = Mock(returncode=4)
    process.poll.return_value = 4
    spawn = Mock(return_value=process)
    monkeypatch.setattr(post_training_eval_runner, "_spawn_runner", spawn)

    async def sleep(delay):
        sleeps.append(delay)
        if len(sleeps) == 8:
            raise asyncio.CancelledError

    monkeypatch.setattr(post_training_eval_runner.asyncio, "sleep", sleep)
    with pytest.raises(asyncio.CancelledError):
        await post_training_eval_runner.RunnerSupervisor(Mock()).run()
    assert spawn.call_count == 8
    assert sleeps == [1, 2, 4, 8, 16, 32, 60, 60]


@pytest.mark.asyncio
@pytest.mark.parametrize("uptime", [59, 60])
async def test_supervisor_resets_backoff_after_stable_runner(monkeypatch, uptime):
    elapsed = 0
    startup_times = []
    exit_times = []
    lifetimes = iter((0, uptime, 0))

    def spawn(_):
        started = elapsed
        lifetime = next(lifetimes)
        startup_times.append(started)
        return Mock(
            returncode=1,
            poll=Mock(side_effect=lambda: None if elapsed - started < lifetime else 1),
        )

    monkeypatch.setattr(post_training_eval_runner, "_spawn_runner", spawn)
    monkeypatch.setattr(post_training_eval_runner, "monotonic", lambda: elapsed)

    async def sleep(delay):
        nonlocal elapsed
        elapsed += delay

    async def stop(_):
        exit_times.append(elapsed)
        if len(exit_times) == 3:
            raise asyncio.CancelledError

    monkeypatch.setattr(post_training_eval_runner.asyncio, "sleep", sleep)
    monkeypatch.setattr(
        post_training_eval_runner.RunnerSupervisor, "_stop", staticmethod(stop)
    )
    with pytest.raises(asyncio.CancelledError):
        await post_training_eval_runner.RunnerSupervisor(Mock()).run()
    assert startup_times[1] - exit_times[0] == 1
    assert startup_times[2] - exit_times[1] == (1 if uptime >= 60 else 2)


@pytest.mark.asyncio
async def test_supervisor_stops_and_kills_unresponsive_child():
    process = Mock()
    process.poll.return_value = None
    process.wait.side_effect = [subprocess.TimeoutExpired("eval-runner", 10), 0]
    await post_training_eval_runner.RunnerSupervisor._stop(process)
    process.terminate.assert_called_once_with()
    process.kill.assert_called_once_with()
    assert process.wait.call_args_list[0].kwargs == {"timeout": 10}


@pytest.mark.asyncio
async def test_supervisor_reaps_child_when_shutdown_is_cancelled_again(monkeypatch):
    process = Mock()
    process.poll.return_value = None
    monkeypatch.setattr(post_training_eval_runner, "_spawn_runner", lambda _: process)
    joining = asyncio.Event()
    unblock = threading.Event()
    loop = asyncio.get_running_loop()

    def wait(timeout=None):
        if timeout is not None:
            loop.call_soon_threadsafe(joining.set)
            assert unblock.wait(2)
            raise subprocess.TimeoutExpired("eval-runner", timeout)
        return 0

    process.wait.side_effect = wait
    supervisor = post_training_eval_runner.RunnerSupervisor(Mock())
    task = asyncio.create_task(supervisor.run())
    try:
        await asyncio.sleep(0)
        task.cancel()
        await asyncio.wait_for(joining.wait(), 1)
        task.cancel()
    finally:
        unblock.set()
        with pytest.raises(asyncio.CancelledError):
            await task
    process.kill.assert_called_once_with()
    assert process.wait.call_count == 2


def test_runner_launch_uses_dedicated_entry_and_private_config_pipe(monkeypatch):
    cfg = SimpleNamespace(debug=True, token="test-token")
    stdin = MagicMock()
    process = Mock(stdin=stdin)
    popen = Mock(return_value=process)
    monkeypatch.setattr(post_training_eval_runner.subprocess, "Popen", popen)

    assert post_training_eval_runner._spawn_runner(cfg) is process

    command = popen.call_args.args[0]
    assert command[1:] == [
        "-m",
        "gpustack.server.post_training_eval_runner_entry",
        str(os.getpid()),
    ]
    assert popen.call_args.kwargs["stdin"] == subprocess.PIPE
    payload = stdin.__enter__.return_value.write.call_args.args[0]
    assert pickle.loads(payload) == cfg
    stdin.__exit__.assert_called_once()


@pytest.mark.asyncio
async def test_runner_prepares_database_compatibility_and_disposes_engine(monkeypatch):
    from gpustack.server import post_training_scoring_sandbox

    cfg = Mock()
    engine = Mock(dispose=AsyncMock())
    sandbox = Mock(start=AsyncMock(), aclose=AsyncMock())
    executor = Mock(run=AsyncMock())
    calls = Mock()
    calls.engine = AsyncMock(return_value=engine)
    monkeypatch.setattr(post_training_eval_runner, "patch_pg_version_info", calls.patch)
    monkeypatch.setattr(post_training_eval_runner, "init_db_engine", calls.engine)
    monkeypatch.setattr(post_training_eval_runner, "listen_events", calls.listen)
    monkeypatch.setattr(db, "engine", None)
    monkeypatch.setattr(
        post_training_scoring_sandbox, "ScoringSandbox", lambda: sandbox
    )
    monkeypatch.setattr(post_training_eval_runner, "EvalRunner", lambda _: executor)

    await post_training_eval_runner._run_queue(cfg)

    assert [entry[0] for entry in calls.mock_calls] == ["patch", "engine", "listen"]
    assert engine.echo is False
    engine.dispose.assert_awaited_once()
    sandbox.start.assert_awaited_once()
    executor.run.assert_awaited_once()
    sandbox.aclose.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("leader", [False, True])
async def test_server_start_runs_supervisor_on_every_replica(monkeypatch, leader):
    from gpustack.schemas.config import GatewayModeEnum
    from gpustack.server import server as server_module

    cfg = SimpleNamespace(
        external_auth_insecure_skip_tls_verify=False,
        server_role=Mock(return_value=None),
        gateway_mode=GatewayModeEnum.disabled,
        get_api_port=Mock(return_value=1),
    )
    server = server_module.Server(cfg, None)
    supervisor_started = asyncio.Event()

    async def run_supervisor():
        supervisor_started.set()
        await asyncio.Future()

    supervisor = Mock(run=Mock(side_effect=run_supervisor))
    monkeypatch.setattr(
        server_module, "RunnerSupervisor", Mock(return_value=supervisor)
    )
    monkeypatch.setattr(server_module, "evaluation_tasks_enabled", lambda: True)
    monkeypatch.setattr(server_module, "add_signal_handlers_in_loop", Mock())
    monkeypatch.setattr(server_module, "setup_logging", Mock())
    monkeypatch.setattr(server_module, "load_pd_modes", Mock())
    monkeypatch.setattr(server_module, "check_object_store", AsyncMock())
    monkeypatch.setattr(server_module, "create_app", Mock())
    monkeypatch.setattr(
        server_module.uvicorn,
        "Server",
        Mock(
            return_value=SimpleNamespace(
                serve=AsyncMock(side_effect=supervisor_started.wait)
            )
        ),
    )
    for method in (
        "_prepare_data",
        "_init_coordinator",
        "_preload_change_detector_cache",
        "_cleanup_ai_proxy_config",
    ):
        monkeypatch.setattr(server, method, AsyncMock())
    for method in (
        "_run_migrations",
        "_validate_configured_model_catalog",
        "_enqueue_operator_process",
        "_start_sub_processes",
        "_start_benchmark_monitoring_archiver",
        "_start_worker_status_flusher",
        "_start_gateway_metrics_flusher",
        "_start_metrics_exporter",
        "_start_query_count_logger",
        "_start_default_registry_checker",
        "_start_proxy_servers",
        "_start_extension_plugins",
        "_start_gpustack_operator_subscription",
        "_start_scheduler",
        "_start_controllers",
        "_start_extension_plugin_leader_tasks",
        "_start_system_load_collector",
        "_start_update_checker",
        "_start_source_probe",
        "_start_worker_instance_cleaner",
        "_start_usage_details_archiver",
        "_start_resource_usage",
        "_start_worker_syncer",
        "_start_scaling_scheduler",
        "_start_gpustack_operator_settings",
    ):
        monkeypatch.setattr(server, method, Mock())
    training_controller = Mock(start=AsyncMock())
    monkeypatch.setattr(
        server_module,
        "PostTrainingLeaseController",
        Mock(return_value=training_controller),
    )

    async def start_leader():
        if leader:
            server._start_leader_tasks()

    monkeypatch.setattr(server, "_start_leader_only_tasks", start_leader)
    await asyncio.wait_for(server.start(), 1)
    supervisor.run.assert_called_once_with()
    assert training_controller.start.call_count == int(leader)
