import asyncio
import os
import signal
import subprocess
import sys
import time
from contextlib import asynccontextmanager

import pytest

from gpustack.server import post_training_scoring_sandbox as scoring
from gpustack.third_party.post_training_benchmarks import math_grader


def _probe(operation="pid", delay=0):
    if operation == "sleep":
        time.sleep(delay)
    elif operation == "crash":
        os._exit(3)
    elif operation == "memory":
        raise MemoryError("Private scorer input")
    elif operation == "limit":
        import resource

        return resource.getrlimit(resource.RLIMIT_AS)
    return os.getpid()


def _probe_worker():
    scoring._scorer_functions = lambda: {"baseline_score": _probe}
    scoring._scorer_entry()


@pytest.fixture
def probe_sandbox(monkeypatch):
    scorer_command = scoring._scorer_command

    def probe_command(memory_mb):
        executable, _, _, *args = scorer_command(memory_mb)
        return [
            executable,
            "-c",
            "from tests.server.test_post_training_scoring_sandbox import _probe_worker;"
            "_probe_worker()",
            *args,
        ]

    monkeypatch.setattr(scoring, "_scorer_command", probe_command)

    @asynccontextmanager
    async def start(**options):
        sandbox = scoring.ScoringSandbox(processes=1, **options)
        try:
            await sandbox.start()
            yield sandbox
        finally:
            await sandbox.aclose()

    return start


@pytest.mark.asyncio
async def test_reuses_scoring_process_and_rejects_unknown_functions(probe_sandbox):
    async with probe_sandbox() as sandbox:
        pid = await asyncio.wait_for(sandbox.call("baseline_score"), timeout=1)
        assert pid != os.getpid()
        with pytest.raises(ValueError, match="Unknown scorer"):
            await sandbox.call("not_allowed")
        assert await sandbox.call("baseline_score") == pid


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("operation", "exception"),
    [("sleep", scoring.ScorerTimeout), ("crash", scoring.ScorerCrashed)],
)
async def test_replaces_unusable_scoring_process(probe_sandbox, operation, exception):
    async with probe_sandbox() as sandbox:
        pid = await sandbox.call("baseline_score")
        with pytest.raises(exception):
            await sandbox.call("baseline_score", operation, 5, timeout=0.15)
        assert await sandbox.call("baseline_score") != pid
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)


@pytest.mark.asyncio
async def test_worker_error_exposes_only_the_exception_type(probe_sandbox):
    async with probe_sandbox() as sandbox:
        pid = await sandbox.call("baseline_score")
        with pytest.raises(scoring.ScorerError, match="^MemoryError$") as error:
            await sandbox.call("baseline_score", "memory")
        assert error.value.type_name == "MemoryError"
        assert await sandbox.call("baseline_score") == pid


@pytest.mark.asyncio
async def test_serialization_failure_does_not_strand_the_slot(probe_sandbox):
    async with probe_sandbox() as sandbox:
        pid = await sandbox.call("baseline_score")

        with pytest.raises(scoring.ScorerError, match="^AttributeError$"):
            await sandbox.call("baseline_score", lambda: None)

        assert await sandbox.call("baseline_score") != pid


@pytest.mark.asyncio
async def test_detects_an_idle_worker_exit(monkeypatch, probe_sandbox):
    monkeypatch.setattr(scoring, "_IDLE_POLL_SECONDS", 0.05)
    async with probe_sandbox() as sandbox:
        pid = await sandbox.call("baseline_score")
        os.kill(pid, signal.SIGKILL)
        await asyncio.sleep(0.2)
        assert await sandbox.call("baseline_score") != pid


@pytest.mark.asyncio
async def test_recycles_worker_after_call_limit(probe_sandbox):
    async with probe_sandbox(max_calls=2) as sandbox:
        pid = await sandbox.call("baseline_score")
        assert await sandbox.call("baseline_score") == pid
        assert await sandbox.call("baseline_score") != pid
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)


@pytest.mark.asyncio
async def test_timeout_excludes_time_waiting_for_a_worker(probe_sandbox):
    async with probe_sandbox() as sandbox:
        first = asyncio.create_task(sandbox.call("baseline_score", "sleep", 0.3))
        await asyncio.sleep(0)
        assert await sandbox.call("baseline_score", timeout=0.1) == await first


@pytest.mark.asyncio
async def test_cancelling_in_flight_call_releases_its_worker(probe_sandbox):
    async with probe_sandbox() as sandbox:
        pid = await sandbox.call("baseline_score")
        call = asyncio.create_task(sandbox.call("baseline_score", "sleep", 5))
        await asyncio.sleep(0.1)
        call.cancel()
        with pytest.raises(asyncio.CancelledError):
            await call
        assert await sandbox.call("baseline_score") != pid
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)


@pytest.mark.asyncio
async def test_shutdown_reaps_worker_and_wakes_pending_callers(probe_sandbox):
    async with probe_sandbox() as sandbox:
        pid = await sandbox.call("baseline_score")
        active = asyncio.create_task(sandbox.call("baseline_score", "sleep", 5))
        queued = asyncio.create_task(sandbox.call("baseline_score"))
        await asyncio.sleep(0.1)
        await sandbox.aclose()
        for call in (active, queued):
            with pytest.raises(scoring.ScorerCrashed):
                await asyncio.wait_for(call, timeout=1)
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)


@pytest.mark.asyncio
@pytest.mark.skipif(sys.platform != "linux", reason="RLIMIT_AS is applied on Linux")
async def test_applies_address_space_limit(probe_sandbox):
    async with probe_sandbox(memory_mb=128) as sandbox:
        limit = 128 * 1024**2
        assert await sandbox.call("baseline_score", "limit") == (limit, limit)


@pytest.mark.asyncio
async def test_dispatches_builtin_scoring_functions_without_server_imports(
    monkeypatch, capfd, tmp_path
):
    # A multiprocessing spawn that replays the CLI's top-level imports is heavy
    # even when the scorers themselves have a small import graph.
    parent_entry = tmp_path / "server_cli.py"
    parent_entry.write_text("import fastapi\nimport sqlmodel\n")
    parent_main = sys.modules["__main__"]
    monkeypatch.setattr(parent_main, "__spec__", None)
    monkeypatch.setattr(parent_main, "__file__", str(parent_entry), raising=False)
    monkeypatch.setenv("PYTHONPROFILEIMPORTTIME", "1")
    sandbox = scoring.ScoringSandbox(processes=1)
    try:
        await sandbox.start()
        assert await sandbox.call(
            "baseline_score",
            {"suite": "math-500", "reference": r"\frac{1}{4}"},
            r"\boxed{\frac{2}{8}}",
        ) == {"accuracy": 1.0}
        assert (await sandbox.call("grade_json", '{"a": 1}', '{"a": 1}'))["correct"]
        assert (await sandbox.call("grade_numeric", "1e1", "10"))["correct"]
        assert await sandbox.call("custom_scores", "10", "10", ["numeric"]) == {
            "numeric": 1.0
        }
    finally:
        await sandbox.aclose()

    imported = {
        line.rsplit("|", 1)[-1].strip()
        for line in capfd.readouterr().err.splitlines()
        if line.startswith("import time:")
    }
    assert "gpustack.server.post_training_benchmarks" in imported
    assert not imported.intersection(
        {"gpustack.cmd", "gpustack.server.server", "sqlmodel", "fastapi"}
    )


def test_symbolic_math_runs_in_current_process(monkeypatch):
    def fail_if_spawned(*args, **kwargs):
        pytest.fail("Symbolic scoring spawned a subprocess")

    monkeypatch.setattr(subprocess, "run", fail_if_spawned)
    assert math_grader.equivalent(r"\frac{1}{4}", r"\frac{2}{8}")
