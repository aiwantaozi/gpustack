"""Run built-in post-training scorers in reusable, resource-limited processes."""

import asyncio
import importlib
import logging
import os
import pickle
import signal
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from dataclasses import dataclass
from time import sleep
from typing import Any, BinaryIO, Callable, List, Optional

from gpustack import envs
from gpustack.server.post_training_subprocess import parent_is_alive

logger = logging.getLogger(__name__)
_SCORER_NAMES = frozenset(
    {"baseline_score", "custom_scores", "grade_json", "grade_numeric"}
)
_STARTUP_TIMEOUT = 30
_STARTUP_RETRY_DELAY = 1
_IDLE_POLL_SECONDS = 1


class ScorerError(Exception):
    """A scoring failure with no model input or exception details attached."""

    def __init__(self, type_name: Optional[str] = None) -> None:
        self.type_name = type_name or type(self).__name__
        super().__init__(self.type_name)


class ScorerTimeout(ScorerError):
    """The score exceeded its execution deadline."""


class ScorerCrashed(ScorerError):
    """The scoring process became unavailable."""


def _watch_runner(parent_pid: int) -> None:
    if sys.platform == "linux":
        import ctypes

        # The kernel can terminate a scorer even while native code holds the GIL.
        libc = ctypes.CDLL(None)
        if libc.prctl(1, signal.SIGKILL, 0, 0, 0) == 0:  # PR_SET_PDEATHSIG
            if not parent_is_alive(parent_pid):
                os._exit(1)
            return

    def exit_with_parent() -> None:
        while parent_is_alive(parent_pid):
            sleep(1)
        os._exit(1)

    threading.Thread(target=exit_with_parent, daemon=True).start()


def _configure_process(memory_mb: int) -> None:
    if os.name == "posix":
        import resource

        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        os.nice(10)
    if sys.platform != "linux":
        return

    limit = memory_mb * 1024**2
    _, hard_limit = resource.getrlimit(resource.RLIMIT_AS)
    if hard_limit != resource.RLIM_INFINITY:
        limit = min(limit, hard_limit)
    resource.setrlimit(resource.RLIMIT_AS, (limit, limit))


def _scorer_functions() -> dict[str, Callable[..., Any]]:
    importlib.import_module("sympy")
    importlib.import_module("math_verify")
    importlib.import_module("gpustack.third_party.post_training_benchmarks.ifeval")
    from gpustack.server.post_training_benchmarks import score_baseline_case
    from gpustack.server.post_training_scorers import (
        _custom_scores,
        _grade_json,
        _grade_numeric,
    )

    # Parser logs can contain the reference and model output.
    math_logger = logging.getLogger("math_verify")
    math_logger.addHandler(logging.NullHandler())
    math_logger.propagate = False
    return {
        "baseline_score": score_baseline_case,
        "custom_scores": _custom_scores,
        "grade_json": _grade_json,
        "grade_numeric": _grade_numeric,
    }


@dataclass(frozen=True)
class _ScorerPipe:
    reader: BinaryIO
    writer: BinaryIO

    def send(self, value: Any) -> None:
        self.writer.write(pickle.dumps(value, protocol=pickle.HIGHEST_PROTOCOL))
        self.writer.flush()

    def recv(self) -> Any:
        return pickle.load(self.reader)


def _scorer_main(conn: _ScorerPipe, parent_pid: int, memory_mb: int) -> None:
    try:
        _watch_runner(parent_pid)
        _configure_process(memory_mb)
        functions = _scorer_functions()
    except Exception as exc:
        logger.warning("Scoring process initialization failed (%s)", type(exc).__name__)
        return

    try:
        conn.send(None)
        while True:
            name, args = conn.recv()
            try:
                response = (True, functions[name](*args))
            except Exception as exc:
                response = (False, type(exc).__name__)
            conn.send(response)
    except (EOFError, OSError):
        return


def _scorer_entry() -> None:
    parent_pid, memory_mb = map(int, sys.argv[1:])
    # Keep incidental stdout from libraries off the response pipe.
    with os.fdopen(os.dup(sys.stdout.fileno()), "wb") as responses:
        os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
        _scorer_main(_ScorerPipe(sys.stdin.buffer, responses), parent_pid, memory_mb)


def _scorer_command(memory_mb: int) -> list[str]:
    return [
        sys.executable,
        "-m",
        "gpustack.server.post_training_scoring_sandbox",
        str(os.getpid()),
        str(memory_mb),
    ]


@dataclass
class _Request:
    name: str
    args: tuple
    timeout: float
    result: asyncio.Future


class _ScoringProcess:
    def __init__(self, memory_mb: int, executor: ThreadPoolExecutor) -> None:
        child_env = None
        if sys.platform == "linux":
            # Keep BLAS thread stacks within the scorer's address space budget.
            child_env = os.environ | {"OPENBLAS_NUM_THREADS": "1"}
        self.process = subprocess.Popen(
            _scorer_command(memory_mb),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            env=child_env,
        )
        self.conn = _ScorerPipe(self.process.stdout, self.process.stdin)
        self._executor = executor
        self.pending: Optional[asyncio.Future] = None

    def _exchange(self, request: _Request) -> tuple[bool, Any]:
        self.conn.send((request.name, request.args))
        return self.conn.recv()

    def run_io(self, function: Callable, *args) -> asyncio.Future:
        self.pending = asyncio.get_running_loop().run_in_executor(
            self._executor, function, *args
        )
        return self.pending

    async def close(self) -> None:
        if self.process.poll() is None:
            self.process.kill()
        # The subprocess exit releases any thread blocked in the Pipe.
        if self.pending is not None:
            await asyncio.gather(self.pending, return_exceptions=True)
        for stream in (self.conn.reader, self.conn.writer):
            with suppress(OSError):
                stream.close()
        await asyncio.get_running_loop().run_in_executor(
            self._executor, self.process.wait
        )


class ScoringSandbox:
    """Queue scoring requests across a fixed number of spawned processes."""

    def __init__(
        self,
        *,
        processes: Optional[int] = None,
        memory_mb: Optional[int] = None,
        max_calls: Optional[int] = None,
    ) -> None:
        self._memory_mb = (
            envs.POST_TRAINING_SCORER_MEMORY_MB if memory_mb is None else memory_mb
        )
        self._max_calls = (
            envs.POST_TRAINING_SCORER_MAX_CALLS if max_calls is None else max_calls
        )
        self._processes = (
            envs.POST_TRAINING_SCORER_PROCESSES if processes is None else processes
        )
        if min(self._processes, self._memory_mb, self._max_calls) < 1:
            raise ValueError("Scoring pool limits must be positive")
        self._executor = ThreadPoolExecutor(max_workers=self._processes)
        self._requests: asyncio.Queue[_Request] = asyncio.Queue()
        self._workers: List[asyncio.Task] = []
        self._startup: Optional[asyncio.Future] = None
        self._shutdown: Optional[asyncio.Task] = None

    async def start(self) -> None:
        """Spawn every scoring process and wait for its imports to finish."""
        if self._shutdown is not None:
            raise ScorerCrashed()
        if self._startup is None:
            if sys.platform != "linux":
                logger.debug("Skipping scorer address space limit on %s", sys.platform)
            loop = asyncio.get_running_loop()
            ready = [loop.create_future() for _ in range(self._processes)]
            self._workers = [asyncio.create_task(self._serve(slot)) for slot in ready]
            self._startup = asyncio.gather(*ready)
        try:
            await asyncio.shield(self._startup)
        except (ScorerCrashed, asyncio.CancelledError):
            await self.aclose()
            raise

    async def call(self, name: str, *args, timeout: Optional[float] = None) -> Any:
        """Score with a built-in function, timing only execution and IPC."""
        if name not in _SCORER_NAMES:
            raise ValueError("Unknown scorer")
        if self._startup is None or self._shutdown is not None:
            raise ScorerCrashed()
        if timeout is None:
            timeout = envs.POST_TRAINING_SCORER_TIMEOUT_SECONDS
        result = asyncio.get_running_loop().create_future()
        self._requests.put_nowait(_Request(name, args, timeout, result))
        return await result

    async def aclose(self) -> None:
        """Stop scoring, wake pending callers, and reap all scoring processes."""
        if self._shutdown is None:
            self._shutdown = asyncio.create_task(self._close_workers())
        await asyncio.shield(self._shutdown)

    async def _close_workers(self) -> None:
        for worker in self._workers:
            worker.cancel()
        while not self._requests.empty():
            request = self._requests.get_nowait()
            self._requests.task_done()
            if not request.result.done():
                request.result.set_exception(ScorerCrashed())
        await asyncio.gather(*self._workers, return_exceptions=True)
        self._executor.shutdown()

    async def _serve(self, ready: asyncio.Future) -> None:
        try:
            while True:
                try:
                    await self._run_process(ready)
                except ScorerCrashed as exc:
                    if not ready.done():
                        ready.set_exception(exc)
                        return
                    # A replacement that cannot initialize must not strand calls.
                    if not self._requests.empty():
                        result = self._requests.get_nowait().result
                        self._requests.task_done()
                        if not result.done():
                            result.set_exception(ScorerCrashed())
                    await asyncio.sleep(_STARTUP_RETRY_DELAY)
        finally:
            if not ready.done():
                ready.cancel()

    async def _run_process(self, ready: asyncio.Future) -> None:
        try:
            worker = _ScoringProcess(self._memory_mb, self._executor)
        except OSError:
            raise ScorerCrashed() from None

        try:
            try:
                started = worker.run_io(worker.conn.recv)
                await asyncio.wait_for(
                    asyncio.shield(started), timeout=_STARTUP_TIMEOUT
                )
            except (EOFError, OSError):
                raise ScorerCrashed() from None
            if not ready.done():
                ready.set_result(None)

            calls = 0
            while calls < self._max_calls:
                try:
                    async with asyncio.timeout(_IDLE_POLL_SECONDS):
                        request = await self._requests.get()
                except TimeoutError:
                    if worker.process.poll() is not None:
                        return
                    continue
                self._requests.task_done()
                if request.result.cancelled():
                    continue
                calls += 1
                if not await self._score(worker, request):
                    return
        finally:
            cleanup = asyncio.create_task(worker.close())
            try:
                await asyncio.shield(cleanup)
            except asyncio.CancelledError:
                await cleanup
                raise

    async def _score(self, worker: _ScoringProcess, request: _Request) -> bool:
        result = request.result
        try:
            exchange = worker.run_io(worker._exchange, request)
            done, _ = await asyncio.wait(
                (exchange, result),
                timeout=request.timeout,
                return_when=asyncio.FIRST_COMPLETED,
            )
            if result.cancelled():
                return False
            if exchange not in done:
                result.set_exception(ScorerTimeout())
                return False
            success, value = exchange.result()
        except asyncio.CancelledError:
            if not result.done():
                result.set_exception(ScorerCrashed())
            raise
        except (EOFError, OSError):
            result.set_exception(ScorerCrashed())
            return False
        except Exception as exc:
            # A serialization failure can leave the connection out of sync.
            result.set_exception(ScorerError(type(exc).__name__))
            return False

        if success:
            result.set_result(value)
        else:
            result.set_exception(ScorerError(value))
        return True


if __name__ == "__main__":
    _scorer_entry()
