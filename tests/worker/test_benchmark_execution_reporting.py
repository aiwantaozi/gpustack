import asyncio
import json
from collections import deque
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import httpx
import pytest

from gpustack.worker import benchmark_manager as manager
from gpustack.worker.benchmark.runner import BenchmarkRunner
from gpustack.schemas.benchmark import BenchmarkStateEnum


def _queue_manager(tmp_path, clientset):
    return manager.BenchmarkManager(
        lambda: 3,
        lambda: clientset,
        SimpleNamespace(log_dir=tmp_path, benchmark_dir=tmp_path),
    )


def _queued_benchmark():
    return SimpleNamespace(
        id=8,
        name='queued-benchmark',
        worker_id=3,
        run_id='run-8',
        state=BenchmarkStateEnum.QUEUED,
    )


@pytest.mark.asyncio
async def test_worker_replays_persisted_queue_once(tmp_path, monkeypatch):
    queued = _queued_benchmark()
    monkeypatch.setattr(manager.Benchmark, 'model_validate', lambda data: data)
    requests = []

    def read(request):
        requests.append((request.method, request.url.path))
        return httpx.Response(200, json=vars(queued))

    async with httpx.AsyncClient(
        base_url='http://server', transport=httpx.MockTransport(read)
    ) as client:
        instance = _queue_manager(
            tmp_path,
            SimpleNamespace(
                http_client=SimpleNamespace(get_async_httpx_client=lambda: client)
            ),
        )
        event = SimpleNamespace(type=manager.EventType.CREATED, data=queued)
        instance._handle_benchmark_event(event)
        instance._handle_benchmark_event(event)
        await asyncio.sleep(0)
        assert list(instance._benchmark_queue) == [queued]
        instance._start_benchmark = AsyncMock(side_effect=asyncio.CancelledError)
        with pytest.raises(asyncio.CancelledError):
            await instance._benchmark_queue_worker()

    instance._start_benchmark.assert_awaited_once_with(queued)
    assert requests == [('GET', '/benchmarks/8')]


@pytest.mark.asyncio
async def test_queue_replay_does_not_rearm_a_canceled_execution(tmp_path):
    queued = _queued_benchmark()
    instance = _queue_manager(tmp_path, SimpleNamespace())
    instance._update_benchmark_state = AsyncMock()
    instance._canceled_ids.add(queued.id)

    await instance._enqueue_benchmark(queued)

    assert not instance._benchmark_queue
    assert queued.id in instance._canceled_ids
    instance._update_benchmark_state.assert_not_awaited()


@pytest.mark.asyncio
async def test_queue_replay_retries_a_transient_lookup(tmp_path):
    queued = _queued_benchmark()
    responses = iter((httpx.Response(503), httpx.Response(200, json=vars(queued))))
    transport = httpx.MockTransport(lambda _: next(responses))
    async with httpx.AsyncClient(
        base_url='http://server', transport=transport
    ) as client:
        instance = _queue_manager(
            tmp_path,
            SimpleNamespace(
                http_client=SimpleNamespace(get_async_httpx_client=lambda: client)
            ),
        )
        await instance._enqueue_benchmark(queued)
        assert await instance._next_queued_benchmark() is None
        assert list(instance._benchmark_queue) == [queued]
        assert await instance._next_queued_benchmark() is queued
        assert not instance._benchmark_queue


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'worker_id,run_id,state',
    [
        (4, 'run-8', 'queued'),
        (3, 'old-run', 'queued'),
        (3, 'run-8', 'stopped'),
    ],
)
async def test_queue_replay_drops_ineligible_executions(
    tmp_path, worker_id, run_id, state
):
    view = {"worker_id": worker_id, "run_id": run_id, "state": state}
    transport = httpx.MockTransport(lambda _: httpx.Response(200, json=view))
    async with httpx.AsyncClient(
        base_url='http://server', transport=transport
    ) as client:
        instance = _queue_manager(
            tmp_path,
            SimpleNamespace(
                http_client=SimpleNamespace(get_async_httpx_client=lambda: client)
            ),
        )
        await instance._enqueue_benchmark(_queued_benchmark())
        assert await instance._next_queued_benchmark() is None
        assert not instance._benchmark_queue


@pytest.mark.asyncio
async def test_queued_execution_adopts_its_existing_workload(tmp_path, monkeypatch):
    queued = _queued_benchmark()
    process_factory = Mock()
    monkeypatch.setattr(manager.multiprocessing, 'Process', process_factory)
    deployer = Mock(
        return_value=SimpleNamespace(
            labels={'type': 'benchmark', 'benchmark-name': queued.name}
        )
    )
    monkeypatch.setattr(manager, 'get_workload', deployer)
    instance = _queue_manager(tmp_path, SimpleNamespace())
    instance._update_benchmark_state = AsyncMock(return_value=True)

    await instance._start_benchmark(queued)

    deployer.assert_called_once_with(queued.name)
    process_factory.assert_not_called()
    assert instance._active_benchmark_id == queued.id
    instance._update_benchmark_state.assert_awaited_once_with(
        queued.id, run_id=queued.run_id, state=BenchmarkStateEnum.RUNNING
    )


@pytest.mark.asyncio
async def test_worker_recovers_active_run_before_watching_queue(tmp_path):
    active = SimpleNamespace(id=7, worker_id=3, run_id='run-7')
    other = SimpleNamespace(id=6, worker_id=2, run_id='run-6')
    client = SimpleNamespace(
        list=Mock(return_value=SimpleNamespace(items=[other, active]))
    )
    instance = _queue_manager(tmp_path, SimpleNamespace(benchmarks=client))
    instance._benchmark_queue_worker = AsyncMock()
    observed = []

    async def watch(**kwargs):
        observed.append(
            (instance._active_benchmark_id, instance._benchmark_by_id.get(active.id))
        )
        raise asyncio.CancelledError

    client.awatch = watch
    await instance.watch_benchmarks_event()
    await instance._worker_task
    assert observed == [(active.id, active)]
    assert client.list.call_args.kwargs['use_cache'] is False


@pytest.mark.parametrize(
    'state,worker_id,run_id,released,finalized,dumped',
    [
        ('error', 3, 'run-7', True, True, True),
        ('completed', 3, 'run-7', True, False, True),
        ('stopped', 3, 'run-7', True, True, True),
        ('queued', 3, 'run-7', True, False, False),
        ('running', 3, 'run-7', False, False, False),
        ('error', 4, 'run-7', True, False, False),
        ('running', 4, 'run-7', True, False, False),
        ('error', 3, 'other-run', True, False, False),
        ('running', 3, 'other-run', True, False, False),
    ],
)
def test_terminal_lookup_releases_ended_or_superseded_executions(
    tmp_path, monkeypatch, state, worker_id, run_id, released, finalized, dumped
):
    active = SimpleNamespace(id=7, name='bench-7', worker_id=3, run_id='run-7')
    delete_workload = Mock()
    monkeypatch.setattr(manager, 'delete_workload', delete_workload)
    client = Mock()
    client.get.return_value = httpx.Response(
        200, json={'state': state, 'worker_id': worker_id, 'run_id': run_id}
    )
    instance = _queue_manager(
        tmp_path,
        SimpleNamespace(http_client=SimpleNamespace(get_httpx_client=lambda: client)),
    )
    instance._benchmark_by_id[active.id] = active
    instance._set_active_benchmark(active.id)
    order = []

    def _finalize(b):
        order.append('finalize')

    def _dump(b):
        order.append('dump')
        raise OSError('unreadable log')

    instance._finalize_partial_analysis = Mock(side_effect=_finalize)
    instance._dump_benchmark_logs_to_file = Mock(side_effect=_dump)

    instance._reap_deleted_active_benchmark(set())

    assert instance._active_benchmark_id == (None if released else active.id)
    assert delete_workload.call_count == int(released)
    assert instance._finalize_partial_analysis.call_count == int(finalized)
    assert instance._dump_benchmark_logs_to_file.call_count == int(dumped)
    if finalized and dumped:
        assert order == ['finalize', 'dump']


@pytest.mark.asyncio
async def test_teardown_claim_prevents_reap_and_stop_event_race(tmp_path, monkeypatch):
    import threading

    active = SimpleNamespace(id=7, name='bench-7', worker_id=3, run_id='run-7')
    delete_workload = Mock()
    monkeypatch.setattr(manager, 'delete_workload', delete_workload)
    client = Mock()
    client.get.return_value = httpx.Response(
        200, json={'state': 'stopped', 'worker_id': 3, 'run_id': 'run-7'}
    )
    instance = _queue_manager(
        tmp_path,
        SimpleNamespace(http_client=SimpleNamespace(get_httpx_client=lambda: client)),
    )
    instance._benchmark_by_id[active.id] = active
    instance._set_active_benchmark(active.id)

    entered = threading.Event()
    release = threading.Event()
    finalize_calls = []

    def _slow_finalize(b):
        finalize_calls.append(b.id)
        entered.set()
        release.wait(timeout=2)

    instance._finalize_partial_analysis = _slow_finalize
    instance._dump_benchmark_logs_to_file = Mock()

    reap_thread = threading.Thread(
        target=instance._reap_deleted_active_benchmark, args=(set(),)
    )
    reap_thread.start()
    assert entered.wait(timeout=2)

    await instance._handle_stop_benchmark_event(active)
    release.set()
    reap_thread.join(timeout=2)

    assert finalize_calls == [active.id]
    assert delete_workload.call_count == 1
    assert instance._active_benchmark_id is None


@pytest.mark.asyncio
@pytest.mark.parametrize('outcome', ['rejected', 'error'])
async def test_adopt_queued_workload_stops_orphan_and_offloads_lookup(
    tmp_path, monkeypatch, outcome
):
    import threading

    queued = _queued_benchmark()
    lookup_threads = []
    main_thread = threading.get_ident()

    def _get_workload(name):
        lookup_threads.append(threading.get_ident())
        return SimpleNamespace(labels={'type': 'benchmark', 'benchmark-name': name})

    delete_workload = Mock()
    monkeypatch.setattr(manager, 'get_workload', _get_workload)
    monkeypatch.setattr(manager, 'delete_workload', delete_workload)
    instance = _queue_manager(tmp_path, SimpleNamespace())
    if outcome == 'rejected':
        instance._update_benchmark_state = AsyncMock(return_value=False)
        adopted = await instance._adopt_queued_workload(queued)
        assert adopted is True
    else:
        instance._update_benchmark_state = AsyncMock(
            side_effect=RuntimeError('server failure')
        )
        with pytest.raises(RuntimeError, match='server failure'):
            await instance._adopt_queued_workload(queued)

    assert lookup_threads and lookup_threads[0] != main_thread
    delete_workload.assert_called_once_with(queued.name)
    assert instance._active_benchmark_id is None
    assert queued.id not in instance._benchmark_by_id


@pytest.mark.asyncio
async def test_reenqueue_purges_stale_entries_and_isolates_run_id_cancel(tmp_path):
    old_run = SimpleNamespace(
        id=8, name='bench-8', worker_id=3, run_id='run-old', state=BenchmarkStateEnum.QUEUED
    )
    new_run = SimpleNamespace(
        id=8, name='bench-8', worker_id=3, run_id='run-new', state=BenchmarkStateEnum.PENDING
    )
    instance = _queue_manager(tmp_path, SimpleNamespace())
    instance._benchmark_queue.append(old_run)
    instance._update_benchmark_state = AsyncMock(return_value=True)

    await instance._enqueue_benchmark(new_run)
    # Late cancel for the old run_id must not cancel the new run_id.
    instance._mark_canceled(old_run)

    assert list(instance._benchmark_queue) == [new_run]
    assert not instance._is_canceled(new_run)
    assert instance._is_canceled(old_run)


@pytest.mark.asyncio
async def test_enqueue_does_not_append_when_queued_patch_fails(tmp_path):
    pending = SimpleNamespace(
        id=9, name='bench-9', worker_id=3, run_id='run-9', state=BenchmarkStateEnum.PENDING
    )
    instance = _queue_manager(tmp_path, SimpleNamespace())
    instance._update_benchmark_state = AsyncMock(side_effect=RuntimeError('500'))

    with pytest.raises(RuntimeError, match='500'):
        await instance._enqueue_benchmark(pending)

    assert not instance._benchmark_queue


@pytest.mark.asyncio
async def test_next_queued_benchmark_releases_lock_loops_and_handles_4xx_5xx(tmp_path):
    bad_4xx = SimpleNamespace(
        id=1, name='bad-4xx', worker_id=3, run_id='r1', state=BenchmarkStateEnum.QUEUED
    )
    ineligible = SimpleNamespace(
        id=2, name='ineligible', worker_id=3, run_id='r2', state=BenchmarkStateEnum.QUEUED
    )
    malformed = SimpleNamespace(
        id=3, name='malformed', worker_id=3, run_id='r3', state=BenchmarkStateEnum.QUEUED
    )
    transient = SimpleNamespace(
        id=4, name='transient', worker_id=3, run_id='r4', state=BenchmarkStateEnum.QUEUED
    )
    healthy = SimpleNamespace(
        id=5, name='healthy', worker_id=3, run_id='r5', state=BenchmarkStateEnum.QUEUED
    )
    fresh = SimpleNamespace(
        id=6, name='fresh', worker_id=3, run_id='r6', state=BenchmarkStateEnum.QUEUED
    )

    entered_http = asyncio.Event()
    proceed_http = asyncio.Event()

    async def _handler(request):
        path = request.url.path
        if path == '/benchmarks/1':
            entered_http.set()
            await proceed_http.wait()
            return httpx.Response(422)
        if path == '/benchmarks/2':
            return httpx.Response(
                200, json={'state': 'stopped', 'worker_id': 3, 'run_id': 'r2'}
            )
        if path == '/benchmarks/3':
            return httpx.Response(200, json={})
        if path == '/benchmarks/4':
            return httpx.Response(503)
        if path == '/benchmarks/5':
            return httpx.Response(
                200, json={'state': 'queued', 'worker_id': 3, 'run_id': 'r5'}
            )
        return httpx.Response(404)

    async with httpx.AsyncClient(
        base_url='http://server', transport=httpx.MockTransport(_handler)
    ) as client:
        instance = _queue_manager(
            tmp_path,
            SimpleNamespace(
                http_client=SimpleNamespace(get_async_httpx_client=lambda: client)
            ),
        )
        instance._benchmark_queue.extend(
            [bad_4xx, ineligible, malformed, transient, healthy]
        )

        next_task = asyncio.create_task(instance._next_queued_benchmark())
        await entered_http.wait()
        # _queue_lock must be released during HTTP I/O so enqueueing succeeds immediately.
        await asyncio.wait_for(instance._enqueue_benchmark(fresh), timeout=1.0)
        proceed_http.set()

        picked = await next_task

    assert picked is healthy
    # bad_4xx, ineligible, malformed were dropped; transient was rotated behind fresh.
    assert list(instance._benchmark_queue) == [fresh, transient]


@pytest.mark.parametrize('run_id', ['execution-a', 'execution &x=#?+/%', None])
def test_result_posts_are_bound_to_their_execution(run_id):
    requests = []

    def record(request):
        requests.append(request)
        return httpx.Response(200)

    with httpx.Client(
        base_url='http://server/v2', transport=httpx.MockTransport(record)
    ) as client:
        instance = object.__new__(manager.BenchmarkManager)
        instance._clientset_getter = lambda: SimpleNamespace(
            http_client=SimpleNamespace(get_httpx_client=lambda: client)
        )
        benchmark = SimpleNamespace(id=7, name='bench', run_id=run_id)
        instance._post_metrics_and_results(
            benchmark, SimpleNamespace(model_dump=lambda: {}), []
        )

    assert [request.url.path for request in requests] == [
        '/v2/benchmarks/7/metrics',
        '/v2/benchmarks/7/results',
    ]
    expected = [('run_id', run_id)] if run_id is not None else []
    assert all(request.url.params.multi_items() == expected for request in requests)


def test_runner_failure_patch_includes_execution_identity():
    client = Mock()
    runner = object.__new__(BenchmarkRunner)
    runner._benchmark = SimpleNamespace(run_id='execution-a')
    runner._clientset = SimpleNamespace(
        http_client=SimpleNamespace(get_httpx_client=lambda: client)
    )
    runner._update_benchmark_state(7, state='error')
    assert client.patch.call_args.kwargs['json']['run_id'] == 'execution-a'


@pytest.mark.parametrize(
    'code', ['benchmark_run_changed', 'benchmark_already_executed']
)
def test_retired_writer_ack_releases_local_execution(code):
    response = Mock(status_code=409)
    response.json.return_value = {'details': {'code': code}}
    assert manager.BenchmarkManager._state_patch_landed(7, response) is False
    response.raise_for_status.assert_not_called()


@pytest.mark.parametrize(
    'body',
    [
        {},
        {'details': {'code': 'benchmark_target_changed'}},
        {'details': {'code': 'unrelated_conflict'}},
        {'details': None},
    ],
)
def test_conflicts_that_do_not_retire_an_execution_still_raise(body):
    response = httpx.Response(
        409,
        json=body,
        request=httpx.Request('PATCH', 'http://server/benchmarks/7/state'),
    )
    with pytest.raises(httpx.HTTPStatusError):
        manager.BenchmarkManager._state_patch_landed(7, response)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'code', ['benchmark_run_changed', 'benchmark_already_executed']
)
async def test_retired_enqueue_is_skipped_and_the_next_execution_can_start(code):
    patches = []

    def patch(request):
        patches.append(request)
        if request.url.path == '/benchmarks/7/state':
            return httpx.Response(409, json={'details': {'code': code}})
        return httpx.Response(200)

    async with httpx.AsyncClient(
        base_url='http://server', transport=httpx.MockTransport(patch)
    ) as client:
        instance = object.__new__(manager.BenchmarkManager)
        instance._clientset_getter = lambda: SimpleNamespace(
            http_client=SimpleNamespace(get_async_httpx_client=lambda: client)
        )
        instance._benchmark_queue = deque()
        instance._queue_lock = asyncio.Lock()
        instance._canceled_ids = set()
        instance._torn_down_ids = {}
        instance._active_benchmark_id = None
        started = []

        async def start(benchmark):
            started.append(benchmark.id)
            raise asyncio.CancelledError

        instance._start_benchmark = start
        for id in (7, 8):
            await instance._enqueue_benchmark(
                SimpleNamespace(id=id, name=f'bench-{id}', run_id=f'run-{id}')
            )
        with pytest.raises(asyncio.CancelledError):
            await instance._benchmark_queue_worker()

    assert started == [8]
    assert not instance._benchmark_queue
    assert len(patches) == 2
    assert [request.url.path for request in patches] == [
        '/benchmarks/7/state',
        '/benchmarks/8/state',
    ]


@pytest.mark.asyncio
async def test_start_rejected_for_a_terminal_run_stops_without_posting_error(
    tmp_path, monkeypatch
):
    updates = []

    def patch(request):
        update = json.loads(request.content)
        updates.append(update)
        if update['state'] == 'running':
            return httpx.Response(
                409, json={'details': {'code': 'benchmark_already_executed'}}
            )
        return httpx.Response(200)

    process = Mock(pid=123)
    process.is_alive.return_value = True
    terminate = Mock()
    delete_workload = Mock()
    monkeypatch.setattr(manager.multiprocessing, 'Process', Mock(return_value=process))
    monkeypatch.setattr(
        manager.registration, 'determine_default_registry', lambda _: None
    )
    monkeypatch.setattr(manager, 'terminate_multiprocessing_process', terminate)
    monkeypatch.setattr(manager, 'delete_workload', delete_workload)
    async with httpx.AsyncClient(
        base_url='http://server', transport=httpx.MockTransport(patch)
    ) as client:
        instance = object.__new__(manager.BenchmarkManager)
        instance._clientset_getter = lambda: SimpleNamespace(
            headers={},
            http_client=SimpleNamespace(get_async_httpx_client=lambda: client),
        )
        instance._benchmark_dir = instance._benchmark_log_dir = str(tmp_path)
        instance._config = SimpleNamespace(system_default_container_registry=None)
        instance._provisioning_processes = {}
        instance._benchmark_by_id = {}
        instance._container_log_offset = {}
        instance._last_log_snapshot_at = {}
        instance._partial_synced_count = {}
        instance._last_partial_sync_at = {}
        instance._last_target_check_at = {}
        instance._target_missing_since = {}
        instance._torn_down_ids = {}
        benchmark = SimpleNamespace(id=7, name='bench', run_id='execution-a')

        await instance._start_benchmark(benchmark)

    process.start.assert_called_once()
    terminate.assert_called_once_with(process)
    delete_workload.assert_called_once_with(benchmark.name)
    assert not instance._provisioning_processes
    assert instance._active_benchmark_id is None
    assert updates == [{'run_id': 'execution-a', 'state': 'running', 'pid': 123}]
