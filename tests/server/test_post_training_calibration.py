import pytest
from sqlalchemy.ext.asyncio import create_async_engine
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.schemas.post_training import (
    DpoTrainingOptions,
    PostTrainingJob,
    PostTrainingMetric,
)
from gpustack.schemas.workers import (
    GPUDeviceStatus,
    MemoryInfo,
    Worker,
    WorkerStateEnum,
    WorkerStatus,
)
from gpustack.server.post_training_calibration import (
    _comparable,
    _job_training_options,
    _summarize,
    collect_training_observations,
    oom_floor_gib,
)
from gpustack.utils.post_training_calibration import (
    calibration_device_signature,
    training_image_digest,
)

_SHA = "a" * 40
_IMAGE = "sha256:" + "b" * 64
_OPTIONS = DpoTrainingOptions(max_length=512).model_dump(mode="json")
_EXECUTOR = {"name": "ms-swift", "version": "4.6.1"}
_CONFIG = dict(
    owner_id=11,
    cluster_id=1,
    dataset_id=2,
    recipe="dpo",
    model_id="org/model",
    model_source="huggingface",
    teacher_model_id=None,
    teacher_model_source=None,
    options=_OPTIONS,
    max_steps=3,
    model_revision=_SHA,
    teacher_model_revision=None,
    gpu_count=1,
    executor=_EXECUTOR,
)


def _worker(*, index=0, image=_IMAGE):
    device = GPUDeviceStatus(
        type="cuda",
        index=index,
        uuid=f"GPU-{index}",
        name="A100",
        memory=MemoryInfo(total=80 << 30),
        compute_capability="8.0",
        driver_version="580",
        runtime_version="12.8",
    )
    return Worker(
        id=index + 1,
        name=f"worker{index}",
        labels={"post-training": "enabled"},
        cluster_id=1,
        owner_principal_id=11,
        hostname="node",
        ip=f"10.0.0.{index + 1}",
        ifname="eth0",
        port=10150,
        worker_uuid=f"w{index}",
        state=WorkerStateEnum.READY,
        status=WorkerStatus(
            gpu_devices=[device],
            supports_training_gpu_pinning=True,
            training_image_digest=image,
        ),
    )


def _runtime(worker):
    return {
        "model_revision": _SHA,
        "precision": "bf16",
        "signature": calibration_device_signature(
            worker.status.gpu_devices[0], worker.status.training_image_digest
        ),
    }


def _job(job_id, worker, **updates):
    values = dict(
        id=job_id,
        owner_principal_id=11,
        cluster_id=1,
        dataset_id=2,
        recipe="dpo",
        model_id="org/model",
        model_source="huggingface",
        training_options=_OPTIONS,
        executor=_EXECUTOR | {"image": "trainer:latest", "image_digest": _IMAGE},
        max_steps=3,
        state="succeeded",
        attempt=1,
        name=f"job{job_id}",
        assigned_gpu={"calibration_runtime": _runtime(worker)},
    )
    return PostTrainingJob(**(values | updates))


def test_digest_and_device_signature_require_immutable_image_and_inventory():
    assert training_image_digest("repo/runner:latest") is None
    assert training_image_digest("repo/runner@" + _IMAGE) == _IMAGE
    device = _worker().status.gpu_devices[0]
    assert calibration_device_signature(device, None) is None
    assert (
        calibration_device_signature(
            device.model_copy(update={"runtime_version": None}), _IMAGE
        )
        is None
    )
    assert calibration_device_signature(
        device.model_copy(update={"driver_version": "new"}), _IMAGE
    ) != calibration_device_signature(device, _IMAGE)


def test_only_full_coverage_of_current_gpus_can_qualify():
    one, two = _worker(), _worker(index=1)
    samples = [(_job(1, one), 4.5), (_job(2, two), 5)]
    assert _summarize(samples[:1], [one, two], _SHA, None)[0]["qualified"] is False
    assert _summarize(samples, [one, two], _SHA, None) == [
        {
            "precision": "bf16",
            "peak_reserved_gib": 5,
            "sample_count": 2,
            "qualified": True,
        }
    ]
    for workers, revision in [
        ([one, two], None),
        ([one, two], "d" * 40),
        ([_worker(image=None)], _SHA),
        ([one, two.model_copy(update={"state": WorkerStateEnum.NOT_READY})], _SHA),
    ]:
        assert all(
            not group["qualified"]
            for group in _summarize(samples, workers, revision, None)
        )
    local = _job(3, one, model_source="local_path", model_id="/models/model")
    teacher = _job(
        4,
        one,
        recipe="opd",
        teacher_model_id="org/teacher",
        teacher_model_source="huggingface",
    )
    for job in (local, teacher):
        assert not _summarize([(job, 5)], [one], _SHA, "c" * 40)[0]["qualified"]


@pytest.mark.asyncio
async def test_lookup_limits_owner_dataset_recipe_attempt_and_terminal_state():
    worker = _worker()
    engine = create_async_engine("sqlite+aiosqlite://")
    try:
        async with engine.begin() as conn:
            for table in (Worker, PostTrainingJob, PostTrainingMetric):
                await conn.run_sync(table.__table__.create)
        async with AsyncSession(engine) as session:
            session.add(worker)
            for job_id, changes in enumerate(
                [
                    {},
                    {"owner_principal_id": 12},
                    {"dataset_id": 3},
                    {"state": "failed"},
                    {"training_options": _OPTIONS | {"max_length": 1024}},
                    {"attempt": 2},
                    {"cluster_id": 2},
                    # Multi-GPU and other-executor peaks never size this job.
                    {"gpu_count": 2},
                    {"executor": _EXECUTOR | {"version": "4.5.0"}},
                    {"executor": {"name": "trl", "version": "4.6.1"}},
                    # Legacy-runner rows stay readable but carry no executor.
                    {
                        "training_options": None,
                        "executor": None,
                        "dpo_options": {"max_length": 512},
                    },
                ],
                1,
            ):
                session.add(_job(job_id, worker, **changes))
                session.add(
                    PostTrainingMetric(
                        job_id=job_id,
                        attempt=1,
                        seq=1,
                        step=0,
                        name="resource/cuda_peak_reserved_gib",
                        value=job_id * 5.0,
                    )
                )
            session.add(
                PostTrainingMetric(
                    job_id=1,
                    attempt=1,
                    seq=2,
                    step=1,
                    name="resource/cuda_peak_reserved_gib",
                    value=7.0,
                )
            )
            await session.commit()
            assert await collect_training_observations(session, **_CONFIG) == [
                {
                    "precision": "bf16",
                    "peak_reserved_gib": 7.0,
                    "sample_count": 1,
                    "qualified": True,
                }
            ]
            for override in ({"owner_id": None}, {"executor": None}):
                assert (
                    await collect_training_observations(session, **(_CONFIG | override))
                    == []
                )
    finally:
        await engine.dispose()


@pytest.mark.parametrize(
    ("changes", "gpu_count", "executor", "expected"),
    [
        ({}, 1, _EXECUTOR, True),
        ({"gpu_count": 2}, 2, _EXECUTOR, True),
        ({"gpu_count": 2}, 1, _EXECUTOR, False),
        ({}, 1, _EXECUTOR | {"version": "4.7.0"}, False),
        (
            {"training_options": None, "executor": None, "dpo_options": {"beta": 1}},
            1,
            _EXECUTOR,
            False,
        ),
    ],
)
def test_comparable_jobs_share_options_gpu_count_and_executor(
    changes, gpu_count, executor, expected
):
    job = _job(1, _worker(), **changes)
    assert _comparable(job, _OPTIONS, gpu_count, executor) is expected


def test_legacy_rows_resolve_to_unified_options():
    job = _job(1, _worker(), training_options=None, dpo_options={"max_length": 512})
    resolved = _job_training_options(job)
    assert resolved["max_length"] == 512 and resolved["loss_type"] == "sigmoid"


_OOM_LOOKUP = dict(
    owner_id=11,
    dataset_id=2,
    model_id="org/model",
    model_source="huggingface",
)


@pytest.mark.asyncio
async def test_oom_floor_is_one_gib_above_the_largest_comparable_oom_gpu():
    worker = _worker()
    engine = create_async_engine("sqlite+aiosqlite://")
    try:
        async with engine.begin() as conn:
            await conn.run_sync(PostTrainingJob.__table__.create)
        async with AsyncSession(engine) as session:

            async def floor(**override):
                return await oom_floor_gib(
                    session,
                    override.pop("recipe", "dpo"),
                    override.pop("training_options", _OPTIONS),
                    override.pop("gpu_count", 1),
                    override.pop("executor", _EXECUTOR),
                    **(_OOM_LOOKUP | override),
                )

            assert await floor() is None
            for job_id, changes in enumerate(
                [
                    # Comparable failures, terminal or requeued after a retry.
                    {"state": "failed", "oom_gpu_memory_gib": 24},
                    {"state": "queued", "attempt": 2, "oom_gpu_memory_gib": 32},
                    # Never comparable: another owner, dataset, model, option set,
                    # GPU count or executor, or no OOM at all.
                    {"oom_gpu_memory_gib": 80, "owner_principal_id": 12},
                    {"oom_gpu_memory_gib": 80, "dataset_id": 3},
                    {"oom_gpu_memory_gib": 80, "model_id": "org/other"},
                    {
                        "oom_gpu_memory_gib": 80,
                        "training_options": _OPTIONS | {"max_length": 1024},
                    },
                    {"oom_gpu_memory_gib": 80, "gpu_count": 2},
                    {
                        "oom_gpu_memory_gib": 80,
                        "executor": _EXECUTOR | {"version": "4.5.0"},
                    },
                    {"oom_gpu_memory_gib": None},
                ],
                1,
            ):
                session.add(_job(job_id, worker, **changes))
            await session.commit()

            assert await floor() == 33
            assert await floor(gpu_count=2) == 81
            for override in (
                {"owner_id": None},
                {"executor": None},
                {"recipe": "sft-lora"},
                {"training_options": _OPTIONS | {"max_length": 4096}},
                {"model_source": "modelscope"},
            ):
                assert await floor(**override) is None
    finally:
        await engine.dispose()
