import pytest
from sqlalchemy.ext.asyncio import create_async_engine
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.schemas.post_training import PostTrainingJob, PostTrainingMetric
from gpustack.schemas.workers import (
    GPUDeviceStatus,
    MemoryInfo,
    Worker,
    WorkerStateEnum,
    WorkerStatus,
)
from gpustack.server.post_training_calibration import (
    _summarize,
    collect_training_observations,
)
from gpustack.utils.post_training_calibration import (
    calibration_device_signature,
    training_image_digest,
)

_SHA = "a" * 40
_IMAGE = "sha256:" + "b" * 64
_CONFIG = dict(
    owner_id=11,
    cluster_id=1,
    dataset_id=2,
    recipe="dpo",
    model_id="org/model",
    model_source="huggingface",
    teacher_model_id=None,
    teacher_model_source=None,
    options={"max_length": 512},
    max_steps=3,
    model_revision=_SHA,
    teacher_model_revision=None,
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
        dpo_options={"max_length": 512},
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
                    {"dpo_options": {"max_length": 1024}},
                    {"attempt": 2},
                    {"cluster_id": 2},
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
            assert (
                await collect_training_observations(
                    session, **(_CONFIG | {"owner_id": None})
                )
                == []
            )
    finally:
        await engine.dispose()
