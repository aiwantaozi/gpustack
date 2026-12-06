"""Unified training options, multi-GPU admission, leases and forced cancellation."""

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
import pytest_asyncio
from pydantic import ValidationError
from sqlalchemy.ext.asyncio import create_async_engine
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.api.exceptions import ConflictException, InvalidException
from gpustack.routes import post_training
from gpustack.schemas.post_training import (
    PostTrainingClaim,
    PostTrainingClaimsRequest,
    PostTrainingDataset,
    PostTrainingJob,
    PostTrainingJobClaimRequest,
    PostTrainingJobCreate,
    PostTrainingJobPublic,
    PostTrainingWorkerReport,
)
from gpustack.schemas.workers import GPUDeviceStatus, MemoryInfo, WorkerStateEnum
from gpustack.server import post_training_sizing
from gpustack.utils.post_training import GIB

_ROWS = [{"messages": [{"role": "user", "content": "1 + 1?"}], "answer": "2"}]


def _create(**fields):
    return PostTrainingJobCreate.model_validate(
        {"name": "Job", "dataset_id": 3, "recipe": "sft-lora"} | fields
    )


def _gpu(index, gib, capability="8.0"):
    return GPUDeviceStatus(
        type="cuda",
        index=index,
        uuid=f"GPU-00000000-0000-0000-0000-{index:012}",
        name=f"GPU {index}",
        memory=MemoryInfo(total=gib * GIB),
        compute_capability=capability,
    )


def _worker(*devices, worker_id=9, pinning=True, **updates):
    fields = {
        "id": worker_id,
        "name": f"trainer-{worker_id}",
        "state": WorkerStateEnum.READY,
        "unreachable": False,
        "deleted_at": None,
        "labels": {"post-training": "enabled"},
        "cluster_id": 2,
        "status": SimpleNamespace(
            gpu_devices=list(devices), supports_training_gpu_pinning=pinning
        ),
    }
    return SimpleNamespace(**(fields | updates))


def _job(job_id, **updates):
    fields = dict(
        id=job_id,
        cluster_id=2,
        dataset_id=3,
        name=f"Job {job_id}",
        recipe="sft-lora",
        model_id="owner/model",
        max_steps=2,
        state="queued",
        attempt=0,
        worker_id=None,
        min_gpu_memory_gib=20,
    )
    return PostTrainingJob(**(fields | updates))


# --- Training option schema -------------------------------------------------


@pytest.mark.parametrize(
    ("recipe", "expected"),
    [
        ("sft-lora", {"learning_rate": 1e-4, "max_length": 2048, "lora_alpha": 32}),
        ("dpo", {"beta": 0.1, "loss_type": "sigmoid", "learning_rate": 1e-4}),
        (
            "grpo",
            {
                "learning_rate": 1e-5,
                "num_generations": 8,
                "beta": 0.04,
                "use_vllm": False,
                "gradient_accumulation_steps": 8,
            },
        ),
        ("agentic-grpo", {"max_turns": 4, "max_completion_length": 512}),
        ("opd", {"lmbda": 1.0, "beta": 0.5, "temperature": 0.9}),
    ],
)
def test_recipe_defaults_and_step_compatibility(recipe, expected):
    payload = _create(recipe=recipe)
    options = payload.training_options.model_dump()
    assert options.items() >= expected.items()
    assert options["target_modules"] == "all-linear"
    assert options["distributed"] == "ddp" and options["num_train_epochs"] is None
    assert payload.max_steps == 5 and payload.gpu_count == 1


@pytest.mark.parametrize(
    ("fields", "match"),
    [
        ({"training_options": {"learning_rate": 0.02}}, "less than or equal"),
        ({"training_options": {"per_device_train_batch_size": 65}}, "less than"),
        ({"training_options": {"beta": 0.1}}, "Extra inputs"),
        ({"training_options": {"lora_rank": "8"}}, "valid integer"),
        ({"training_options": {"target_modules": ["q_proj;rm"]}}, "pattern"),
        ({"training_options": {"target_modules": []}}, "between 1 and 32"),
        ({"training_options": {"distributed": "fsdp"}}, "ddp"),
        ({"gpu_count": 9}, "less than or equal to 8"),
        ({"gpu_count": 0}, "greater than or equal to 1"),
        ({"max_steps": 100001}, "less than or equal"),
        (
            {"max_steps": 3, "training_options": {"num_train_epochs": 1}},
            "either max_steps",
        ),
        ({"recipe": "dpo", "training_options": {"loss_type": "kto"}}, "sigmoid"),
        (
            {
                "recipe": "grpo",
                "gpu_count": 2,
                "training_options": {
                    "num_generations": 8,
                    "gradient_accumulation_steps": 3,
                },
            },
            "divisible by num_generations",
        ),
        ({"recipe": "opd", "training_options": {"use_vllm": True}}, "Extra inputs"),
    ],
)
def test_training_options_are_validated_per_recipe(fields, match):
    with pytest.raises(ValidationError, match=match):
        _create(**fields)


def test_epochs_replace_the_step_budget_and_grpo_scales_with_gpus():
    payload = _create(training_options={"num_train_epochs": 1.5})
    assert payload.max_steps is None
    assert payload.training_options.num_train_epochs == 1.5
    grpo = _create(
        recipe="grpo",
        gpu_count=4,
        training_options={"per_device_train_batch_size": 2, "num_generations": 8},
    )
    assert grpo.training_options.gradient_accumulation_steps == 1
    assert (
        _create(recipe="grpo", gpu_count=3).training_options.model_dump()[
            "gradient_accumulation_steps"
        ]
        == 8
    )


def test_legacy_options_convert_unless_unified_options_are_sent():
    legacy = _create(recipe="dpo", dpo_options={"beta": 0.3, "max_length": 768})
    assert legacy.training_options.beta == 0.3
    assert legacy.training_options.max_length == 768
    # Unset legacy values take the unified defaults rather than legacy ones.
    assert legacy.training_options.lora_alpha == 32
    both = _create(
        recipe="dpo", dpo_options={"beta": 0.3}, training_options={"beta": 0.5}
    )
    assert both.training_options.beta == 0.5


@pytest.mark.parametrize("completion", [96, 8])
def test_public_job_presents_legacy_rows_in_the_unified_shape(completion):
    # 8 tokens was valid for the older runner but is below today's minimum;
    # the job still shows the value it ran with.
    gpu = {"index": 1, "uuid": "GPU-1", "name": "GPU 1", "memory_bytes": 24 * GIB}
    now = datetime.now(timezone.utc)
    legacy = PostTrainingJob(
        id=8,
        cluster_id=2,
        dataset_id=3,
        name="Legacy",
        recipe="opd",
        model_id="owner/model",
        teacher_model_id="owner/teacher",
        max_steps=5,
        opd_options={
            "learning_rate": 0.0002,
            "per_device_train_batch_size": 1,
            "gradient_accumulation_steps": 1,
            "lora_rank": 8,
            "lora_alpha": 16,
            "max_completion_length": completion,
            "temperature": 1.0,
            "top_p": 1.0,
            "beta": 0.5,
        },
        assigned_gpu=gpu,
        state="succeeded",
        attempt=1,
        created_at=now,
        updated_at=now,
    )
    public = PostTrainingJobPublic.model_validate(legacy, from_attributes=True)
    assert public.gpu_count == 1
    assert [item.model_dump() for item in public.assigned_gpus] == [gpu]
    assert public.training_options["learning_rate"] == 0.0002
    assert public.training_options["lora_alpha"] == 16
    assert public.training_options["max_completion_length"] == completion
    assert public.training_options["lmbda"] == 1.0
    assert "top_p" not in public.training_options
    assert public.executor is None and public.error_category is None


# --- Admission -------------------------------------------------------------


@pytest_asyncio.fixture
async def database():
    engine = create_async_engine("sqlite+aiosqlite://")
    async with engine.begin() as connection:
        await connection.run_sync(PostTrainingDataset.__table__.create)
        await connection.run_sync(PostTrainingJob.__table__.create)
    async with AsyncSession(engine, expire_on_commit=False) as session:
        session.add(
            PostTrainingDataset(
                id=3,
                name="Rows",
                rows=_ROWS,
                validation_rows=[],
                evaluation_rows=[],
                row_count=1,
                validation_row_count=0,
                evaluation_row_count=0,
            )
        )
        await session.commit()
        yield session
    await engine.dispose()


def _admit(monkeypatch, *workers):
    by_id = {worker.id: worker for worker in workers}
    monkeypatch.setattr(
        post_training,
        "_worker",
        AsyncMock(side_effect=lambda _, __, worker_id: by_id[worker_id]),
    )
    monkeypatch.setattr(
        post_training, "_busy_with_inference", AsyncMock(return_value=False)
    )


async def _claims(session, worker_id=9, **fields):
    request = PostTrainingClaimsRequest(
        worker_id=worker_id, supports_gpu_pinning=True, **fields
    )
    response = await post_training.claim_training_jobs(request, session, Mock())
    return [PostTrainingClaim.model_validate(item) for item in response["attempts"]]


@pytest.mark.asyncio
async def test_claims_pick_smallest_fitting_gpus_without_overlap(monkeypatch, database):
    worker = _worker(_gpu(0, 80), _gpu(1, 24), _gpu(2, 24), _gpu(3, 16), _gpu(4, 48))
    _admit(monkeypatch, worker)
    database.add_all(
        [
            _job(1, gpu_count=2, min_gpu_memory_gib=20),
            _job(2, gpu_count=2, min_gpu_memory_gib=20),
            _job(3, gpu_count=2, min_gpu_memory_gib=20),
        ]
    )
    await database.commit()

    first = await _claims(database)
    assert [claim.id for claim in first] == [1]
    assert [gpu.index for gpu in first[0].assigned_gpus] == [1, 2]
    assert first[0].assigned_gpu.index == 1
    assert first[0].gpu_count == len(first[0].assigned_gpus) == 2
    assert first[0].executor == {
        "name": "ms-swift",
        "version": "4.6.1",
        "image": None,
        "image_digest": None,
    }
    assert first[0].training_options["max_length"] == 2048

    # The next poll renews job 1 and admits job 2 on the remaining fitting GPUs.
    second = await _claims(database)
    assert [claim.id for claim in second] == [1, 2]
    assert [gpu.index for gpu in second[1].assigned_gpus] == [0, 4]
    used = [gpu.uuid for claim in second for gpu in claim.assigned_gpus]
    assert len(used) == len(set(used)) == 4

    # Only GPU 3 (16 GiB) is free; job 3 stays queued.
    third = await _claims(database, max_new=2)
    assert [claim.id for claim in third] == [1, 2]
    assert (await database.get(PostTrainingJob, 3)).state == "queued"


@pytest.mark.asyncio
async def test_claim_heartbeat_and_max_new(monkeypatch, database):
    worker = _worker(_gpu(0, 24), _gpu(1, 24), _gpu(2, 24))
    _admit(monkeypatch, worker)
    database.add_all([_job(job_id) for job_id in (1, 2, 3)])
    await database.commit()
    claims = await _claims(database, max_new=2)
    assert [claim.id for claim in claims] == [1, 2]
    started = {claim.id: claim.heartbeat_at for claim in claims}
    assert all(claim.started_at == claim.heartbeat_at for claim in claims)

    stale = datetime.now(timezone.utc) - timedelta(minutes=30)
    for job_id in (1, 2):
        (await database.get(PostTrainingJob, job_id)).heartbeat_at = stale
    await database.commit()
    renewed = await _claims(database, max_new=0)
    assert [claim.id for claim in renewed] == [1, 2]
    assert all(claim.heartbeat_at > started[claim.id] for claim in renewed)
    assert (await database.get(PostTrainingJob, 3)).state == "queued"


@pytest.mark.asyncio
async def test_two_workers_never_share_a_job_or_gpu(monkeypatch, database):
    first, second = _worker(_gpu(0, 24), worker_id=9), _worker(
        _gpu(0, 24), worker_id=10
    )
    _admit(monkeypatch, first, second)
    database.add_all([_job(1), _job(2)])
    await database.commit()
    one = await _claims(database, worker_id=9, max_new=2)
    two = await _claims(database, worker_id=10, max_new=2)
    assert [claim.id for claim in one] == [1]
    assert [claim.id for claim in two] == [2]
    assert one[0].worker_id == 9 and two[0].worker_id == 10


@pytest.mark.asyncio
async def test_unsized_jobs_take_one_whole_gpu(monkeypatch, database):
    worker = _worker(_gpu(0, 24), _gpu(1, 80), _gpu(2, 48))
    _admit(monkeypatch, worker)
    estimate = {"method": "unavailable", "assumptions": ["estimator_not_installed"]}
    database.add_all(
        [
            _job(1, min_gpu_memory_gib=None, resource_estimate=estimate),
            _job(2, min_gpu_memory_gib=None, resource_estimate=estimate),
            _job(3, min_gpu_memory_gib=None, resource_estimate=estimate, gpu_count=2),
        ]
    )
    await database.commit()
    claims = await _claims(database, max_new=3)
    assert [claim.id for claim in claims] == [1, 2]
    assert [claim.assigned_gpus[0].index for claim in claims] == [1, 2]
    assert claims[0].assigned_gpus[0].required_memory_gib is None
    assert claims[0].min_gpu_memory_gib is None
    assert (await database.get(PostTrainingJob, 3)).state == "queued"


@pytest.mark.asyncio
async def test_unpinned_attempt_holds_the_whole_worker(monkeypatch, database):
    worker = _worker(_gpu(0, 24), _gpu(1, 24), pinning=False)
    _admit(monkeypatch, worker)
    database.add_all(
        [_job(1, min_gpu_memory_gib=None), _job(2, min_gpu_memory_gib=None)]
    )
    await database.commit()
    request = dict(supports_gpu_pinning=False, max_new=2)
    response = await post_training.claim_training_jobs(
        PostTrainingClaimsRequest(worker_id=9, **request), database, Mock()
    )
    assert [item["id"] for item in response["attempts"]] == [1]
    assert response["attempts"][0]["assigned_gpus"] == []


@pytest.mark.asyncio
async def test_legacy_claim_only_takes_single_gpu_jobs(monkeypatch, database):
    worker = _worker(_gpu(0, 24), _gpu(1, 24))
    _admit(monkeypatch, worker)
    database.add_all([_job(1, gpu_count=2), _job(2)])
    await database.commit()
    request = PostTrainingJobClaimRequest(worker_id=9, supports_gpu_pinning=True)
    claim = await post_training.claim_training_job(request, database, Mock())
    assert claim["id"] == 2 and claim["gpu_count"] == 1
    assert claim["assigned_gpus"] == [claim["assigned_gpu"]]
    assert claim["executor"]["name"] == "ms-swift"
    assert (await database.get(PostTrainingJob, 1)).state == "queued"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("devices", "active", "reason"),
    [
        ([_gpu(0, 24)], [], "insufficient_gpu_count"),
        ([_gpu(0, 24), _gpu(1, 16)], [], "insufficient_gpu_count"),
        ([_gpu(0, 24), _gpu(1, 24)], [[1]], "insufficient_free_gpus"),
        ([_gpu(0, 24), _gpu(1, 24), _gpu(2, 24)], [[1]], "waiting_for_assignment"),
    ],
)
async def test_queue_reason_counts_free_gpus(monkeypatch, devices, active, reason):
    worker = _worker(*devices)
    attempts = [
        _job(
            100 + offset,
            state="running",
            worker_id=9,
            assigned_gpus=[{"uuid": _gpu(index, 24).uuid} for index in indexes],
        )
        for offset, indexes in enumerate(active)
    ]
    session = SimpleNamespace(
        exec=AsyncMock(
            side_effect=[Mock(all=lambda: [worker]), Mock(all=lambda: attempts)]
        )
    )
    monkeypatch.setattr(
        post_training, "_busy_with_inference", AsyncMock(return_value=False)
    )
    assert await post_training._queue_reason(session, _job(1, gpu_count=2)) == reason


# --- Reports and cancellation ----------------------------------------------


def _report(**fields):
    return PostTrainingWorkerReport.model_validate(
        {"worker_id": 9, "job_id": 1, "attempt": 1, "state": "running"} | fields
    )


@pytest.mark.asyncio
async def test_reports_renew_lease_and_record_executor_and_category(
    monkeypatch, database
):
    _admit(monkeypatch, _worker(_gpu(0, 24)))
    database.add(_job(1, oom_retry_limit=0))
    await database.commit()
    await _claims(database)
    job = await database.get(PostTrainingJob, 1)
    job.heartbeat_at = datetime.now(timezone.utc) - timedelta(hours=1)
    await database.commit()

    digest = "sha256:" + "a" * 64
    running = await post_training.report_training_job(
        _report(image_digest=digest), database, Mock()
    )
    assert running.heartbeat_at > datetime.now(timezone.utc) - timedelta(minutes=1)
    assert running.executor["image_digest"] == digest
    await post_training.report_training_job(_report(), database, Mock())
    assert (await database.get(PostTrainingJob, 1)).executor["image_digest"] == digest

    failed = await post_training.report_training_job(
        _report(state="failed", error="CUDA out of memory", error_category="oom"),
        database,
        Mock(),
    )
    assert failed.state == "failed" and failed.error_category == "oom"
    with pytest.raises(ConflictException):
        await post_training.report_training_job(_report(), database, Mock())


@pytest.mark.parametrize("fields", [{"error_category": "disk"}, {"image_digest": ""}])
def test_report_rejects_unknown_category_or_blank_digest(fields):
    with pytest.raises(ValidationError):
        _report(**fields)


@pytest.mark.asyncio
async def test_failure_without_category_is_unknown_and_timeout_survives_cancel(
    monkeypatch, database
):
    _admit(monkeypatch, _worker(_gpu(0, 24), _gpu(1, 24)))
    database.add_all([_job(1), _job(2)])
    await database.commit()
    await _claims(database, max_new=2)
    failed = await post_training.report_training_job(
        _report(state="failed", error="exit 1"), database, Mock()
    )
    assert failed.error_category == "unknown"

    job = await database.get(PostTrainingJob, 2)
    job.state, job.error_category = "cancelling", "timeout"
    await database.commit()
    cancelled = await post_training.report_training_job(
        _report(job_id=2, state="cancelled"), database, Mock()
    )
    assert cancelled.state == "cancelled" and cancelled.error_category == "timeout"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("state", "heartbeat_age", "worker_updates", "allowed"),
    [
        ("running", 10, {}, False),
        ("running", 3600, {}, True),
        ("claimed", 10, {"unreachable": True}, True),
        ("cancelling", 10, {"state": WorkerStateEnum.NOT_READY}, True),
        ("cancelling", 10, None, True),
        ("queued", 3600, {}, False),
        ("succeeded", 3600, {}, False),
    ],
)
async def test_force_cancel_requires_a_lost_worker(
    monkeypatch, state, heartbeat_age, worker_updates, allowed
):
    job = _job(
        1,
        state=state,
        worker_id=9,
        attempt=1,
        heartbeat_at=datetime.now(timezone.utc) - timedelta(seconds=heartbeat_age),
    )
    worker = None if worker_updates is None else _worker(**worker_updates)
    monkeypatch.setattr(post_training, "_visible_job", AsyncMock(return_value=job))
    monkeypatch.setattr(
        post_training, "_saved", AsyncMock(side_effect=lambda _, obj: obj)
    )
    session = SimpleNamespace(get=AsyncMock(return_value=worker))
    if not allowed:
        with pytest.raises(ConflictException):
            await post_training.cancel_training_job(1, session, Mock(), force=True)
        assert job.state == state
        return
    cancelled = await post_training.cancel_training_job(1, session, Mock(), force=True)
    assert cancelled.state == "cancelled"
    assert cancelled.error_category == "worker_lost"
    assert "stopped reporting" in cancelled.error


def test_cancel_route_stays_in_the_platform_admin_tier():
    from gpustack.routes import routes

    assert any(
        entry["router"] is post_training.router for entry in routes.admin_routers
    )
    paths = {route.path for route in post_training.router.routes}
    assert "/jobs/{job_id}/cancel" in paths
    worker_paths = {route.path for route in post_training.worker_router.routes}
    assert {"/worker/claim", "/worker/claims"} <= worker_paths
    assert ("POST", post_training.claim_training_jobs) in routes.SYSTEM_ROUTES


@pytest.mark.asyncio
async def test_multi_gpu_jobs_need_a_floor_when_sizing_is_unavailable(monkeypatch):
    monkeypatch.setenv("GPUSTACK_POST_TRAINING_RECIPES", "sft-lora")
    monkeypatch.setenv("GPUSTACK_POST_TRAINING_MODEL_ID", "owner/model")
    dataset = PostTrainingDataset(
        id=3,
        name="SFT",
        rows=[
            {
                "messages": [
                    {"role": "user", "content": "1 + 1?"},
                    {"role": "assistant", "content": "2"},
                ]
            }
        ],
        validation_rows=[],
        owner_principal_id=4,
    )
    monkeypatch.setattr(
        post_training,
        "require_active_training_dataset",
        AsyncMock(return_value=dataset),
    )
    monkeypatch.setattr(
        post_training, "_target_cluster", AsyncMock(return_value=SimpleNamespace(id=2))
    )
    monkeypatch.setattr(
        post_training,
        "_job_resource_estimate",
        AsyncMock(return_value={"method": "unavailable", "assumptions": []}),
    )
    monkeypatch.setattr(
        post_training, "_saved", AsyncMock(side_effect=lambda _, job: job)
    )
    ctx = SimpleNamespace(current_principal_id=4)
    with pytest.raises(InvalidException) as error:
        await post_training.create_training_job(_create(gpu_count=2), Mock(), ctx)
    assert "min_gpu_memory_gib" in error.value.message
    job = await post_training.create_training_job(
        _create(gpu_count=2, min_gpu_memory_gib=40), Mock(), ctx
    )
    assert job.gpu_count == 2 and job.training_options["distributed"] == "ddp"


@pytest.mark.asyncio
@pytest.mark.parametrize("image_has_vllm", [False, True])
async def test_vllm_rollouts_require_an_image_that_ships_vllm(
    monkeypatch, image_has_vllm
):
    monkeypatch.setenv("GPUSTACK_POST_TRAINING_RECIPES", "grpo")
    monkeypatch.setenv("GPUSTACK_POST_TRAINING_MODEL_ID", "owner/model")
    monkeypatch.setattr(
        post_training.envs, "POST_TRAINING_VLLM_ROLLOUT", image_has_vllm
    )
    dataset = PostTrainingDataset(
        id=3,
        name="GSM8K",
        rows=[{"messages": [{"role": "user", "content": "1 + 1?"}], "answer": "2"}],
        validation_rows=[],
        owner_principal_id=4,
    )
    monkeypatch.setattr(
        post_training,
        "require_active_training_dataset",
        AsyncMock(return_value=dataset),
    )
    monkeypatch.setattr(
        post_training, "_target_cluster", AsyncMock(return_value=SimpleNamespace(id=2))
    )
    monkeypatch.setattr(
        post_training,
        "_job_resource_estimate",
        AsyncMock(return_value={"method": "unavailable", "assumptions": []}),
    )
    monkeypatch.setattr(
        post_training, "_saved", AsyncMock(side_effect=lambda _, job: job)
    )
    payload = _create(recipe="grpo", training_options={"use_vllm": True})
    ctx = SimpleNamespace(current_principal_id=4)
    if image_has_vllm:
        job = await post_training.create_training_job(payload, Mock(), ctx)
        assert job.training_options["use_vllm"] is True
        return
    with pytest.raises(InvalidException) as error:
        await post_training.create_training_job(payload, Mock(), ctx)
    assert "use_vllm" in error.value.message


# --- Sizing ------------------------------------------------------------------


@pytest.mark.parametrize(
    ("recipe", "options", "gpus", "assumptions"),
    [
        ("dpo", {"max_length": 2048, "beta": 0.1}, 1, ["per_gpu_floor"]),
        (
            "opd",
            {"max_completion_length": 512, "lmbda": 1.0},
            2,
            ["per_gpu_floor", "ddp_gpu_count_2"],
        ),
        ("sft-lora", {"max_length": 8192}, 1, ["per_gpu_floor"]),
        (
            "dpo",
            {"distributed": "zero3"},
            4,
            ["per_gpu_floor", "zero3_gpu_count_4"],
        ),
        (
            "agentic-grpo",
            {"per_device_train_batch_size": 1, "gradient_accumulation_steps": 8},
            1,
            ["per_gpu_floor"],
        ),
    ],
)
def test_estimator_options_pass_resolved_options_per_gpu(
    monkeypatch, recipe, options, gpus, assumptions
):
    # Without an installed estimator listing its options, all are forwarded.
    monkeypatch.setattr(post_training_sizing, "_estimator_option_names", lambda _: None)
    mapped, notes = post_training_sizing.estimator_options(recipe, options, gpus)
    assert mapped == options
    assert notes == assumptions


def test_estimator_options_reject_vllm_rollout():
    mapped, notes = post_training_sizing.estimator_options(
        "grpo", {"use_vllm": True}, 1
    )
    assert mapped is None and notes == ["unsupported_use_vllm"]


@pytest.mark.asyncio
async def test_missing_estimator_degrades_to_unavailable(monkeypatch):
    def missing():
        raise post_training_sizing.EstimatorUnavailable("estimator_not_installed")

    monkeypatch.setattr(post_training_sizing, "estimator_api", missing)
    loader = AsyncMock()
    monkeypatch.setattr(post_training_sizing, "_model_inputs", loader)
    estimate = await post_training_sizing.compute_job_estimate(
        None,
        payload=_create(),
        model="owner/model",
        teacher=None,
        options={},
        workers=[],
        rows=[],
        validation_rows=[],
        owner_id=1,
        cluster_id=2,
    )
    assert estimate == {
        "method": "unavailable",
        "assumptions": ["estimator_not_installed"],
    }
    loader.assert_not_awaited()
