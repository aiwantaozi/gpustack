from datetime import datetime, timezone
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock
from zipfile import ZipFile

import pytest
from pydantic import ValidationError
from sqlalchemy.ext.asyncio import create_async_engine
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.api.exceptions import (
    ConflictException,
    ForbiddenException,
    InvalidException,
)
from gpustack.routes import post_training
from gpustack.server import post_training_sizing
from gpustack.schemas.post_training import (
    PostTrainingClaim,
    PostTrainingDataset,
    PostTrainingDatasetCreate,
    PostTrainingJob,
    PostTrainingJobClaimRequest,
    PostTrainingJobCreate,
    PostTrainingJobPublic,
    PostTrainingWorkerReport,
    OpdTrainingOptions,
)
from gpustack.schemas.principals import PrincipalType
from gpustack.schemas.workers import GPUDeviceStatus, MemoryInfo, WorkerStateEnum
from gpustack.utils.post_training import GIB

_ROWS = [{"messages": [{"role": "user", "content": "1 + 1?"}]}]
_OPD_DEFAULTS = {
    "learning_rate": 0.0002,
    "per_device_train_batch_size": 1,
    "gradient_accumulation_steps": 1,
    "lora_rank": 8,
    "lora_alpha": 16,
    "max_completion_length": 96,
    "temperature": 1,
    "top_p": 1,
    "beta": 0.5,
}


def _job(**updates):
    fields = dict(
        id=8,
        cluster_id=2,
        dataset_id=3,
        name="Smoke",
        recipe="sft-lora",
        model_id="owner/model",
        max_steps=2,
        state="claimed",
        attempt=1,
        worker_id=9,
    )
    return PostTrainingJob(**(fields | updates))


def _report(**updates):
    fields = dict(worker_id=9, job_id=8, attempt=1, state="running")
    return PostTrainingWorkerReport.model_validate(fields | updates)


def _training_worker(*devices, supports_pinning=False, **updates):
    fields = {
        "id": 9,
        "name": "trainer",
        "state": WorkerStateEnum.READY,
        "unreachable": False,
        "labels": {"post-training": "enabled"},
        "cluster_id": 2,
        "status": SimpleNamespace(
            gpu_devices=list(devices), supports_training_gpu_pinning=supports_pinning
        ),
    }
    return SimpleNamespace(**(fields | updates))


def _cuda_gpu(index, gib):
    return GPUDeviceStatus(
        type="cuda",
        index=index,
        uuid=f"GPU-00000000-0000-0000-0000-{index:012}",
        name=f"GPU {index}",
        memory=MemoryInfo(total=gib * GIB),
    )


def test_schema_validates_prompt_and_artifact_path():
    with pytest.raises(ValidationError, match="must include a user message"):
        PostTrainingDatasetCreate(
            name="Example",
            rows=[{"messages": [{"role": "assistant", "content": "Result"}]}],
        )
    with pytest.raises(ValidationError, match="relative to the job directory"):
        _report(checkpoint="../previous/adapter")


def test_recipe_specific_validation():
    post_training._validate_job_dataset("opd", _ROWS, [])
    with pytest.raises(InvalidException) as error:
        post_training._validate_job_dataset("sft-lora", _ROWS, [])
    assert 'end with an assistant' in error.value.message
    with pytest.raises(InvalidException) as error:
        post_training._validate_job_dataset("grpo", _ROWS, [])
    assert 'reference answer' in error.value.message
    post_training._validate_job_dataset("grpo", [_ROWS[0] | {"answer": "2"}], [])


@pytest.mark.asyncio
async def test_agentic_recipe_can_use_its_own_tool_calling_model(monkeypatch):
    monkeypatch.setenv("GPUSTACK_POST_TRAINING_RECIPES", "sft-lora,agentic-grpo")
    monkeypatch.setenv("GPUSTACK_POST_TRAINING_MODEL_ID", "owner/small")
    monkeypatch.setenv("GPUSTACK_POST_TRAINING_AGENTIC_MODEL_ID", "owner/tool-calling")
    recipes = await post_training.list_training_recipes()
    assert {row["id"]: row["model_id"] for row in recipes} == {
        "sft-lora": "owner/small",
        "agentic-grpo": "owner/tool-calling",
    }


@pytest.mark.asyncio
async def test_opd_recipe_advertises_configured_teacher_and_students(monkeypatch):
    monkeypatch.setenv("GPUSTACK_POST_TRAINING_RECIPES", "sft-lora,opd")
    monkeypatch.setenv("GPUSTACK_POST_TRAINING_MODEL_ID", "owner/global")
    monkeypatch.setenv("GPUSTACK_POST_TRAINING_OPD_MODEL_ID", "owner/student")
    monkeypatch.setenv("GPUSTACK_POST_TRAINING_OPD_MODEL_IDS", "owner/other-student")
    monkeypatch.setenv("GPUSTACK_POST_TRAINING_TEACHER_MODEL_ID", " ")
    recipes = {row["id"]: row for row in await post_training.list_training_recipes()}
    assert recipes["opd"]["model_id"] == "owner/student"
    assert "teacher_model_id" not in recipes["opd"]

    monkeypatch.setenv("GPUSTACK_POST_TRAINING_TEACHER_MODEL_ID", "owner/teacher")
    recipes = {row["id"]: row for row in await post_training.list_training_recipes()}
    assert recipes["opd"]["model_id"] == "owner/student"
    assert recipes["opd"]["model_ids"] == ["owner/student", "owner/other-student"]
    assert recipes["opd"]["teacher_model_id"] == "owner/teacher"
    assert recipes["opd"]["opd_options"] == _OPD_DEFAULTS
    assert "teacher_model_id" not in recipes["sft-lora"]
    assert "opd_options" not in recipes["sft-lora"]
    assert recipes["sft-lora"]["model_id"] == "owner/global"


@pytest.mark.asyncio
@pytest.mark.parametrize("options", [None, {"lora_rank": 24, "learning_rate": 0.0005}])
@pytest.mark.parametrize(
    ("default_teacher", "selection", "expected_teacher"),
    [
        ("owner/teacher", {}, "owner/teacher"),
        (
            "",
            {"teacher_model_id": "owner/distill", "teacher_model_source": "modelscope"},
            "owner/distill",
        ),
        (
            "owner/teacher",
            {
                "teacher_model_id": "/models/teacher",
                "teacher_model_source": "local_path",
            },
            "/models/teacher",
        ),
    ],
)
async def test_create_opd_job_persists_resolved_options_and_teacher(
    monkeypatch, options, default_teacher, selection, expected_teacher
):
    monkeypatch.setenv("GPUSTACK_POST_TRAINING_RECIPES", "opd")
    monkeypatch.setenv("GPUSTACK_POST_TRAINING_OPD_MODEL_ID", "owner/student")
    monkeypatch.setenv("GPUSTACK_POST_TRAINING_TEACHER_MODEL_ID", default_teacher)
    dataset = PostTrainingDataset(
        name="Distillation prompts",
        rows=_ROWS,
        validation_rows=[],
        owner_principal_id=4,
    )
    session = SimpleNamespace(get=AsyncMock(return_value=dataset))
    ctx = SimpleNamespace(current_principal_id=4)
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
        AsyncMock(return_value={"method": "unavailable"}),
    )
    monkeypatch.setattr(
        post_training, "_saved", AsyncMock(side_effect=lambda _, job: job)
    )
    job = await post_training.create_training_job(
        PostTrainingJobCreate(
            name="OPD smoke",
            dataset_id=3,
            recipe="opd",
            opd_options=options,
            **selection,
        ),
        session,
        ctx,
    )
    assert job.model_id == "owner/student"
    assert job.teacher_model_id == expected_teacher
    assert job.teacher_model_source == selection.get("teacher_model_source")
    expected = OpdTrainingOptions(**(options or {})).model_dump(mode="json")
    assert job.opd_options is None
    assert job.training_options == expected

    job.id = 8
    job.created_at = job.updated_at = datetime.now(timezone.utc)
    dataset.id = 3
    claim = PostTrainingClaim.model_validate(
        await post_training._claim_payload(session, job)
    )
    assert claim.training_options == expected
    assert claim.gpu_count == 1
    assert claim.teacher_model_id == expected_teacher
    assert claim.teacher_model_source == selection.get("teacher_model_source")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("enabled_recipes", "selection", "message"),
    [
        ("opd", {}, "teacher model"),
        (
            "sft-lora",
            {
                "teacher_model_id": "owner/teacher",
                "teacher_model_source": "huggingface",
            },
            "recipe is not enabled",
        ),
    ],
)
async def test_opd_requires_an_enabled_recipe_and_teacher(
    monkeypatch, enabled_recipes, selection, message
):
    monkeypatch.setenv("GPUSTACK_POST_TRAINING_RECIPES", enabled_recipes)
    monkeypatch.delenv("GPUSTACK_POST_TRAINING_TEACHER_MODEL_ID", raising=False)
    payload = PostTrainingJobCreate(name="OPD", dataset_id=3, recipe="opd", **selection)
    session = SimpleNamespace(get=AsyncMock())
    with pytest.raises(InvalidException) as exc:
        await post_training.create_training_job(payload, session, Mock())
    assert message in exc.value.message
    session.get.assert_not_awaited()


@pytest.mark.parametrize(
    ("recipe", "options", "match"),
    [
        ("opd", {"learning_rate": float("nan")}, "finite number"),
        ("opd", {"lora_rank": 65}, "less than or equal to 64"),
        ("opd", {"extra": 1}, "Extra inputs are not permitted"),
        ("sft-lora", {"beta": 0.3}, "OPD options require the OPD recipe"),
    ],
)
def test_reject_invalid_opd_options(recipe, options, match):
    with pytest.raises(ValidationError, match=match):
        PostTrainingJobCreate(
            name="Smoke", dataset_id=3, recipe=recipe, opd_options=options
        )


@pytest.mark.asyncio
async def test_dpo_recipe_publishes_defaults_and_freezes_job_parameters(monkeypatch):
    monkeypatch.setenv("GPUSTACK_POST_TRAINING_RECIPES", "dpo,sft-lora")
    monkeypatch.setenv("GPUSTACK_POST_TRAINING_DPO_MODEL_ID", "owner/student")
    recipes = {row["id"]: row for row in await post_training.list_training_recipes()}
    defaults = recipes["dpo"]["dpo_options"]
    assert defaults["max_length"] == 1024
    assert defaults["beta"] == 0.1
    assert recipes["dpo"]["model_id"] == "owner/student"
    assert "dpo_options" not in recipes["sft-lora"]
    dataset = PostTrainingDataset(
        id=3,
        name="Preferences",
        rows=[{**_ROWS[0], "chosen": "4", "rejected": "6"}],
        validation_rows=[],
        owner_principal_id=4,
    )
    session = SimpleNamespace(get=AsyncMock(return_value=dataset))
    ctx = SimpleNamespace(current_principal_id=4)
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
        AsyncMock(return_value={"method": "unavailable"}),
    )
    monkeypatch.setattr(
        post_training, "_saved", AsyncMock(side_effect=lambda _, job: job)
    )
    overrides = {"max_length": 768, "beta": 0.25}
    job = await post_training.create_training_job(
        PostTrainingJobCreate(
            name="DPO", dataset_id=3, recipe="dpo", dpo_options=overrides
        ),
        session,
        ctx,
    )
    job.id = 8
    assert job.model_id == "owner/student"
    job.created_at = job.updated_at = datetime.now(timezone.utc)
    claim = PostTrainingClaim.model_validate(
        await post_training._claim_payload(session, job)
    )
    resolved = recipes["dpo"]["training_options"] | overrides
    assert claim.training_options == job.training_options == resolved
    assert resolved["loss_type"] == "sigmoid" and resolved["max_length"] == 768


@pytest.mark.parametrize(
    ("recipe", "options"),
    [
        ("sft-lora", {"beta": 0.25}),
        ("dpo", {"beta": 0}),
        ("dpo", {"max_length": 4097}),
        ("dpo", {"lora_rank": 1.5}),
    ],
)
def test_dpo_rejects_mismatched_or_out_of_range_options(recipe, options):
    with pytest.raises(ValidationError):
        PostTrainingJobCreate(
            name="DPO", dataset_id=3, recipe=recipe, dpo_options=options
        )


@pytest.mark.asyncio
async def test_recipe_models_keep_default_and_expose_only_configured_alternatives(
    monkeypatch,
):
    monkeypatch.setenv("GPUSTACK_POST_TRAINING_RECIPES", "sft-lora,agentic-grpo")
    monkeypatch.setenv("GPUSTACK_POST_TRAINING_MODEL_ID", "owner/default")
    monkeypatch.setenv("GPUSTACK_POST_TRAINING_AGENTIC_MODEL_ID", "owner/tool-calling")
    monkeypatch.setenv(
        "GPUSTACK_POST_TRAINING_SFT_LORA_MODEL_IDS",
        "owner/alternative, owner/default, , owner/alternative",
    )
    recipes = {row["id"]: row for row in await post_training.list_training_recipes()}
    assert recipes["sft-lora"]["model_id"] == "owner/default"
    assert recipes["sft-lora"]["model_ids"] == ["owner/default", "owner/alternative"]
    assert recipes["agentic-grpo"]["model_ids"] == ["owner/tool-calling"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("requested_model", "source", "saved_model"),
    [
        (None, None, "owner/default"),
        ("owner/alternative", None, "owner/alternative"),
        ("/models/configured", None, "/models/configured"),
        ("New-Org/Model_v1.2", "huggingface", "New-Org/Model_v1.2"),
        ("owner/modelscope", "modelscope", "owner/modelscope"),
        ("/models/My Model", "local_path", "/models/My Model"),
    ],
)
async def test_create_job_persists_configured_or_explicit_model(
    monkeypatch, requested_model, source, saved_model
):
    monkeypatch.setenv("GPUSTACK_POST_TRAINING_RECIPES", "sft-lora")
    monkeypatch.setenv("GPUSTACK_POST_TRAINING_MODEL_ID", "owner/default")
    monkeypatch.setenv(
        "GPUSTACK_POST_TRAINING_SFT_LORA_MODEL_IDS",
        "owner/alternative,/models/configured",
    )
    dataset = PostTrainingDataset(
        id=3,
        name="Training examples",
        rows=[
            {"messages": _ROWS[0]["messages"] + [{"role": "assistant", "content": "2"}]}
        ],
        validation_rows=[],
        owner_principal_id=4,
    )
    session = SimpleNamespace(get=AsyncMock(return_value=dataset))
    ctx = SimpleNamespace(current_principal_id=4)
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
        AsyncMock(return_value={"method": "unavailable"}),
    )
    monkeypatch.setattr(
        post_training, "_saved", AsyncMock(side_effect=lambda _, job: job)
    )
    payload = PostTrainingJobCreate(
        name="Smoke",
        dataset_id=3,
        recipe="sft-lora",
        model_id=requested_model,
        model_source=source,
    )
    job = await post_training.create_training_job(payload, session, ctx)
    assert job.model_id == saved_model
    assert job.model_source == source
    job.id = 8
    job.created_at = job.updated_at = datetime.now(timezone.utc)
    public = PostTrainingJobPublic.model_validate(job, from_attributes=True)
    claim = PostTrainingClaim.model_validate(
        await post_training._claim_payload(session, job)
    )
    assert public.model_id == claim.model_id == saved_model
    assert public.model_source == claim.model_source == source


@pytest.mark.parametrize("field", ["model", "teacher_model"])
@pytest.mark.parametrize(
    ("source", "reference"),
    [
        ("custom", "owner/model"),
        ("huggingface", None),
        ("huggingface", "https://huggingface.co/owner/model"),
        ("huggingface", "/models/base"),
        ("huggingface", "owner/.."),
        ("modelscope", "../model"),
        ("modelscope", "owner/model/extra"),
        ("local_path", "models/base"),
        ("local_path", "file:///models/base"),
        ("local_path", "//host/share"),
        ("local_path", "/models/../secret"),
        ("local_path", "/models/./base"),
        ("local_path", "/models/%2e%2e/secret"),
        ("local_path", "/models/\\..\\secret"),
        ("local_path", "/models/base\0"),
    ],
)
def test_reject_invalid_explicit_model_references(field, source, reference):
    with pytest.raises(ValidationError):
        PostTrainingJobCreate.model_validate(
            {
                "name": "OPD",
                "dataset_id": 3,
                "recipe": "opd",
                f"{field}_id": reference,
                f"{field}_source": source,
            }
        )


@pytest.mark.parametrize(
    ("recipe", "selection", "message"),
    [
        ("opd", {"teacher_model_id": "owner/teacher"}, "teacher_model_source"),
        (
            "dpo",
            {
                "teacher_model_id": "owner/teacher",
                "teacher_model_source": "huggingface",
            },
            "require the OPD recipe",
        ),
    ],
)
def test_reject_invalid_teacher_selection(recipe, selection, message):
    with pytest.raises(ValidationError, match=message):
        PostTrainingJobCreate(name="Smoke", dataset_id=3, recipe=recipe, **selection)


@pytest.mark.asyncio
async def test_create_job_rejects_a_model_from_another_recipe(monkeypatch):
    monkeypatch.setenv("GPUSTACK_POST_TRAINING_RECIPES", "sft-lora,dpo")
    monkeypatch.setenv("GPUSTACK_POST_TRAINING_MODEL_ID", "owner/default")
    monkeypatch.setenv("GPUSTACK_POST_TRAINING_SFT_LORA_MODEL_IDS", "owner/alternative")
    payload = PostTrainingJobCreate(
        name="Wrong recipe", dataset_id=3, recipe="dpo", model_id="owner/alternative"
    )
    session = SimpleNamespace(get=AsyncMock())
    with pytest.raises(InvalidException) as exc:
        await post_training.create_training_job(payload, session, Mock())
    assert "configured for this training recipe" in exc.value.message
    session.get.assert_not_awaited()


def test_agentic_training_requires_grounded_reference():
    row = _ROWS[0] | {"answer": "2"}
    with pytest.raises(InvalidException) as error:
        post_training._validate_job_dataset("agentic-grpo", [row], [])
    assert "needs tool facts" in error.value.message
    with pytest.raises(InvalidException) as error:
        post_training._validate_job_dataset(
            "agentic-grpo", [row | {"facts": {"wrong": "3"}}], []
        )
    assert "reference in a fact" in error.value.message
    post_training._validate_job_dataset(
        "agentic-grpo", [row | {"facts": {"correct": "2", "wrong": "3"}}], []
    )
    with pytest.raises(ValidationError, match="must not be blank"):
        PostTrainingDatasetCreate(name="Invalid", rows=[row | {"facts": {" ": "2"}}])


def test_trajectories_are_append_only_and_kept_across_attempts(tmp_path, monkeypatch):
    monkeypatch.setattr(
        post_training, "get_global_config", lambda: SimpleNamespace(data_dir=tmp_path)
    )
    job = _job(recipe="agentic-grpo")
    start = dict(attempt=1, sequence=1, rollout_id="1-1", event="rollout_started")
    finish = start | {
        "sequence": 2,
        "event": "rollout_finished",
        "detail": {"reward": 1},
    }
    post_training._save_trajectories(job, _report(trajectories=[start]))
    post_training._save_trajectories(job, _report(trajectories=[start, finish]))
    post_training._save_trajectories(job, _report(trajectories=[start]))
    with pytest.raises(InvalidException):
        post_training._save_trajectories(
            job, _report(trajectories=[start | {"event": "rewritten"}])
        )
    stale = _report(trajectories=[start])
    job.attempt = 2
    with pytest.raises(InvalidException):
        post_training._save_trajectories(job, stale)
    post_training._save_trajectories(
        job, _report(attempt=2, trajectories=[start | {"attempt": 2}])
    )
    assert [
        (event.attempt, event.sequence)
        for event in post_training._read_job_trajectories(job.id, 2)
    ] == [(1, 1), (1, 2), (2, 1)]


@pytest.mark.asyncio
async def test_a_worker_cannot_claim_for_another_worker():
    session = SimpleNamespace(
        exec=AsyncMock(
            return_value=SimpleNamespace(
                first=lambda: SimpleNamespace(id=9, system_principal_id=77)
            )
        )
    )
    caller = SimpleNamespace(id=99, kind=PrincipalType.SYSTEM)
    with pytest.raises(ForbiddenException) as error:
        await post_training._worker(session, caller, 9)

    assert 'Worker identity' in error.value.message


@pytest.mark.asyncio
async def test_claim_freezes_assignment_and_returns_dataset(monkeypatch):
    worker = _training_worker(_cuda_gpu(0, 24))
    job = _job(state="queued", worker_id=None, attempt=0)
    dataset = PostTrainingDataset(
        id=3,
        name="Fixture",
        rows=_ROWS,
        validation_rows=[],
        evaluation_rows=[_ROWS[0] | {"answer": "holdout"}],
        row_count=1,
        validation_row_count=0,
        evaluation_row_count=1,
    )
    monkeypatch.setattr(post_training, "_worker", AsyncMock(return_value=worker))
    monkeypatch.setattr(
        post_training, "_busy_with_inference", AsyncMock(return_value=False)
    )
    monkeypatch.setattr(post_training, "_saved", AsyncMock())
    session = SimpleNamespace(
        exec=AsyncMock(
            side_effect=[
                SimpleNamespace(first=lambda: None),
                SimpleNamespace(all=lambda: [job]),
                SimpleNamespace(first=lambda: job),
            ]
        ),
        get=AsyncMock(return_value=dataset),
    )
    payload = await post_training.claim_training_job(
        PostTrainingJobClaimRequest(worker_id=9), session, Mock()
    )
    assert payload["state"] == "claimed" and payload["attempt"] == 1
    assert payload["worker_id"] == 9
    assert payload["dataset"].rows[0].messages[0].content == "1 + 1?"
    assert "evaluation_rows" not in payload["dataset"].model_dump()


@pytest.mark.asyncio
async def test_inference_ownership_blocks_training_admission(monkeypatch):
    worker = _training_worker(_cuda_gpu(0, 24))
    monkeypatch.setattr(post_training, "_worker", AsyncMock(return_value=worker))
    monkeypatch.setattr(
        post_training, "_busy_with_inference", AsyncMock(return_value=True)
    )
    session = SimpleNamespace(
        exec=AsyncMock(return_value=SimpleNamespace(first=lambda: None))
    )
    result = await post_training.claim_training_job(
        PostTrainingJobClaimRequest(worker_id=9), session, Mock()
    )
    assert result is None
    post_training._busy_with_inference.assert_awaited_once_with(session, worker)


@pytest.mark.asyncio
async def test_a_training_worker_without_cuda_leaves_jobs_queued(monkeypatch):
    worker = _training_worker(GPUDeviceStatus(type="rocm", index=0))
    monkeypatch.setattr(post_training, "_worker", AsyncMock(return_value=worker))
    session = SimpleNamespace(exec=AsyncMock(return_value=Mock(first=lambda: None)))

    assert (
        await post_training.claim_training_job(
            PostTrainingJobClaimRequest(worker_id=9), session, Mock()
        )
        is None
    )
    session.exec.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("supports_pinning", [True, False])
async def test_training_claim_skips_incompatible_jobs_and_keeps_assignment(
    monkeypatch, supports_pinning
):
    worker = _training_worker(
        _cuda_gpu(0, 80), _cuda_gpu(1, 24), _cuda_gpu(2, 8), supports_pinning=True
    )
    monkeypatch.setattr(post_training, "_worker", AsyncMock(return_value=worker))
    monkeypatch.setattr(
        post_training, "_busy_with_inference", AsyncMock(return_value=False)
    )
    claim_payload = AsyncMock(side_effect=lambda _, job: job)
    monkeypatch.setattr(post_training, "_claim_payload", claim_payload)
    engine = create_async_engine("sqlite+aiosqlite://")
    try:
        async with engine.begin() as connection:
            await connection.run_sync(PostTrainingJob.__table__.create)
        async with AsyncSession(engine) as session:
            session.add_all(
                [
                    _job(
                        id=job_id,
                        state="queued",
                        attempt=0,
                        worker_id=None,
                        min_gpu_memory_gib=minimum,
                    )
                    for job_id, minimum in [(1, 96), (2, 16), (3, None)]
                ]
            )
            await session.commit()
            request = PostTrainingJobClaimRequest(
                worker_id=9, supports_gpu_pinning=supports_pinning
            )
            claim = await post_training.claim_training_job(request, session, Mock())
            assert claim.id == (2 if supports_pinning else 3)
            assert claim.attempt == 1
            if supports_pinning:
                assert claim.assigned_gpu == {
                    "index": 1,
                    "uuid": _cuda_gpu(1, 24).uuid,
                    "name": "GPU 1",
                    "memory_bytes": 24 * GIB,
                }
                assert (
                    await post_training.claim_training_job(
                        PostTrainingJobClaimRequest(worker_id=9), session, Mock()
                    )
                    is None
                )
            else:
                assert claim.assigned_gpu is None
            repeated = await post_training.claim_training_job(request, session, Mock())
            assert repeated.id == claim.id and repeated.attempt == 1
            assert repeated.assigned_gpu == claim.assigned_gpu
            blocked = await session.get(PostTrainingJob, 1)
            assert blocked.state == "queued" and blocked.attempt == 0
    finally:
        await engine.dispose()


@pytest.mark.parametrize("minimum", [0, -1, 1025, "24", 24.5, True])
def test_job_minimum_gpu_memory_is_a_bounded_integer(minimum):
    with pytest.raises(ValidationError, match="min_gpu_memory_gib"):
        PostTrainingJobCreate(
            name="SFT", recipe="sft-lora", dataset_id=3, min_gpu_memory_gib=minimum
        )


@pytest.mark.asyncio
async def test_estimate_selects_precision_specific_capacity_before_claim(monkeypatch):
    small = _cuda_gpu(0, 16).model_copy(update={"compute_capability": "7.5"})
    recent = _cuda_gpu(1, 16).model_copy(update={"compute_capability": "8.0"})
    worker = _training_worker(small, recent, supports_pinning=True)
    monkeypatch.setattr(post_training, "_worker", AsyncMock(return_value=worker))
    monkeypatch.setattr(
        post_training, "_busy_with_inference", AsyncMock(return_value=False)
    )
    engine = create_async_engine("sqlite+aiosqlite://")
    try:
        async with engine.begin() as conn:
            await conn.run_sync(PostTrainingDataset.__table__.create)
            await conn.run_sync(PostTrainingJob.__table__.create)
        async with AsyncSession(engine) as session:
            dataset = PostTrainingDataset(
                id=3,
                name="test",
                rows=_ROWS,
                validation_rows=[],
                evaluation_rows=[],
                row_count=1,
                validation_row_count=0,
                evaluation_row_count=0,
            )
            session.add(dataset)
            for job_id, bf16 in [(1, 20), (2, 10)]:
                estimate = {"method": "static_v1", "bf16_gib": bf16, "fp32_gib": 30}
                session.add(
                    _job(
                        id=job_id,
                        worker_id=None,
                        state="queued",
                        attempt=0,
                        resource_estimate=estimate,
                    )
                )
            await session.commit()
            old_worker = PostTrainingJobClaimRequest(worker_id=9)
            assert (
                await post_training.claim_training_job(old_worker, session, Mock())
                is None
            )
            claim = await post_training.claim_training_job(
                PostTrainingJobClaimRequest(worker_id=9, supports_gpu_pinning=True),
                session,
                Mock(),
            )
            assert claim["id"] == 2
            assert claim["min_gpu_memory_gib"] == 10
            assert claim["assigned_gpu"]["index"] == 1
            public = PostTrainingJobPublic.model_validate(
                await session.get(PostTrainingJob, 2), from_attributes=True
            )
            assert public.min_gpu_memory_gib is None
            assert public.resource_estimate.fp32_gib == 30
            assert public.assigned_gpu.required_memory_gib == 10
            assert (await session.get(PostTrainingJob, 1)).state == "queued"
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_automatic_distillation_reads_both_configs(monkeypatch):
    config = dict(
        model_type="qwen2",
        hidden_size=896,
        intermediate_size=4864,
        num_hidden_layers=24,
        num_attention_heads=14,
        num_key_value_heads=2,
        vocab_size=151936,
        tie_word_embeddings=True,
        max_position_embeddings=32768,
    )
    loader = AsyncMock(return_value=(config, None, None))
    monkeypatch.setattr(post_training_sizing, "_model_inputs", loader)
    calculate = Mock(
        return_value={
            "method": "static_v1",
            "bf16_gib": 8,
            "fp32_gib": 13,
            "estimator_version": "0.1.0",
            "schema_version": 2,
        }
    )
    monkeypatch.setattr(post_training_sizing, "estimator_api", lambda: calculate)
    payload = PostTrainingJobCreate(
        name="OPD",
        recipe="opd",
        dataset_id=3,
        model_source="huggingface",
        model_id="org/student",
        teacher_model_source="modelscope",
        teacher_model_id="org/teacher",
    )
    monkeypatch.setenv("GPUSTACK_POST_TRAINING_RECIPES", "opd")
    monkeypatch.setattr(
        post_training, "_target_cluster", AsyncMock(return_value=SimpleNamespace(id=2))
    )
    ctx = SimpleNamespace(user=None, is_platform_admin=False, current_principal_id=1)
    engine = create_async_engine("sqlite+aiosqlite://")
    try:
        async with engine.begin() as conn:
            await conn.run_sync(PostTrainingDataset.__table__.create)
            await conn.run_sync(PostTrainingJob.__table__.create)
            await conn.run_sync(post_training.Worker.__table__.create)
        async with AsyncSession(engine) as session:
            session.add(
                PostTrainingDataset(
                    id=3,
                    name="prompts",
                    owner_principal_id=1,
                    rows=_ROWS,
                    row_count=1,
                    validation_rows=[],
                    validation_row_count=0,
                    evaluation_rows=[],
                    evaluation_row_count=0,
                )
            )
            await session.commit()
            created = await post_training.create_training_job(payload, session, ctx)
            assert created.min_gpu_memory_gib is None
            estimate = created.resource_estimate
    finally:
        await engine.dispose()
    assert [call.args for call in loader.await_args_list] == [
        ("org/student", "huggingface", []),
        ("org/teacher", "modelscope", []),
    ]
    sent = calculate.call_args.args[0]
    # The request speaks the estimator protocol this server is built against.
    assert post_training_sizing.ESTIMATOR_PROTOCOL == 2
    assert sent["recipe"] == "opd" and sent["schema_version"] == 2
    assert sent["model_config"] == sent["teacher_config"] == config
    assert sent["observations"] == [] and sent["prompt_measurement"] is None
    assert estimate["method"] == "static_v1"
    assert 0 < estimate["bf16_gib"] <= estimate["fp32_gib"]


@pytest.mark.asyncio
async def test_cancel_resumes_on_worker_with_committed_checkpoint(monkeypatch):
    job = _job(
        state="running",
        min_gpu_memory_gib=16,
        assigned_gpu={"index": 0, "uuid": _cuda_gpu(0, 24).uuid},
    )
    monkeypatch.setattr(post_training, "_visible_job", AsyncMock(return_value=job))
    monkeypatch.setattr(post_training, "_job", AsyncMock(return_value=job))
    monkeypatch.setattr(
        post_training,
        "_worker",
        AsyncMock(return_value=SimpleNamespace(id=9, cluster_id=2)),
    )
    monkeypatch.setattr(
        post_training, "_saved", AsyncMock(side_effect=lambda session, obj: obj)
    )
    session, actor = Mock(), Mock()
    pending = await post_training.cancel_training_job(8, session, actor)
    assert pending.state == "cancelling" and pending.worker_id == 9
    with pytest.raises(ConflictException) as error:
        await post_training.resume_training_job(8, session, actor)
    assert 'committed checkpoint' in error.value.message
    finished = await post_training.report_training_job(
        _report(state="cancelled", checkpoint="checkpoint-1"), session, actor
    )
    assert finished.state == "cancelled"
    assert finished.assigned_gpu is not None
    resumed = await post_training.resume_training_job(8, session, actor)
    assert resumed.state == "queued" and resumed.worker_id == 9
    assert resumed.checkpoint == "checkpoint-1"
    assert resumed.min_gpu_memory_gib == 16 and resumed.assigned_gpu is None
    with pytest.raises(ConflictException) as error:
        await post_training.report_training_job(_report(), session, actor)

    assert 'no longer active' in error.value.message


@pytest.mark.asyncio
async def test_repeated_metrics_are_idempotent_and_distinct_events_survive():
    already_written = SimpleNamespace(seq=1, step=2, name="eval/loss", value=0.27)
    session = SimpleNamespace(
        exec=AsyncMock(return_value=SimpleNamespace(all=lambda: [already_written])),
        add=Mock(),
    )
    report = _report(
        metrics=[
            {"seq": 1, "step": 2, "name": "eval/loss", "value": 0.27},
            {"seq": 2, "step": 2, "name": "eval/loss", "value": 0.22},
        ]
    )
    await post_training._append_metrics(session, _job(), report)
    stored = [call.args[0] for call in session.add.call_args_list]
    assert [(row.seq, row.step, row.value) for row in stored] == [(2, 2, 0.22)]
    report.metrics[0].value = 0.11
    # 409 tells the Worker its attempt is gone, so a payload error must not use it.
    with pytest.raises(InvalidException) as error:
        await post_training._append_metrics(session, _job(), report)

    assert 'cannot be overwritten' in error.value.message


@pytest.mark.asyncio
async def test_artifact_upload_limits_and_verified_retry(monkeypatch, tmp_path):
    content = BytesIO()
    with ZipFile(content, "w") as archive:
        archive.writestr("adapter_config.json", "{}")
    data = content.getvalue()

    async def stream():
        yield data

    request = SimpleNamespace(stream=stream)
    temporary = tmp_path / "incoming"
    final = tmp_path / "result.zip"
    monkeypatch.setattr(post_training, "_ARTIFACT_BYTES", len(data) - 1)
    with pytest.raises(InvalidException) as error:
        await post_training._write_upload(request, temporary)
    assert 'exceeds' in error.value.message
    monkeypatch.setattr(post_training, "_ARTIFACT_BYTES", len(data))
    await post_training._write_upload(request, temporary)
    assert post_training._promote_archive(temporary, final) == len(data)
    await post_training._write_upload(request, temporary)
    assert post_training._promote_archive(temporary, final) == len(data)
    temporary.write_bytes(b"different")
    with pytest.raises(ConflictException) as error:
        post_training._promote_archive(temporary, final)
    assert 'immutable' in error.value.message


def test_dpo_is_opt_in(monkeypatch):
    monkeypatch.delenv("GPUSTACK_POST_TRAINING_RECIPES", raising=False)
    assert "dpo" not in post_training._enabled_recipes()
    monkeypatch.setenv("GPUSTACK_POST_TRAINING_RECIPES", "sft-lora,dpo")
    assert post_training._enabled_recipes()["dpo"] == "DPO"


@pytest.mark.parametrize(
    "chosen,rejected",
    [(None, "Wrong"), ("Right", None), (" ", "Wrong"), ("Same", " Same ")],
)
def test_dpo_rejects_missing_or_identical_responses(chosen, rejected):
    row = _ROWS[0] | {"chosen": chosen, "rejected": rejected}
    with pytest.raises(InvalidException) as error:
        post_training._validate_job_dataset("dpo", [row], [])
    assert "distinct chosen and rejected" in error.value.message


def test_dpo_accepts_preference_pair_with_user_prompt():
    payload = PostTrainingDatasetCreate(
        name="Preferences",
        rows=[_ROWS[0] | {"chosen": "2", "rejected": "3"}],
    )
    rows = payload.model_dump()["rows"]
    post_training._validate_job_dataset("dpo", rows, [])
    bad_prompt = rows[0] | {
        "messages": [*rows[0]["messages"], {"role": "assistant", "content": "2"}]
    }
    with pytest.raises(InvalidException) as error:
        post_training._validate_job_dataset("dpo", rows, [bad_prompt])
    assert "DPO validation record 1 must end with a user" in error.value.message


@pytest.mark.asyncio
async def test_job_search_matches_before_pagination_and_stays_tenant_scoped():
    engine = create_async_engine("sqlite+aiosqlite://")
    try:
        async with engine.begin() as connection:
            await connection.run_sync(PostTrainingJob.__table__.create)
        async with AsyncSession(engine) as session:
            session.add_all(
                [
                    _job(id=index, name=f"Job {index}", owner_principal_id=1)
                    for index in range(2, 24)
                ]
                + [
                    _job(id=1, name="Older % draft", owner_principal_id=1),
                    _job(id=24, name="Older % draft", owner_principal_id=2),
                ]
            )
            await session.commit()
            ctx = SimpleNamespace(
                user=None, is_platform_admin=False, current_principal_id=1
            )
            first_page = await post_training.list_training_jobs(session, ctx, limit=20)
            assert 1 not in {job.id for job in first_page}
            for query in ("older", "%", "#1"):
                jobs = await post_training.list_training_jobs(
                    session, ctx, limit=20, search=query
                )
                assert [job.id for job in jobs] == [1]
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_dataset_size_limit_counts_only_submitted_fields(monkeypatch):
    payload = PostTrainingDatasetCreate(name="Example", rows=_ROWS)
    submitted_bytes = len(payload.model_dump_json(exclude_unset=True).encode("utf-8"))
    monkeypatch.setattr(post_training, "_DATASET_BYTES", submitted_bytes)
    saved = AsyncMock()
    monkeypatch.setattr(post_training, "_saved", saved)
    ctx = SimpleNamespace(current_principal_id=1)
    await post_training.create_training_dataset(payload, None, ctx)
    saved.assert_awaited_once()
    with pytest.raises(InvalidException) as error:
        await post_training.create_training_dataset(
            payload.model_copy(update={"name": "One byte larger"}), None, ctx
        )
    assert "upload limit" in error.value.message


@pytest.mark.asyncio
async def test_training_log_is_scoped_and_can_read_older_attempts(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(
        post_training, "get_global_config", lambda: SimpleNamespace(data_dir=tmp_path)
    )
    access = AsyncMock(return_value=SimpleNamespace(attempt=2))
    monkeypatch.setattr(post_training, "_visible_job", access)
    session, ctx = Mock(), Mock()
    path = post_training._training_log_path(12, 1)
    post_training._save_training_log(path, "old\n")
    post_training._save_training_log(path, "new\n")
    response = await post_training.get_training_logs(12, session, ctx, attempt=1)
    assert response.body == b"new\n"
    access.assert_awaited_once_with(session, ctx, 12)
    assert (
        await post_training.has_training_logs(12, session, ctx, attempt=1)
    ).status_code == 200
    assert (
        await post_training.has_training_logs(12, session, ctx, attempt=2)
    ).status_code == 204
    with pytest.raises(post_training.NotFoundException):
        await post_training.get_training_logs(12, session, ctx, attempt=3)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("enabled", "reachable", "inference", "reason"),
    [
        (False, True, False, "no_training_worker"),
        (True, False, False, "worker_unavailable"),
        (True, True, True, "inference_busy"),
        (True, True, False, "waiting_for_assignment"),
    ],
)
async def test_queue_reason_tracks_worker_eligibility(
    monkeypatch, enabled, reachable, inference, reason
):
    worker = _training_worker(
        _cuda_gpu(0, 24),
        labels={"post-training": "enabled"} if enabled else {},
        unreachable=not reachable,
    )
    session = SimpleNamespace(
        exec=AsyncMock(side_effect=[Mock(all=lambda: [worker]), Mock(all=lambda: [])])
    )
    monkeypatch.setattr(
        post_training, "_busy_with_inference", AsyncMock(return_value=inference)
    )
    job = _job(state="queued", worker_id=None)
    assert await post_training._queue_reason(session, job) == reason


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("devices", "supports_pinning", "reason"),
    [
        ([], True, "no_cuda_worker"),
        ([_cuda_gpu(0, 24)], False, "gpu_pinning_unavailable"),
        (
            [_cuda_gpu(0, 24).model_copy(update={"uuid": "MIG-0001"})],
            True,
            "gpu_pinning_unavailable",
        ),
        ([_cuda_gpu(0, 12), _cuda_gpu(1, 12)], True, "insufficient_gpu_memory"),
        ([_cuda_gpu(0, 24)], True, "waiting_for_assignment"),
    ],
)
async def test_queue_reason_uses_single_device_capacity(
    monkeypatch, devices, supports_pinning, reason
):
    worker = _training_worker(*devices, supports_pinning=supports_pinning)
    session = SimpleNamespace(
        exec=AsyncMock(side_effect=[Mock(all=lambda: [worker]), Mock(all=lambda: [])])
    )
    monkeypatch.setattr(
        post_training, "_busy_with_inference", AsyncMock(return_value=False)
    )
    job = _job(state="queued", worker_id=None, min_gpu_memory_gib=24)
    assert await post_training._queue_reason(session, job) == reason
