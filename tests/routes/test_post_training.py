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
from gpustack.schemas.post_training import (
    PostTrainingClaim,
    PostTrainingClaimRequest,
    PostTrainingDataset,
    PostTrainingDatasetCreate,
    PostTrainingJob,
    PostTrainingJobCreate,
    PostTrainingWorkerReport,
)
from gpustack.schemas.principals import PrincipalType
from gpustack.schemas.workers import WorkerStateEnum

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
    assert "opd" not in {
        row["id"] for row in await post_training.list_training_recipes()
    }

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
async def test_create_opd_job_persists_resolved_options_and_teacher(
    monkeypatch, options
):
    monkeypatch.setenv("GPUSTACK_POST_TRAINING_RECIPES", "opd")
    monkeypatch.setenv("GPUSTACK_POST_TRAINING_OPD_MODEL_ID", "owner/student")
    monkeypatch.setenv("GPUSTACK_POST_TRAINING_TEACHER_MODEL_ID", "owner/teacher")
    dataset = PostTrainingDataset(
        name="Distillation prompts",
        rows=_ROWS,
        validation_rows=[],
        owner_principal_id=4,
    )
    session = SimpleNamespace(get=AsyncMock(return_value=dataset))
    ctx = SimpleNamespace(current_principal_id=4)
    monkeypatch.setattr(post_training, "assert_resource_visible", Mock())
    monkeypatch.setattr(
        post_training, "_target_cluster", AsyncMock(return_value=SimpleNamespace(id=2))
    )
    monkeypatch.setattr(
        post_training, "_saved", AsyncMock(side_effect=lambda _, job: job)
    )
    job = await post_training.create_training_job(
        PostTrainingJobCreate(
            name="OPD smoke", dataset_id=3, recipe="opd", opd_options=options
        ),
        session,
        ctx,
    )
    assert job.model_id == "owner/student"
    assert job.teacher_model_id == "owner/teacher"
    expected = _OPD_DEFAULTS | (options or {})
    assert job.opd_options == expected

    job.id = 8
    job.created_at = job.updated_at = datetime.now(timezone.utc)
    dataset.id = 3
    claim = PostTrainingClaim.model_validate(
        await post_training._claim_payload(session, job)
    )
    assert claim.model_dump()["opd_options"] == expected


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
    ("requested_model", "saved_model"),
    [(None, "owner/default"), ("owner/alternative", "owner/alternative")],
)
async def test_create_job_persists_allowed_recipe_model(
    monkeypatch, requested_model, saved_model
):
    monkeypatch.setenv("GPUSTACK_POST_TRAINING_RECIPES", "sft-lora")
    monkeypatch.setenv("GPUSTACK_POST_TRAINING_MODEL_ID", "owner/default")
    monkeypatch.setenv("GPUSTACK_POST_TRAINING_SFT_LORA_MODEL_IDS", "owner/alternative")
    dataset = PostTrainingDataset(
        name="Training examples",
        rows=[
            {"messages": _ROWS[0]["messages"] + [{"role": "assistant", "content": "2"}]}
        ],
        validation_rows=[],
        owner_principal_id=4,
    )
    session = SimpleNamespace(get=AsyncMock(return_value=dataset))
    ctx = SimpleNamespace(current_principal_id=4)
    monkeypatch.setattr(post_training, "assert_resource_visible", Mock())
    monkeypatch.setattr(
        post_training, "_target_cluster", AsyncMock(return_value=SimpleNamespace(id=2))
    )
    monkeypatch.setattr(
        post_training, "_saved", AsyncMock(side_effect=lambda _, job: job)
    )
    payload = PostTrainingJobCreate(
        name="Smoke", dataset_id=3, recipe="sft-lora", model_id=requested_model
    )
    job = await post_training.create_training_job(payload, session, ctx)
    assert job.model_id == saved_model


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
    with pytest.raises(ConflictException):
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
    worker = SimpleNamespace(
        id=9,
        name="trainer",
        state=WorkerStateEnum.READY,
        unreachable=False,
        labels={"post-training": "enabled"},
        cluster_id=2,
    )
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
                SimpleNamespace(first=lambda: job),
            ]
        ),
        get=AsyncMock(return_value=dataset),
    )
    payload = await post_training.claim_training_job(
        PostTrainingClaimRequest(worker_id=9), session, Mock()
    )
    assert payload["state"] == "claimed" and payload["attempt"] == 1
    assert payload["worker_id"] == 9
    assert payload["dataset"].rows[0].messages[0].content == "1 + 1?"
    assert "evaluation_rows" not in payload["dataset"].model_dump()


@pytest.mark.asyncio
async def test_inference_ownership_blocks_training_admission(monkeypatch):
    worker = SimpleNamespace(
        id=9,
        name="trainer",
        state=WorkerStateEnum.READY,
        unreachable=False,
        labels={"post-training": "enabled"},
        cluster_id=2,
    )
    monkeypatch.setattr(post_training, "_worker", AsyncMock(return_value=worker))
    monkeypatch.setattr(
        post_training, "_busy_with_inference", AsyncMock(return_value=True)
    )
    session = SimpleNamespace(
        exec=AsyncMock(return_value=SimpleNamespace(first=lambda: None))
    )
    result = await post_training.claim_training_job(
        PostTrainingClaimRequest(worker_id=9), session, Mock()
    )
    assert result is None


@pytest.mark.asyncio
async def test_cancel_resumes_on_worker_with_committed_checkpoint(monkeypatch):
    job = _job(state="running")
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
    resumed = await post_training.resume_training_job(8, session, actor)
    assert resumed.state == "queued" and resumed.worker_id == 9
    assert resumed.checkpoint == "checkpoint-1"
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
    with pytest.raises(ConflictException) as error:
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
