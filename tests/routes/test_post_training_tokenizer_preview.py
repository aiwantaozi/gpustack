from datetime import datetime, timedelta, timezone

import httpx
import pytest
import pytest_asyncio
from fastapi import FastAPI, Request
from sqlalchemy.ext.asyncio import create_async_engine
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.api.auth import get_current_user, get_worker_principal
from gpustack.api.exceptions import register_handlers
from gpustack.api.tenant import TenantContext, get_tenant_context
from gpustack.routes import post_training_tokenizer_preview
from gpustack.routes.routes import management_router
from gpustack.schemas.clusters import Cluster
from gpustack.schemas.post_training import PostTrainingDataset
from gpustack.schemas.post_training_tokenizer_preview import (
    PostTrainingTokenizerPreview,
)
from gpustack.schemas.principals import Principal, PrincipalType
from gpustack.schemas.workers import Worker, WorkerStateEnum
from gpustack.server.db import get_session

_PATH = "/v2/post-training/tokenizer-previews"
_WORKER_PATH = "/v2/post-training/worker/tokenizer-previews"
_USER = {"role": "user", "content": "Private dataset prompt"}
_ASSISTANT = {"role": "assistant", "content": "Private dataset reply"}
_WORKER_HEADERS = {"x-test-worker": "11"}
_REQUEST = {"recipe": "sft-lora", "dataset_id": 3}


@pytest_asyncio.fixture
async def previews(monkeypatch):
    monkeypatch.setenv("GPUSTACK_POST_TRAINING_ENABLED", "true")
    monkeypatch.setenv("GPUSTACK_POST_TRAINING_TOKENIZER_PREVIEW", "true")
    monkeypatch.setenv("GPUSTACK_POST_TRAINING_RECIPES", "sft-lora,dpo")
    monkeypatch.setenv("GPUSTACK_POST_TRAINING_MODEL_ID", "/local/model")
    clock = [datetime.now(timezone.utc)]
    monkeypatch.setattr(post_training_tokenizer_preview, "_utcnow", lambda: clock[0])

    admin = Principal(id=7, name="admin", kind=PrincipalType.USER, is_admin=True)
    org = Principal(id=9, name="first-org", kind=PrincipalType.ORG)
    other_org = Principal(id=10, name="second-org", kind=PrincipalType.ORG)
    workers = {
        i: Principal(id=i, name=f"worker-{i}", kind=PrincipalType.SYSTEM)
        for i in (11, 12, 13)
    }
    context = TenantContext(
        user=admin, is_platform_admin=True, current_principal_id=9, org_role=None
    )
    sft = {"messages": [_USER, _ASSISTANT]}
    dpo = {"messages": [_USER], "chosen": "Better", "rejected": "Worse"}
    engine = create_async_engine("sqlite+aiosqlite://")
    async with engine.begin() as conn:
        for schema in (
            Principal,
            Cluster,
            Worker,
            PostTrainingDataset,
            PostTrainingTokenizerPreview,
        ):
            await conn.run_sync(schema.__table__.create)
    async with AsyncSession(engine, expire_on_commit=False) as session:
        session.add_all(
            [
                admin,
                org,
                other_org,
                *workers.values(),
                Cluster(id=2, name="local", owner_principal_id=9),
                Cluster(id=4, name="other-local", owner_principal_id=10),
                *[
                    Worker(
                        id=worker_id,
                        cluster_id=cluster_id,
                        owner_principal_id=owner,
                        system_principal_id=worker_id,
                        name=f"worker-{worker_id}",
                        hostname=f"worker-{worker_id}",
                        ip="192.0.2.1",
                        port=10150,
                        ifname="eth0",
                        worker_uuid=str(worker_id),
                        state=WorkerStateEnum.READY,
                        labels=(
                            {"post-training-tokenizer-preview": "enabled"}
                            if worker_id == 11
                            else {"post-training": "enabled"}
                        ),
                    )
                    for worker_id, cluster_id, owner in (
                        (11, 2, 9),
                        (12, 4, 10),
                        (13, 2, 9),
                    )
                ],
                PostTrainingDataset(
                    id=3,
                    name="SFT",
                    owner_principal_id=9,
                    row_count=8,
                    validation_row_count=8,
                    evaluation_row_count=0,
                    rows=[sft] * 8,
                    validation_rows=[sft] * 8,
                    evaluation_rows=[],
                ),
                PostTrainingDataset(
                    id=5,
                    name="DPO",
                    owner_principal_id=9,
                    row_count=1,
                    validation_row_count=0,
                    evaluation_row_count=0,
                    rows=[dpo],
                    validation_rows=[],
                    evaluation_rows=[],
                ),
            ]
        )
        await session.commit()

        async def test_session():
            yield session

        def actor(request: Request):
            worker_id = request.headers.get("x-test-worker")
            return workers[int(worker_id)] if worker_id else admin

        app = FastAPI()
        register_handlers(app)
        app.include_router(management_router)
        app.dependency_overrides[get_session] = test_session
        app.dependency_overrides[get_current_user] = actor
        app.dependency_overrides[get_worker_principal] = actor
        app.dependency_overrides[get_tenant_context] = lambda: context
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            yield client, context, clock, session
    await engine.dispose()


def _result(recipe, train_count, validation_count, max_length=1024):
    names = ["completion"] if recipe == "sft-lora" else ["chosen", "rejected"]
    return {
        "recipe": recipe,
        "model_revision": None,
        "max_length": max_length,
        "rows": [
            {
                "split": split,
                "row_number": row,
                "prompt_tokens": 6,
                "sequences": {
                    name: {
                        "input_tokens": 14,
                        "retained_tokens": 14,
                        "target_tokens": 8,
                    }
                    for name in names
                },
                "error": None,
            }
            for split, count in (
                ("train", train_count),
                ("validation", validation_count),
            )
            for row in range(1, count + 1)
        ],
    }


async def _claim(client, worker_id=11, header_id=None):
    return await client.post(
        f"{_WORKER_PATH}/claim",
        headers={"x-test-worker": str(header_id or worker_id)},
        json={"worker_id": worker_id},
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "recipe,dataset_id,train_count,validation_count,max_length,options",
    [
        ("sft-lora", 3, 5, 5, 1024, None),
        ("dpo", 5, 1, 0, 256, "dpo_options"),
        ("dpo", 5, 1, 0, 32768, "dpo_options"),
        ("sft-lora", 3, 5, 5, 8192, "training_options"),
        ("dpo", 5, 1, 0, 4096, "training_options"),
    ],
)
async def test_user_submits_and_worker_reports_bounded_statistics(
    previews, recipe, dataset_id, train_count, validation_count, max_length, options
):
    client, ctx, clock, _ = previews
    request = {"recipe": recipe, "dataset_id": dataset_id, "cluster_id": 2}
    if options is not None:
        request[options] = {"max_length": max_length}
    created = await client.post(_PATH, json=request)
    assert created.status_code == 201, created.text
    preview = created.json()
    assert preview["state"] == "queued"
    url = f"{_PATH}/{preview['id']}"
    report_url = f"{_WORKER_PATH}/{preview['id']}/report"

    assert (await _claim(client, worker_id=12)).json() is None
    assert (await _claim(client, header_id=12)).status_code == 403
    claim = await _claim(client)
    assert claim.status_code == 200, claim.text
    claim_body = claim.json()
    assert len(claim_body["dataset"]["rows"]) == train_count
    assert len(claim_body["dataset"]["validation_rows"]) == validation_count
    assert claim_body["model_id"] == "/local/model"
    assert claim_body["model_source"] == "local_path"
    assert datetime.fromisoformat(claim_body["expires_at"]) == clock[0] + timedelta(
        minutes=3
    )
    assert claim_body["max_length"] == max_length
    if recipe == "dpo":
        assert claim_body["dpo_options"]["max_length"] == max_length
    else:
        assert claim_body["dpo_options"] is None
    assert (await _claim(client)).json() == claim_body
    assert (await client.get(url)).json()["state"] == "running"

    ctx.current_principal_id = 10
    assert (await client.get(url)).status_code == 404
    assert (await client.post(_PATH, json=request)).status_code == 404
    ctx.current_principal_id = 9

    result = _result(recipe, train_count, validation_count, max_length)
    if recipe == "sft-lora":
        result["rows"][-1][
            "error"
        ] = "An SFT row has no trainable answer tokens after truncation."
        result["rows"][-1]["sequences"]["completion"]["target_tokens"] = 0
    payload = {"worker_id": 11, "state": "succeeded", "result": result}
    for worker_id in (12, 13):
        forbidden = await client.post(
            report_url,
            json={**payload, "worker_id": worker_id},
            headers={"x-test-worker": str(worker_id)},
        )
        assert forbidden.status_code == 404, forbidden.text
    for _ in range(2):
        response = await client.post(report_url, json=payload, headers=_WORKER_HEADERS)
        assert response.status_code == 200, response.text
        assert response.json()["result"] == result
    report = await client.get(url)
    assert report.json() == {
        "id": preview["id"],
        "state": "succeeded",
        "result": result,
        "error": None,
    }
    assert "Private dataset" not in report.text


@pytest.mark.asyncio
async def test_preview_expiration_and_supersession_release_a_worker(previews):
    client, _, clock, _ = previews
    first = (await client.post(_PATH, json=_REQUEST)).json()["id"]
    assert (await _claim(client)).json()["id"] == first
    second = (await client.post(_PATH, json=_REQUEST)).json()["id"]
    superseded = (await client.get(f"{_PATH}/{first}")).json()
    assert superseded["state"] == "failed"
    assert "newer" in superseded["error"]
    assert (await _claim(client)).json()["id"] == second

    clock[0] += timedelta(minutes=4)
    assert (await _claim(client)).json() is None
    response = await client.post(
        f"{_WORKER_PATH}/{second}/report",
        json={
            "worker_id": 11,
            "state": "succeeded",
            "result": _result("sft-lora", 5, 5),
        },
        headers=_WORKER_HEADERS,
    )
    assert response.status_code == 409, response.text
    timeout = (await client.get(f"{_PATH}/{second}")).json()
    assert timeout["state"] == "failed"
    assert "did not finish" in timeout["error"]
    third = (await client.post(_PATH, json=_REQUEST)).json()["id"]
    clock[0] += timedelta(minutes=6)
    assert (await _claim(client)).json() is None
    assert (
        "No eligible Worker" in (await client.get(f"{_PATH}/{third}")).json()["error"]
    )


@pytest.mark.asyncio
async def test_preview_rejects_non_local_or_archived_and_reports_worker_failure(
    previews, monkeypatch
):
    client, _, clock, session = previews
    assert (await client.get(f"{_PATH}/capabilities")).json() == {"enabled": True}
    remote = await client.post(
        _PATH, json={**_REQUEST, "model_id": "org/model", "model_source": "huggingface"}
    )
    assert remote.status_code == 422, remote.text
    assert "local model" in remote.text
    dataset = await session.get(PostTrainingDataset, 3)
    dataset.archived_at = clock[0]
    await session.commit()
    assert (await client.post(_PATH, json=_REQUEST)).status_code == 409
    dataset.archived_at = None
    await session.commit()
    created = await client.post(_PATH, json=_REQUEST)
    assert created.status_code == 201, created.text
    row_id = (await _claim(client)).json()["id"]
    result = _result("sft-lora", 5, 5)
    result["rows"][0]["error"] = "Some private data from the worker"
    report_url = f"{_WORKER_PATH}/{row_id}/report"
    assert (
        await client.post(
            report_url,
            headers=_WORKER_HEADERS,
            json={"worker_id": 11, "state": "succeeded", "result": result},
        )
    ).status_code == 422
    failed = await client.post(
        report_url,
        headers=_WORKER_HEADERS,
        json={
            "worker_id": 11,
            "state": "failed",
            "error": "Some private data from the worker",
        },
    )
    assert failed.status_code == 200, failed.text
    assert failed.json()["state"] == "failed"
    assert "private data" not in failed.text
    monkeypatch.delenv("GPUSTACK_POST_TRAINING_TOKENIZER_PREVIEW")
    assert (await client.get(f"{_PATH}/capabilities")).json() == {"enabled": False}
    assert (await client.post(_PATH, json=_REQUEST)).status_code == 404


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "request_options",
    [
        {"recipe": "sft-lora", "dpo_options": {"max_length": 512}},
        {"recipe": "dpo", "dpo_options": {"max_length": 32769}},
        {"recipe": "sft-lora", "training_options": {"max_length": 32769}},
        {"recipe": "sft-lora", "training_options": {"beta": 0.1}},
    ],
)
async def test_preview_rejects_options_outside_the_training_schema(
    previews, request_options
):
    client, _, _, _ = previews
    request = {"dataset_id": 3, "cluster_id": 2} | request_options
    assert (await client.post(_PATH, json=request)).status_code == 422
