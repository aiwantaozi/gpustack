import json
from types import SimpleNamespace
from unittest.mock import Mock

from fastapi import FastAPI
from fastapi.testclient import TestClient

from gpustack.api import exceptions
from gpustack.routes.worker import post_training_prompts as route
from gpustack.schemas.post_training_prompts import (
    PromptMeasurementRequest,
    PromptTokenCounts,
)


def payload(model_id):
    return PromptMeasurementRequest(
        model_id=str(model_id),
        model_source="local_path",
        recipe="grpo",
        prompts=[[{"role": "user", "content": "hello"}]],
    )


def test_worker_measurement_confines_model_and_resource_access(tmp_path, monkeypatch):
    mount = tmp_path / "models"
    model = mount / "model"
    model.mkdir(parents=True)
    monkeypatch.setenv("GPUSTACK_POST_TRAINING_IMAGE", "local/trainer:v1")
    monkeypatch.setenv("GPUSTACK_POST_TRAINING_MODEL_DIR", str(mount))
    client = Mock()

    def create(**options):
        assert options["network_mode"] == "none"
        assert (
            options["auto_remove"]
            and options["read_only"]
            and options["cap_drop"] == ["ALL"]
        )
        assert options["nano_cpus"] == 2_000_000_000 and options["mem_limit"] == "3g"
        assert options["environment"]["CUDA_VISIBLE_DEVICES"] == ""
        assert options["environment"]["NVIDIA_VISIBLE_DEVICES"] == "void"
        model_mount, scratch = options["mounts"]
        assert model_mount["ReadOnly"] and model_mount["Source"] == str(mount.resolve())
        from pathlib import Path

        directory = Path(scratch["Source"])
        request = json.loads((directory / "input.json").read_bytes())
        assert request["model_id"] == "/models/model"
        assert options["entrypoint"][0] == "timeout"
        container = Mock()
        container.start.side_effect = lambda: (directory / "result.json").write_text(
            '{"counts":[10]}'
        )
        return container

    client.containers.create.side_effect = create
    monkeypatch.setattr(route.docker, "from_env", lambda **kwargs: client)
    assert route._run_measurement(payload(model), tmp_path / "data").counts == [10]
    assert not list((tmp_path / "data" / "post-training").iterdir())
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    (mount / "escape").symlink_to(outside, target_is_directory=True)
    assert route._run_measurement(payload(mount / "escape"), tmp_path / "data") is None
    assert client.containers.create.call_count == 1


def test_measurement_route_is_authenticated_and_rejects_oversize(monkeypatch):
    app = FastAPI()
    exceptions.register_handlers(app)
    app.include_router(route.router)
    app.state.config = SimpleNamespace(data_dir="/data", token="registration-token")
    app.state.token = "worker-token"
    client = TestClient(app)
    assert client.post(
        "/post-training/measure-prompts", json=payload("/model").model_dump()
    ).status_code in (401, 403)
    client.headers.update({"Authorization": "Bearer worker-token"})
    call = Mock(return_value=PromptTokenCounts(counts=[4]))
    monkeypatch.setattr(route, "_run_measurement", call)
    assert (
        client.post(
            "/post-training/measure-prompts",
            content=b"x" * (route.MAX_PROMPT_BYTES + 1),
        ).status_code
        == 413
    )
    call.assert_not_called()
    assert client.post(
        "/post-training/measure-prompts", json=payload("/model").model_dump()
    ).json() == {"counts": [4]}
