import os

import pytest
from fastapi import HTTPException

from gpustack.routes.worker import filesystem


@pytest.mark.asyncio
async def test_training_config_can_read_a_hub_blob_inside_the_mount(
    monkeypatch, tmp_path
):
    root = tmp_path / "mounted"
    snapshot = root / "snapshot"
    snapshot.mkdir(parents=True)
    blob = root / "blob"
    blob.write_text('{"model_type":"qwen2"}')
    (snapshot / "config.json").symlink_to(blob)
    monkeypatch.setenv("GPUSTACK_POST_TRAINING_MODEL_DIR", str(root))
    response = await filesystem.read_training_model_config(str(snapshot))
    assert response.body == blob.read_bytes()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "case",
    ["no_mount", "absolute", "traversal", "symlink", "oversized", "fifo", "array"],
)
async def test_training_config_requires_small_regular_model_config_beneath_mount(
    monkeypatch, tmp_path, case
):
    root = tmp_path / "mounted"
    model = root / "example"
    model.mkdir(parents=True)
    other = tmp_path / "outside"
    other.mkdir()
    (other / "config.json").write_text('{"value":"outside"}')
    config = model / "config.json"
    monkeypatch.setenv("GPUSTACK_POST_TRAINING_MODEL_DIR", str(root))
    if case == "no_mount":
        monkeypatch.delenv("GPUSTACK_POST_TRAINING_MODEL_DIR")
        config.write_text("{}")
    elif case == "absolute":
        model = other
    elif case == "traversal":
        model = model / ".." / ".." / "outside"
    elif case == "symlink":
        config.symlink_to(other / "config.json")
    elif case == "oversized":
        config.write_bytes(b" " * filesystem.MAX_TRAINING_CONFIG_BYTES + b"{}")
    elif case == "fifo":
        os.mkfifo(config)
    else:
        config.write_text("[]")
    with pytest.raises(HTTPException) as error:
        await filesystem.read_training_model_config(str(model))
    assert error.value.status_code == 404
