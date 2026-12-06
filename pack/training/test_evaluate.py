"""The evaluation tool only pairs an adapter with the base it was trained on."""

import pytest

from evaluate import base_model_error

REVISION = "c" * 40


def snapshot(root, repo="Qwen/Qwen2.5-0.5B-Instruct", revision=REVISION):
    path = root / f"models--{repo.replace('/', '--')}" / "snapshots" / revision
    path.mkdir(parents=True)
    return path


def test_absolute_base_must_be_the_same_directory(tmp_path):
    model = tmp_path / "model"
    model.mkdir()
    other = tmp_path / "other"
    other.mkdir()
    config = {"base_model_name_or_path": str(model)}
    assert base_model_error(config, model) is None
    assert "differs" in base_model_error(config, other)


def test_repository_base_matches_its_cache_snapshot(tmp_path):
    model = snapshot(tmp_path)
    config = {
        "base_model_name_or_path": "Qwen/Qwen2.5-0.5B-Instruct",
        "revision": REVISION,
    }
    assert base_model_error(config, model) is None


def test_repository_base_without_recorded_revision_matches_any_snapshot(tmp_path):
    model = snapshot(tmp_path, revision="d" * 40)
    config = {"base_model_name_or_path": "Qwen/Qwen2.5-0.5B-Instruct"}
    assert base_model_error(config, model) is None


def test_cache_snapshot_of_another_revision_is_rejected(tmp_path):
    model = snapshot(tmp_path, revision="d" * 40)
    config = {
        "base_model_name_or_path": "Qwen/Qwen2.5-0.5B-Instruct",
        "revision": REVISION,
    }
    assert f"revision {REVISION}" in base_model_error(config, model)


def test_cache_snapshot_of_another_repository_is_rejected(tmp_path):
    model = snapshot(tmp_path, repo="other/model")
    config = {"base_model_name_or_path": "Qwen/Qwen2.5-0.5B-Instruct"}
    assert "--base-model-id" in base_model_error(config, model)


@pytest.mark.parametrize(
    "confirmed, ok",
    [("Qwen/Qwen2.5-0.5B-Instruct", True), ("Qwen/Other", False), (None, False)],
)
def test_plain_directory_needs_explicit_repository_confirmation(
    tmp_path, confirmed, ok
):
    model = tmp_path / "exported"
    model.mkdir()
    config = {
        "base_model_name_or_path": "Qwen/Qwen2.5-0.5B-Instruct",
        "revision": REVISION,
    }
    assert (base_model_error(config, model, confirmed) is None) is ok


@pytest.mark.parametrize("value", [None, "", 3])
def test_missing_base_is_rejected(tmp_path, value):
    config = {"base_model_name_or_path": value}
    assert base_model_error(config, tmp_path) == (
        "The adapter does not record its base model."
    )
