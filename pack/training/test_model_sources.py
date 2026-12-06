import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

import model_sources
from errors import ModelLoadError, NetworkError, TrainingInputError
from model_sources import (
    SNAPSHOT_PATTERNS,
    TOKENIZER_PATTERNS,
    check_opd_tokenizers,
    check_weights,
    resolve_model,
)

COMMIT = "a" * 40


def weights(directory):
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "config.json").write_text("{}")
    (directory / "model.safetensors").touch()
    return directory


def test_patterns_never_fetch_code_or_pickles():
    for pattern in SNAPSHOT_PATTERNS + TOKENIZER_PATTERNS:
        assert not pattern.endswith((".py", ".bin", ".pt", ".pth", ".pkl"))
    assert "*.safetensors" in SNAPSHOT_PATTERNS
    assert "*.safetensors" not in TOKENIZER_PATTERNS


@pytest.mark.parametrize("missing", ["config.json", "model.safetensors"])
def test_check_weights_requires_config_and_safetensors(tmp_path, missing):
    model = weights(tmp_path / "m")
    (model / "pytorch_model.bin").touch()
    (model / missing).unlink()
    with pytest.raises(ModelLoadError, match="safetensors"):
        check_weights(model, "model")


def hub(monkeypatch, behavior):
    module = ModuleType("huggingface_hub")
    calls = []

    def snapshot_download(**kwargs):
        calls.append(kwargs)
        return behavior(**kwargs)

    module.snapshot_download = snapshot_download
    monkeypatch.setitem(sys.modules, "huggingface_hub", module)
    return calls


def test_huggingface_snapshot_is_pinned(monkeypatch, tmp_path):
    snapshot = weights(tmp_path / "models--org--m" / "snapshots" / COMMIT)
    calls = hub(monkeypatch, lambda **kwargs: str(snapshot))
    job = {"model_id": "org/m", "model_source": "huggingface", "attempt": 1}
    assert resolve_model(job, tmp_path, "model", None) == (snapshot, COMMIT)
    assert calls == [
        {
            "repo_id": "org/m",
            "revision": None,
            "allow_patterns": list(SNAPSHOT_PATTERNS),
        }
    ]


def test_huggingface_retry_reuses_the_resolved_revision(monkeypatch, tmp_path):
    snapshot = weights(tmp_path / "snapshots" / COMMIT)
    calls = hub(monkeypatch, lambda **kwargs: str(snapshot))
    job = {"model_id": "org/m", "attempt": 2}
    resolve_model(job, tmp_path, "model", COMMIT)
    assert calls[0]["revision"] == COMMIT


@pytest.mark.parametrize(
    "name, category",
    [
        ("RepositoryNotFoundError", TrainingInputError),
        ("GatedRepoError", TrainingInputError),
        ("RevisionNotFoundError", TrainingInputError),
        ("ConnectionError", NetworkError),
        ("LocalEntryNotFoundError", NetworkError),
    ],
)
def test_download_errors_are_classified(monkeypatch, tmp_path, name, category):
    error = type(name, (Exception,), {})

    def fail(**kwargs):
        raise error("private details")

    hub(monkeypatch, fail)
    job = {"teacher_model_id": "org/t", "attempt": 1}
    with pytest.raises(category) as raised:
        resolve_model(job, tmp_path, "teacher_model", None)
    assert "teacher model" in str(raised.value)
    assert "private details" not in str(raised.value)


def test_local_model_inside_root(monkeypatch, tmp_path):
    monkeypatch.setenv("GPUSTACK_TRAINING_MODEL_ROOT", str(tmp_path))
    model = weights(tmp_path / "local")
    job = {"model_id": str(model), "model_source": "local_path", "attempt": 1}
    assert resolve_model(job, tmp_path, "model", None) == (model, None)


def test_modelscope_snapshot_is_frozen_per_job(monkeypatch, tmp_path):
    module = ModuleType("modelscope")
    calls = []

    def snapshot_download(model_id, local_dir, allow_patterns):
        calls.append(allow_patterns)
        weights(Path(local_dir))

    module.snapshot_download = snapshot_download
    monkeypatch.setitem(sys.modules, "modelscope", module)
    job = {"model_id": "org/m", "model_source": "modelscope", "attempt": 1}
    directory, revision = resolve_model(job, tmp_path, "model", None)
    assert directory == tmp_path / "model-snapshots" / "model"
    assert revision is None
    marker = json.loads((directory / ".training-model.json").read_text())
    assert marker == {"repo": "org/m"}
    resolve_model({**job, "attempt": 2}, tmp_path, "model", None)
    assert len(calls) == 1
    with pytest.raises(TrainingInputError, match="another model"):
        resolve_model({**job, "model_id": "org/other"}, tmp_path, "model", None)


def test_modelscope_retry_without_snapshot_is_an_input_error(tmp_path):
    job = {"model_id": "org/m", "model_source": "modelscope", "attempt": 2}
    with pytest.raises(TrainingInputError, match="needed to resume"):
        resolve_model(job, tmp_path, "model", None)


def tokenizer(vocab, eos=1, bos=None):
    return SimpleNamespace(
        get_vocab=lambda: dict(vocab), eos_token_id=eos, bos_token_id=bos
    )


@pytest.mark.parametrize(
    "teacher, compatible",
    [
        (tokenizer({"a": 0, "b": 1}), True),
        (tokenizer({"a": 0, "c": 1}), False),
        (tokenizer({"a": 0, "b": 1}, eos=0), False),
        (tokenizer({"a": 0, "b": 1}, bos=0), False),
    ],
)
def test_opd_tokenizers_must_share_token_ids(
    monkeypatch, tmp_path, teacher, compatible
):
    loaded = {"student": tokenizer({"a": 0, "b": 1}), "teacher": teacher}
    calls = []

    def from_pretrained(path, **kwargs):
        calls.append(kwargs)
        return loaded[path.rsplit("/", 1)[-1]]

    module = ModuleType("transformers")
    module.AutoTokenizer = SimpleNamespace(from_pretrained=from_pretrained)
    monkeypatch.setitem(sys.modules, "transformers", module)
    if compatible:
        check_opd_tokenizers(tmp_path / "student", tmp_path / "teacher")
    else:
        with pytest.raises(TrainingInputError, match="identical token IDs"):
            check_opd_tokenizers(tmp_path / "student", tmp_path / "teacher")
    assert all(
        call == {"trust_remote_code": False, "local_files_only": True} for call in calls
    )


def test_unreadable_opd_tokenizer_is_a_model_load_error(monkeypatch, tmp_path):
    def from_pretrained(path, **kwargs):
        raise OSError("missing tokenizer.json")

    module = ModuleType("transformers")
    module.AutoTokenizer = SimpleNamespace(from_pretrained=from_pretrained)
    monkeypatch.setitem(sys.modules, "transformers", module)
    with pytest.raises(ModelLoadError, match="student tokenizer"):
        model_sources.check_opd_tokenizers(tmp_path / "s", tmp_path / "t")


def test_unreadable_model_directory_is_a_model_load_error(tmp_path, monkeypatch):
    model = tmp_path / "model"
    model.mkdir()

    def denied(self, *args, **kwargs):
        raise PermissionError(13, "Permission denied", str(self))

    monkeypatch.setattr(Path, "stat", denied)
    with pytest.raises(ModelLoadError, match="cannot read the base model"):
        check_weights(model, "model")
