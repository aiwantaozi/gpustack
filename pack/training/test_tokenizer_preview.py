"""Tokenizer preview: input limits, sequence limit and ms-swift token counts."""

import json
import sys
from types import ModuleType
from unittest.mock import Mock

import pytest

import tokenizer_preview
from errors import TrainingInputError
from model_sources import TOKENIZER_PATTERNS
from tokenizer_preview import preview_length, run_tokenizer_preview

REVISION = "e" * 40


class FakeTemplate:
    """Mimics ms-swift encoding with ``loss_scale last_round``.

    Every role marker and word is one token. Only the final assistant reply is
    labelled; right truncation keeps the first ``max_length`` tokens and masks
    the first label, as ``Template._truncate`` does.
    """

    def __init__(self, max_length):
        self.max_length = max_length
        self.mode = None
        self.vocab = {}

    def set_mode(self, mode):
        self.mode = mode

    def _token(self, word):
        if word == "EXPLODE":
            raise ValueError("unsupported content")
        return self.vocab.setdefault(word, len(self.vocab) + 1)

    def _encode(self, messages):
        input_ids, labels = [], []
        for index, message in enumerate(messages):
            role = self._token(f"<{message['role']}>")
            words = [self._token(word) for word in message["content"].split()]
            trained = index == len(messages) - 1 and message["role"] == "assistant"
            input_ids += [role, *words]
            labels += [-100] + (words if trained else [-100] * len(words))
        if self.max_length is not None and len(input_ids) > self.max_length:
            input_ids = input_ids[: self.max_length]
            labels = labels[: self.max_length]
            labels[0] = -100
        return {"input_ids": input_ids, "labels": labels}

    def encode(self, record):
        messages = record["messages"]
        if self.mode == "train":
            return self._encode(messages)
        assert self.mode == "rlhf"
        rejected = messages[:-1] + [
            {"role": "assistant", "content": record["rejected_response"]}
        ]
        encoded = {}
        for prefix, conversation in (("chosen", messages), ("rejected", rejected)):
            for key, value in self._encode(conversation).items():
                encoded[f"{prefix}_{key}"] = value
        return encoded


class FakeSwift:
    def __init__(self):
        self.ModelLoader = type("ModelLoader", (), {})
        self.processor_error = None
        self.get_processor = Mock(side_effect=self._processor)
        self.template_kwargs = None
        self.template = None

    def _processor(self, path, **kwargs):
        if self.processor_error:
            raise self.processor_error
        return {"path": path, **kwargs}

    def get_template(self, processor, **kwargs):
        self.template_kwargs = kwargs
        self.template = FakeTemplate(kwargs["max_length"])
        return self.template


@pytest.fixture
def swift(monkeypatch, tmp_path):
    fake = FakeSwift()
    package = ModuleType("swift")
    model = ModuleType("swift.model")
    model.ModelLoader = fake.ModelLoader
    model.get_processor = fake.get_processor
    template = ModuleType("swift.template")
    template.get_template = fake.get_template
    monkeypatch.setitem(sys.modules, "swift", package)
    monkeypatch.setitem(sys.modules, "swift.model", model)
    monkeypatch.setitem(sys.modules, "swift.template", template)
    fake.guard = Mock()
    monkeypatch.setattr("safe_loading.force_safe_model_loading", fake.guard)
    monkeypatch.delenv("USE_HF", raising=False)
    monkeypatch.setenv("GPUSTACK_TRAINING_MODEL_ROOT", str(tmp_path))
    (tmp_path / "model").mkdir()
    return fake


def sft_row(prompt_words=1, answer="yes"):
    return {
        "messages": [
            {"role": "user", "content": " ".join(["word"] * prompt_words)},
            {"role": "assistant", "content": answer},
        ]
    }


def dpo_row(prompt_words=1, chosen="yes", rejected="no"):
    return {
        "messages": [{"role": "user", "content": " ".join(["word"] * prompt_words)}],
        "chosen": chosen,
        "rejected": rejected,
    }


def write_job(tmp_path, recipe, rows, validation=None, **extra):
    job = {
        "recipe": recipe,
        "model_id": str(tmp_path / "model"),
        "model_source": "local_path",
        "dataset": {"rows": rows, "validation_rows": validation or []},
        **extra,
    }
    path = tmp_path / "job.json"
    path.write_text(json.dumps(job), encoding="utf-8")
    return path


def run(tmp_path, job_path):
    output = tmp_path / "output"
    output.mkdir(exist_ok=True)
    code = run_tokenizer_preview(job_path, output)
    report = output / "tokenizer-preview.json"
    error = output / "training-error.txt"
    return (
        code,
        json.loads(report.read_text()) if report.exists() else None,
        error.read_text() if error.exists() else None,
    )


def test_sft_counts_follow_training_template_and_truncation(tmp_path, swift):
    job = write_job(
        tmp_path,
        "sft-lora",
        [sft_row(1), sft_row(70)],
        [{}, {"messages": [{"role": "user", "content": "only a prompt"}]}],
        max_length=64,
    )
    code, report, error = run(tmp_path, job)
    assert (code, error) == (0, None)
    assert swift.template.mode == "train"
    assert swift.template_kwargs == {
        "max_length": 64,
        "truncation_strategy": "right",
        "loss_scale": "last_round",
    }
    swift.guard.assert_called_once_with(swift.ModelLoader)
    assert report["recipe"] == "sft-lora"
    assert report["model_revision"] is None
    assert report["max_length"] == 64
    short, long, empty, prompt_only = report["rows"]
    assert short == {
        "split": "train",
        "row_number": 1,
        "prompt_tokens": 3,
        "sequences": {
            "completion": {"input_tokens": 4, "retained_tokens": 4, "target_tokens": 1}
        },
        "error": None,
    }
    assert long["prompt_tokens"] == 72
    assert long["sequences"]["completion"] == {
        "input_tokens": 73,
        "retained_tokens": 64,
        "target_tokens": 0,
    }
    assert long["error"] == tokenizer_preview.SFT_NO_TARGET
    assert empty == {
        "split": "validation",
        "row_number": 1,
        "prompt_tokens": None,
        "sequences": {},
        "error": "Each dataset row needs a nonempty messages list.",
    }
    assert prompt_only["row_number"] == 2
    assert prompt_only["error"] == (
        "SFT requires a user prompt and a final assistant reply."
    )


def test_dpo_counts_report_both_sequences_and_target_errors(tmp_path, swift):
    rows = [dpo_row(1), dpo_row(62)]
    validation = [dpo_row(61, chosen="yes no", rejected="yes"), dpo_row(1, "a", "a")]
    job = write_job(tmp_path, "dpo", rows, validation, max_length=64)
    code, report, error = run(tmp_path, job)
    assert (code, error) == (0, None)
    assert swift.template.mode == "rlhf"
    first, long_prompt, same_targets, identical = report["rows"]
    assert first["prompt_tokens"] == 3
    assert first["sequences"] == {
        "chosen": {"input_tokens": 4, "retained_tokens": 4, "target_tokens": 1},
        "rejected": {"input_tokens": 4, "retained_tokens": 4, "target_tokens": 1},
    }
    assert first["error"] is None
    assert long_prompt["prompt_tokens"] == 64
    assert long_prompt["error"] == tokenizer_preview.DPO_PROMPT_TOO_LONG
    # Truncation leaves "yes" from both answers, so nothing distinguishes them.
    assert same_targets["sequences"]["chosen"]["retained_tokens"] == 64
    assert same_targets["error"] == tokenizer_preview.DPO_NO_DISTINCT_TARGET
    assert identical["sequences"] == {}
    assert identical["error"] == (
        "DPO requires nonempty, distinct chosen and rejected answers."
    )


def test_template_failures_do_not_echo_row_content(tmp_path, swift):
    job = write_job(tmp_path, "sft-lora", [sft_row(1, answer="EXPLODE secret")])
    code, report, _ = run(tmp_path, job)
    assert code == 0
    (row,) = report["rows"]
    assert row == {
        "split": "train",
        "row_number": 1,
        "prompt_tokens": None,
        "sequences": {},
        "error": tokenizer_preview.TEMPLATE_ERROR,
    }


def test_hub_tokenizer_downloads_only_tokenizer_files(tmp_path, swift, monkeypatch):
    download = Mock(return_value=str(tmp_path / "model"))
    monkeypatch.setattr("huggingface_hub.snapshot_download", download)
    job = write_job(
        tmp_path,
        "sft-lora",
        [sft_row()],
        model_id="Qwen/Qwen2.5-0.5B-Instruct",
        model_source="huggingface",
        model_revision=REVISION,
    )
    code, report, _ = run(tmp_path, job)
    assert code == 0
    assert report["model_revision"] == REVISION
    download.assert_called_once_with(
        repo_id="Qwen/Qwen2.5-0.5B-Instruct",
        revision=REVISION,
        allow_patterns=list(TOKENIZER_PATTERNS),
    )
    assert not any("safetensors" in pattern for pattern in TOKENIZER_PATTERNS)
    swift.get_processor.assert_called_once_with(
        str(tmp_path / "model"), download_model=False, use_hf=True
    )


@pytest.mark.parametrize(
    "extra, message",
    [
        (
            {"model_id": "org/name", "model_source": "huggingface"},
            "full Hugging Face commit hash",
        ),
        ({"model_id": "org/name", "model_source": "modelscope"}, "local model"),
    ],
)
def test_hub_tokenizer_requires_pinned_hugging_face_revision(
    tmp_path, swift, extra, message
):
    job = write_job(tmp_path, "sft-lora", [sft_row()], **extra)
    code, report, error = run(tmp_path, job)
    assert (code, report) == (1, None)
    assert message in error


def test_unloadable_tokenizer_is_an_input_error(tmp_path, swift):
    swift.processor_error = OSError("no tokenizer")
    code, report, error = run(tmp_path, write_job(tmp_path, "dpo", [dpo_row()]))
    assert (code, report) == (1, None)
    assert error == "Could not load the selected model's tokenizer."


@pytest.mark.parametrize(
    "job, expected",
    [
        ({"recipe": "sft-lora"}, 1024),
        ({"recipe": "dpo"}, 1024),
        ({"recipe": "dpo", "dpo_options": {"max_length": 512}}, 512),
        ({"recipe": "sft-lora", "dpo_options": {"max_length": 512}}, 1024),
        (
            {"recipe": "dpo", "max_length": 8192, "dpo_options": {"max_length": 512}},
            8192,
        ),
        ({"recipe": "sft-lora", "max_length": 32768}, 32768),
        ({"recipe": "sft-lora", "max_length": 64}, 64),
    ],
)
def test_preview_length(job, expected):
    assert preview_length(job) == expected


@pytest.mark.parametrize(
    "job",
    [
        {"recipe": "sft-lora", "max_length": 63},
        {"recipe": "sft-lora", "max_length": 32769},
        {"recipe": "sft-lora", "max_length": "2048"},
        {"recipe": "dpo", "dpo_options": {"max_length": 40000}},
        {"recipe": "dpo", "dpo_options": []},
    ],
)
def test_preview_length_rejects_invalid_values(job):
    with pytest.raises(TrainingInputError):
        preview_length(job)


@pytest.mark.parametrize(
    "content, message",
    [
        (b" " * (1024**2 + 1), "1 MiB"),
        (b"not json", "valid JSON"),
        (
            json.dumps({"recipe": "grpo", "dataset": {"rows": [{}]}}).encode(),
            "SFT and DPO",
        ),
        (
            json.dumps(
                {
                    "recipe": "sft-lora",
                    "dataset": {"rows": [{}] * 8, "validation_rows": [{}] * 3},
                }
            ).encode(),
            "at most 10 rows",
        ),
        (
            json.dumps({"recipe": "sft-lora", "dataset": {"rows": []}}).encode(),
            "at least one",
        ),
    ],
)
def test_rejected_input_writes_error_and_no_report(tmp_path, content, message, capsys):
    path = tmp_path / "job.json"
    path.write_bytes(content)
    code, report, error = run(tmp_path, path)
    assert (code, report) == (1, None)
    assert message in error
    assert message in capsys.readouterr().err


def test_previous_report_is_removed_before_running(tmp_path, swift):
    output = tmp_path / "output"
    output.mkdir()
    (output / "tokenizer-preview.json").write_text("{}")
    path = tmp_path / "job.json"
    path.write_text("not json")
    assert run_tokenizer_preview(path, output) == 1
    assert not (output / "tokenizer-preview.json").exists()
