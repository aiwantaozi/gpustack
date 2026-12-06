"""Prompt measurement renders the rollout prompt with the model's tokenizer."""

import pytest

from measure_prompts import count_prompts

WORDS = [
    "<unk>",
    "<eos>",
    "assistant",
    "user",
    "hello",
    "world",
    "tools",
    "lookup",
    "list_fact_keys",
]
TEMPLATE = (
    "{% for tool in tools or [] %}tools {{ tool.function.name }} {% endfor %}"
    "{% for m in messages %}{{ m.role }} {{ m.content }} {% endfor %}"
    "{% if add_generation_prompt %}assistant{% endif %}"
)
PROMPTS = [
    [{"role": "user", "content": "hello"}],
    [{"role": "user", "content": "hello world"}],
]


@pytest.fixture
def model(tmp_path, monkeypatch):
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import WhitespaceSplit
    from transformers import PreTrainedTokenizerFast

    tokenizer = Tokenizer(
        WordLevel({word: i for i, word in enumerate(WORDS)}, unk_token="<unk>")
    )
    tokenizer.pre_tokenizer = WhitespaceSplit()
    wrapped = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        unk_token="<unk>",
        eos_token="<eos>",
        chat_template=TEMPLATE,
    )
    path = tmp_path / "model"
    wrapped.save_pretrained(path)
    monkeypatch.setenv("GPUSTACK_TRAINING_MODEL_ROOT", str(tmp_path))
    return path


@pytest.mark.parametrize(
    "recipe, counts",
    [
        ("grpo", [3, 4]),
        ("opd", [3, 4]),
        # Agentic prompts advertise list_fact_keys and lookup.
        ("agentic-grpo", [7, 8]),
    ],
)
def test_counts_generation_prompts(model, recipe, counts):
    request = {
        "recipe": recipe,
        "model_id": str(model),
        "model_source": "local_path",
        "prompts": PROMPTS,
    }
    assert count_prompts(request) == counts
