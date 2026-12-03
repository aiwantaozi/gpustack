"""Check the probe's rendered prompt lengths against the pinned trainers."""

import importlib.util
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from measure_prompts import count_prompts


@unittest.skipUnless(
    importlib.util.find_spec("trl"), "Requires training image dependencies"
)
class MeasurementContractTests(unittest.TestCase):
    def test_pinned_trainers_and_measurement_encode_identical_prompts(self):
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import WhitespaceSplit
        from transformers import PreTrainedTokenizerFast
        from trl import GRPOTrainer, DistillationTrainer
        from agentic_rl import ToolUseGame

        words = [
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
        tokenizer = Tokenizer(
            WordLevel({w: i for i, w in enumerate(words)}, unk_token="<unk>")
        )
        tokenizer.pre_tokenizer = WhitespaceSplit()
        wrapped = PreTrainedTokenizerFast(
            tokenizer_object=tokenizer,
            unk_token="<unk>",
            eos_token="<eos>",
            chat_template=(
                "{% for tool in tools or [] %}tools {{ tool.function.name }} {% endfor %}"
                "{% for m in messages %}{{ m.role }} {{ m.content }} {% endfor %}"
                "{% if add_generation_prompt %}assistant{% endif %}"
            ),
        )
        prompts = [
            [{"role": "user", "content": "hello"}],
            [{"role": "user", "content": "hello world"}],
        ]
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(os.environ, {"GPUSTACK_TRAINING_MODEL_ROOT": tmp}),
        ):
            model = Path(tmp) / "m"
            wrapped.save_pretrained(model)
            for recipe, trainer in [
                ("grpo", GRPOTrainer),
                ("opd", DistillationTrainer),
                ("agentic-grpo", GRPOTrainer),
            ]:
                with self.subTest(recipe=recipe):
                    agentic = recipe == "agentic-grpo"
                    env = ToolUseGame(None)
                    tools = [env.list_fact_keys, env.lookup] if agentic else []
                    state = SimpleNamespace(
                        _is_vlm=False,
                        processing_class=wrapped,
                        tools=tools,
                        chat_template=None,
                        chat_template_kwargs={},
                        environment_factories={None: None} if agentic else None,
                        _env_tools={None: tools},
                        _batch_environments=[None] * len(prompts),
                    )
                    expected = trainer._tokenize_prompts(state, prompts)[0]
                    observed = count_prompts(
                        {
                            "recipe": recipe,
                            "model_id": str(model),
                            "model_source": "local_path",
                            "prompts": prompts,
                        }
                    )
                    self.assertEqual(observed, [len(ids) for ids in expected])
                    self.assertEqual(observed, [7, 8] if agentic else [3, 4])
