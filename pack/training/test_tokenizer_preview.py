import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


RUNNER = Path(__file__).with_name("train.py")


class TokenizerPreviewTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.job_path = self.root / "job.json"
        self.output = self.root / "output"
        self.report = self.output / "tokenizer-preview.json"

    def run_preview(self):
        return subprocess.run(
            [
                sys.executable,
                str(RUNNER),
                "--tokenizer-preview",
                self.job_path,
                self.output,
            ],
            env={**os.environ, "GPUSTACK_TRAINING_MODEL_ROOT": str(self.root)},
            capture_output=True,
            text=True,
            timeout=60,
        )

    def test_rejects_preview_input_over_one_mib(self):
        self.job_path.write_bytes(b" " * (1024**2 + 1))
        response = self.run_preview()
        self.assertNotEqual(response.returncode, 0)
        self.assertIn("1 MiB", response.stderr)
        self.assertIn("1 MiB", (self.output / "training-error.txt").read_text())
        self.assertFalse(self.report.exists())

    def test_rejects_more_than_ten_rows_across_splits(self):
        self.job_path.write_text(
            json.dumps(
                {
                    "recipe": "sft-lora",
                    "dataset": {"rows": [{}] * 8, "validation_rows": [{}] * 3},
                }
            ),
            encoding="utf-8",
        )
        response = self.run_preview()
        self.assertNotEqual(response.returncode, 0)
        self.assertIn("at most 10 rows", response.stderr)

    @unittest.skipUnless(
        all(importlib.util.find_spec(package) for package in ("trl", "tokenizers")),
        "Requires the pinned training image dependencies",
    )
    def test_uses_real_tokenizer_and_retains_invalid_row_positions(self):
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import WhitespaceSplit
        from transformers import PreTrainedTokenizerFast

        model = self.root / "model"
        vocab = {
            word: i
            for i, word in enumerate(
                ("<unk>", "<eos>", "user", "assistant", "word", "yes", "no")
            )
        }
        tokenizer = Tokenizer(WordLevel(vocab, unk_token="<unk>"))
        tokenizer.pre_tokenizer = WhitespaceSplit()
        wrapped = PreTrainedTokenizerFast(
            tokenizer_object=tokenizer,
            eos_token="<eos>",
            unk_token="<unk>",
            chat_template=(
                "{% for m in messages %}{{ m.role }} {{ m.content }} "
                "{% if m.role == 'assistant' %}<eos> {% endif %}{% endfor %}"
                "{% if add_generation_prompt %}assistant {% endif %}"
            ),
        )
        wrapped.save_pretrained(model)

        def sft_row(words):
            return {
                "messages": [
                    {"role": "user", "content": "word " * words},
                    {"role": "assistant", "content": "yes"},
                ]
            }

        def dpo_row(words, rejected="no"):
            return {
                "messages": [{"role": "user", "content": "word " * words}],
                "chosen": "yes",
                "rejected": rejected,
            }

        spec = {"model_id": str(model), "model_source": "local_path"}
        for recipe, options, rows, validation in (
            ("sft-lora", {}, [sft_row(1), sft_row(1022)], [{}]),
            (
                "dpo",
                {"dpo_options": {"max_length": 64}},
                [dpo_row(1), dpo_row(62)],
                [dpo_row(61, "yes no")],
            ),
        ):
            with self.subTest(recipe=recipe):
                self.job_path.write_text(
                    json.dumps(
                        {
                            **spec,
                            **options,
                            "recipe": recipe,
                            "dataset": {"rows": rows, "validation_rows": validation},
                        }
                    ),
                    encoding="utf-8",
                )
                response = self.run_preview()
                self.assertEqual(response.returncode, 0, response.stderr)
                result = json.loads(self.report.read_text(encoding="utf-8"))
                first, long, invalid = result["rows"]
                key = "completion" if recipe == "sft-lora" else "chosen"
                self.assertEqual(first["prompt_tokens"], 3)
                self.assertEqual(
                    first["sequences"][key],
                    {"input_tokens": 5, "retained_tokens": 5, "target_tokens": 2},
                )
                self.assertIsNone(first["error"])
                self.assertEqual(long["sequences"][key]["target_tokens"], 0)
                self.assertEqual(
                    long["sequences"][key]["retained_tokens"], result["max_length"]
                )
                self.assertIsNotNone(long["error"])
                self.assertEqual((long["split"], long["row_number"]), ("train", 2))
                self.assertEqual(
                    (invalid["split"], invalid["row_number"]), ("validation", 1)
                )
                self.assertIsNotNone(invalid["error"])
