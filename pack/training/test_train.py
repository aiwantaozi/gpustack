import json
import tempfile
import unittest
from pathlib import Path

from train import (
    checkpoint_complete,
    exact_reward,
    format_dpo,
    format_online,
    format_sft,
    last_checkpoint,
    load_job,
    write_result,
)


class TrainingContractTests(unittest.TestCase):
    def test_sft_keeps_only_final_reply_in_completion(self):
        row = {
            "messages": [
                {"role": "system", "content": "Keep answers short."},
                {"role": "user", "content": "Question"},
                {"role": "assistant", "content": "Answer"},
            ]
        }
        self.assertEqual(
            format_sft(row),
            {"prompt": row["messages"][:-1], "completion": row["messages"][-1:]},
        )

    def test_sft_requires_a_nonempty_final_assistant_reply(self):
        for messages in (
            [{"role": "user", "content": "Question"}],
            [
                {"role": "user", "content": "Question"},
                {"role": "assistant", "content": " "},
            ],
        ):
            with self.assertRaises(ValueError):
                format_sft({"messages": messages})

    def test_checkpoints_require_complete_state_and_commit_marker(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            older, newer = (root / f"checkpoint-{step}" for step in (2, 10))
            for checkpoint in (older, newer):
                checkpoint.mkdir()
                for name in (
                    "adapter_model.safetensors",
                    "adapter_config.json",
                    "optimizer.pt",
                    "scheduler.pt",
                    "trainer_state.json",
                    "rng_state.pth",
                ):
                    (checkpoint / name).write_text("{}")
            (older / ".complete").touch()
            self.assertTrue(checkpoint_complete(older))
            self.assertFalse(checkpoint_complete(newer))
            self.assertEqual(last_checkpoint(root), older)

    def test_result_records_attempt_and_only_relative_artifact(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            artifact = root / "adapter"
            artifact.mkdir()
            write_result(root, artifact, attempt=2)
            result = json.loads((root / "result.json").read_text())
            self.assertEqual(result["artifact"], "adapter")
            self.assertEqual(result["attempt"], 2)
            with self.assertRaises(ValueError):
                write_result(root, root.parent, attempt=2)

    def test_job_validation_rejects_unknown_recipe(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "job.json"
            path.write_text('{"recipe":"unknown","dataset":{"rows":[]}}')
            with self.assertRaisesRegex(ValueError, "recipe"):
                load_job(path)

    def test_grpo_prompt_keeps_reference_separate(self):
        messages = [{"role": "user", "content": "Question"}]
        formatted = format_online(
            {
                "messages": messages + [{"role": "assistant", "content": "4"}],
                "answer": "4",
            },
            "grpo",
        )
        self.assertEqual(formatted, {"prompt": messages, "answer": "4"})

    def test_grpo_reward_accepts_last_boxed_answer(self):
        self.assertEqual(
            exact_reward(
                [
                    [
                        {
                            "role": "assistant",
                            "content": r"\boxed{3} revised to \boxed{4}",
                        }
                    ],
                    [{"role": "assistant", "content": r"\boxed{5}"}],
                ],
                ["4", "4"],
            ),
            [1.0, 0.0],
        )

    def test_dpo_separates_both_replies_from_the_prompt(self):
        messages = [{"role": "user", "content": "What is two plus two?"}]
        self.assertEqual(
            format_dpo({"messages": messages, "chosen": "4", "rejected": "5"}),
            {
                "prompt": messages,
                "chosen": [{"role": "assistant", "content": "4"}],
                "rejected": [{"role": "assistant", "content": "5"}],
            },
        )

    def test_dpo_rejects_identical_answers(self):
        with self.assertRaisesRegex(ValueError, "distinct"):
            format_dpo(
                {
                    "messages": [{"role": "user", "content": "Question"}],
                    "chosen": "4",
                    "rejected": " 4 ",
                }
            )


if __name__ == "__main__":
    unittest.main()
