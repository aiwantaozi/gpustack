import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from train import (
    build_trainer,
    checkpoint_complete,
    exact_reward,
    format_dpo,
    format_online,
    format_row,
    format_sft,
    input_key,
    last_checkpoint,
    load_job,
    write_result,
)


class TrainingContractTests(unittest.TestCase):
    def test_opd_options_are_passed_to_the_distillation_trainer(self):
        job = {
            "recipe": "opd",
            "model_id": "owner/student",
            "teacher_model_id": "owner/teacher",
            "max_steps": 5,
            "dataset": {"rows": [{"messages": [{"role": "user", "content": "2 + 2"}]}]},
            "opd_options": {
                "learning_rate": 0.0001,
                "per_device_train_batch_size": 2,
                "gradient_accumulation_steps": 3,
                "lora_rank": 4,
                "lora_alpha": 8,
                "max_completion_length": 48,
                "temperature": 0.8,
                "top_p": 0.9,
                "beta": 0.3,
            },
        }
        tokenizer = SimpleNamespace(
            pad_token="<pad>",
            eos_token_id=2,
            bos_token_id=1,
            get_vocab=lambda: {"x": 0},
        )
        options = Mock()
        lora = Mock()
        teacher = Mock(config=SimpleNamespace())
        modules = {
            "torch": SimpleNamespace(cuda=Mock(), bfloat16="bf16", float32="fp32"),
            "datasets": SimpleNamespace(Dataset=Mock()),
            "peft": SimpleNamespace(LoraConfig=lora),
            "transformers": SimpleNamespace(
                AutoModelForCausalLM=Mock(
                    from_pretrained=Mock(
                        side_effect=[Mock(config=SimpleNamespace()), teacher]
                    )
                ),
                AutoTokenizer=Mock(from_pretrained=Mock(return_value=tokenizer)),
            ),
            "trl": SimpleNamespace(
                DistillationConfig=options,
                DistillationTrainer=Mock(
                    return_value=SimpleNamespace(model=SimpleNamespace(peft_config={}))
                ),
                DPOConfig=Mock(),
                DPOTrainer=Mock(),
                GRPOConfig=Mock(),
                GRPOTrainer=Mock(),
                SFTConfig=Mock(),
                SFTTrainer=Mock(),
            ),
        }
        with patch.dict(sys.modules, modules):
            build_trainer(
                job,
                Path("output"),
                {"model_revision": None, "teacher_model_revision": None},
                None,
            )
        for name, value in job["opd_options"].items():
            if name not in {"lora_rank", "lora_alpha"}:
                self.assertEqual(options.call_args.kwargs.get(name), value, name)
        self.assertEqual(lora.call_args.kwargs["r"], 4)
        self.assertEqual(lora.call_args.kwargs["lora_alpha"], 8)
        self.assertEqual(options.call_args.kwargs["per_device_eval_batch_size"], 1)
        teacher.requires_grad_.assert_called_once_with(False)

    def test_opd_checkpoint_identity_tracks_options_and_preserves_legacy_hashes(self):
        legacy = {"recipe": "opd", "id": 42}
        old_key = "ab5609900200f3f9211deb4c69d48f66bf844a0a914c38f0bbb129e7422015cc"
        self.assertEqual(input_key(legacy), old_key)
        self.assertEqual(input_key({**legacy, "opd_options": None}), old_key)
        first = {**legacy, "opd_options": {"lora_rank": 4, "beta": 0.5}}
        second = {**first, "opd_options": {"lora_rank": 8, "beta": 0.5}}
        self.assertNotEqual(input_key(first), old_key)
        self.assertNotEqual(input_key(first), input_key(second))
        self.assertEqual(input_key(first), input_key({**first, "attempt": 2}))

    def test_agentic_separates_hidden_facts_and_reference_from_the_prompt(self):
        row = {
            "messages": [{"role": "user", "content": "Look up the code."}],
            "facts": {"code": "B729", "day": "Thursday"},
            "answer": "B729",
        }
        data = format_row(row, "agentic-grpo")
        self.assertEqual(data["prompt"], row["messages"])
        self.assertEqual(json.loads(data["facts_json"]), row["facts"])
        self.assertEqual(data["answer"], row["answer"])
        with self.assertRaisesRegex(ValueError, "facts"):
            format_row({**row, "facts": {"code": 729}}, "agentic-grpo")

    def test_agentic_rollouts_score_grounded_answers_and_reset_independently(self):
        from agentic_rl import ToolUseGame, TrajectoryWriter, grounded_reward

        with tempfile.TemporaryDirectory() as folder:
            trace_path = Path(folder) / "trajectories.jsonl"
            writer = TrajectoryWriter(trace_path, attempt=2)
            first, second = ToolUseGame(writer), ToolUseGame(writer)
            for game in (first, second):
                game.reset(facts_json='{"code":"B729"}', task_id="train:0")
            self.assertEqual(json.loads(first.list_fact_keys()), ["code"])
            self.assertEqual(first.lookup("code"), "B729")
            self.assertEqual(second.lookup("absent"), "Key not found.")
            answers = [[{"role": "assistant", "content": "B729"}]] * 2
            self.assertEqual(
                grounded_reward(
                    completions=answers,
                    answer=["B729"] * 2,
                    environments=[first, second],
                    trainer_state=SimpleNamespace(global_step=3),
                ),
                [1.0, 0.0],
            )
            first.reset(facts_json='{"code":"other"}', task_id="train:1")
            self.assertEqual(
                grounded_reward(
                    completions=answers[:1],
                    answer=["B729"],
                    environments=[first],
                    trainer_state=SimpleNamespace(global_step=4),
                ),
                [0.0],
            )
            traces = [json.loads(line) for line in trace_path.read_text().splitlines()]
            self.assertEqual([item["sequence"] for item in traces], list(range(1, 10)))
            self.assertEqual(len({item["rollout_id"] for item in traces}), 3)
            self.assertEqual({item["attempt"] for item in traces}, {2})
            self.assertEqual(traces[-1]["detail"]["grounded_lookup"], False)

    def test_trajectory_limit_and_sequence_survive_writer_restart(self):
        from agentic_rl import TrajectoryWriter

        with tempfile.TemporaryDirectory() as folder:
            trace_path = Path(folder) / "trajectories.jsonl"
            writer = TrajectoryWriter(trace_path, attempt=1)
            for _ in range(511):
                writer.record("rollout", "test", detail={"result": "x" * 5000})
            writer = TrajectoryWriter(trace_path, attempt=1)
            writer.record("rollout", "test", detail={"result": "last"})
            writer.record("rollout", "test", detail={"result": "ignored"})
            TrajectoryWriter(trace_path, attempt=2).record("rollout", "test", detail={})
            lines = [json.loads(line) for line in trace_path.read_text().splitlines()]
            self.assertEqual(len(lines), 513)
            self.assertEqual(len(lines[0]["detail"]["result"]), 4096)
            self.assertEqual(lines[-2]["sequence"], 512)
            self.assertEqual(lines[-1]["sequence"], 1)

    def test_trajectory_previews_fit_transport_for_multibyte_and_escaped_data(self):
        from agentic_rl import TrajectoryWriter

        with tempfile.TemporaryDirectory() as folder:
            trace_path = Path(folder) / "trajectories.jsonl"
            writer = TrajectoryWriter(trace_path, attempt=1)
            for content in ("训练🧪" * 1700, "\x00" * 4096):
                writer.record("rollout", "tool_result", {"result": content})
            for line in trace_path.read_bytes().splitlines(keepends=True):
                self.assertLessEqual(len(line), 8192)
                self.assertTrue(json.loads(line)["detail"]["result"])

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
