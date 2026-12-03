import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from train import (
    TrainingInputError,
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
    load_opd_models,
    main,
    model_reference,
    resolve_model_source,
    run_training,
    training_callback,
    validate_model_selection,
    write_result,
)

_GPU_UUID = "a1b2c3d4-1234-5678-9abc-aabbccddeeff"
_ASSIGNED_GPU = {
    "index": 3,
    "uuid": f"GPU-{_GPU_UUID.upper()}",
    "name": "Fixture GPU",
    "memory_bytes": 24 * 1024**3,
}


class TrainingContractTests(unittest.TestCase):
    def test_probe_separately_times_startup_optimizer_updates_and_adapter_save(self):
        cuda = Mock()
        cuda.is_initialized.return_value = True
        cuda.max_memory_allocated.return_value = 0
        cuda.max_memory_reserved.return_value = 0
        state = SimpleNamespace(is_world_process_zero=True, global_step=0)

        def trainer(job, output, refs, callback):
            def train(**kwargs):
                for index in (1, 2):
                    callback.on_step_begin(None, state, None)
                    state.global_step = index
                    callback.on_step_end(None, state, SimpleNamespace())

            def save(artifact):
                (Path(artifact) / "adapter_model.safetensors").touch()

            return SimpleNamespace(train=train, save_model=save, state=state)

        with (
            tempfile.TemporaryDirectory() as directory,
            patch.dict(
                sys.modules,
                {
                    "transformers": SimpleNamespace(TrainerCallback=object),
                    "torch": SimpleNamespace(cuda=cuda),
                },
            ),
            patch.dict("os.environ", {"GPUSTACK_TRAINING_PROBE_TIMING": "1"}),
            patch("train.build_trainer", side_effect=trainer),
            patch("train.signal.signal"),
            patch("time.monotonic", side_effect=[100, 103, 105, 111, 112, 120, 124]),
        ):
            output = Path(directory)
            self.assertEqual(
                run_training({"model_id": "example/model", "attempt": 1}, output), 0
            )
            self.assertEqual(
                [
                    (row["step"], row["name"], row["value"])
                    for row in map(
                        json.loads, (output / "metrics.jsonl").read_text().splitlines()
                    )
                ],
                [
                    (1, "timing/startup_before_first_optimizer_step_seconds", 3),
                    (1, "timing/optimizer_step_seconds", 2),
                    (2, "timing/optimizer_step_seconds", 1),
                    (2, "timing/final_adapter_save_seconds", 4),
                ],
            )
        self.assertEqual(cuda.synchronize.call_count, 6)

    def test_cuda_metrics_include_train_eval_and_artifact_save_peaks(self):
        gib = 2**30
        cuda = Mock()
        cuda.is_initialized.return_value = True
        cuda.max_memory_allocated.return_value = 2 * gib
        cuda.max_memory_reserved.return_value = 3 * gib
        state = SimpleNamespace(is_world_process_zero=True, global_step=1)

        def trainer(job, output, refs, callback):
            def train(**kwargs):
                callback.on_log(None, state, None, {"loss": 1.0})
                cuda.max_memory_allocated.return_value = 4 * gib
                cuda.max_memory_reserved.return_value = 5 * gib
                callback.on_log(None, state, None, {"eval_loss": 0.5})

            def save(artifact):
                cuda.max_memory_reserved.return_value = 6 * gib
                (Path(artifact) / "adapter_model.safetensors").touch()

            refs["model_revision"] = "a" * 40
            return SimpleNamespace(
                train=train,
                save_model=save,
                state=state,
                args=SimpleNamespace(bf16=True),
            )

        with (
            tempfile.TemporaryDirectory() as directory,
            patch.dict(
                sys.modules,
                {
                    "transformers": SimpleNamespace(TrainerCallback=object),
                    "torch": SimpleNamespace(cuda=cuda),
                },
            ),
            patch.dict(
                "os.environ",
                {"GPUSTACK_TRAINING_CPU": "0", "GPUSTACK_TRAINING_PROBE_TIMING": "0"},
            ),
            patch("train.build_trainer", side_effect=trainer),
            patch("train.signal.signal"),
        ):
            output = Path(directory)
            run_training(
                {
                    "model_id": "example/model",
                    "attempt": 1,
                    "assigned_gpu": _ASSIGNED_GPU,
                    "calibration_device_signature": "b" * 64,
                },
                output,
            )
            result = json.loads((output / "result.json").read_text())
            self.assertEqual(
                result["calibration_runtime"],
                {
                    "precision": "bf16",
                    "signature": "b" * 64,
                    "model_revision": "a" * 40,
                    "teacher_model_revision": None,
                },
            )
            rows = [
                json.loads(line)
                for line in (output / "metrics.jsonl").read_text().splitlines()
            ]
        self.assertEqual(
            [(row["name"], row["value"]) for row in rows],
            [
                ("train/loss", 1),
                ("resource/cuda_peak_allocated_gib", 2),
                ("resource/cuda_peak_reserved_gib", 3),
                ("eval/loss", 0.5),
                ("resource/cuda_peak_allocated_gib", 4),
                ("resource/cuda_peak_reserved_gib", 5),
                ("resource/cuda_peak_reserved_gib", 6),
            ],
        )
        self.assertTrue(all(row["attempt"] == 1 and row["step"] == 1 for row in rows))
        cuda.reset_peak_memory_stats.assert_not_called()
        cuda.synchronize.assert_not_called()

    def test_cuda_diagnostics_preserve_failures_and_skip_cpu(self):
        cuda = Mock()
        cuda.is_initialized.side_effect = RuntimeError("No allocator")
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.dict(
                sys.modules,
                {
                    "transformers": SimpleNamespace(TrainerCallback=object),
                    "torch": SimpleNamespace(cuda=cuda),
                },
            ),
            patch("train.build_trainer", side_effect=ValueError("Original failure")),
            patch("train.signal.signal"),
            patch.dict("os.environ", {"GPUSTACK_TRAINING_CPU": "0"}),
        ):
            output = Path(directory)
            with self.assertRaisesRegex(ValueError, "Original failure"):
                run_training({"model_id": "example/model", "attempt": 1}, output)
            cuda.is_initialized.assert_called_once()
            cuda.reset_mock()
            with patch.dict("os.environ", {"GPUSTACK_TRAINING_CPU": "1"}):
                training_callback(output, 2).record_cuda_peaks()
            cuda.is_initialized.assert_not_called()
            self.assertFalse((output / "metrics.jsonl").exists())

    def test_gpu_verification_flag_requires_the_assignment_before_training(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "output"
            with (
                patch.object(
                    sys,
                    "argv",
                    ["train.py", "--verify-gpu-assignment", "job.json", str(output)],
                ),
                patch("train.load_job", return_value={}),
                patch("train.run_training") as run,
            ):
                with self.assertRaisesRegex(
                    TrainingInputError, "requires a GPU assignment"
                ):
                    main()
            run.assert_not_called()
            self.assertIn("GPU assignment", (output / "training-error.txt").read_text())

    def test_gpu_preflight_rejects_invalid_runtime_before_model_loading(self):
        job = {"assigned_gpu": _ASSIGNED_GPU, "min_gpu_memory_gib": 24}
        cases = [
            ({"is_available": False}, {}, "CUDA is unavailable"),
            ({"device_count": 2}, {}, "exactly one CUDA device"),
            ({"uuid": "other-device"}, {}, "does not match the assigned GPU"),
            ({"total_memory": 24 * 1024**3 - 1}, {}, "requires at least 24 GiB"),
            ({}, {"min_gpu_memory_gib": True}, "positive integer"),
            ({}, {"assigned_gpu": None}, "requires an assigned GPU"),
        ]
        for cuda_changes, job_changes, message in cases:
            with self.subTest(message=message):
                cuda = Mock()
                cuda.is_available.return_value = cuda_changes.get("is_available", True)
                cuda.device_count.return_value = cuda_changes.get("device_count", 1)
                cuda.get_device_properties.return_value = SimpleNamespace(
                    uuid=cuda_changes.get("uuid", _GPU_UUID),
                    total_memory=cuda_changes.get("total_memory", 24 * 1024**3),
                )
                with (
                    patch.dict(sys.modules, {"torch": SimpleNamespace(cuda=cuda)}),
                    patch.dict("os.environ", {"GPUSTACK_TRAINING_CPU": "0"}),
                    patch("train.load_training_model") as load,
                    self.assertRaisesRegex(TrainingInputError, message),
                ):
                    build_trainer(job | job_changes, Path("output"), {}, None)
                load.assert_not_called()

    def test_opd_rejects_mismatched_tokenizers_before_loading_weights(self):
        student = SimpleNamespace(
            get_vocab=lambda: {"a": 0}, eos_token_id=1, bos_token_id=2
        )
        teacher = SimpleNamespace(
            get_vocab=lambda: {"b": 0}, eos_token_id=1, bos_token_id=2
        )
        weights = Mock()
        modules = {
            "transformers": SimpleNamespace(
                AutoConfig=Mock(from_pretrained=Mock(return_value=SimpleNamespace())),
                AutoTokenizer=Mock(
                    from_pretrained=Mock(side_effect=[student, teacher])
                ),
                AutoModelForCausalLM=Mock(from_pretrained=weights),
            )
        }
        with patch.dict(sys.modules, modules):
            with self.assertRaisesRegex(ValueError, "identical token IDs"):
                load_opd_models(
                    {"model_id": "owner/student", "teacher_model_id": "owner/teacher"},
                    Path("output"),
                    {"model_revision": None, "teacher_model_revision": None},
                    "bf16",
                )
        weights.assert_not_called()

    def test_explicit_source_rules_and_checkpoint_identity(self):
        self.assertEqual(model_reference("Qwen/example", "modelscope"), "Qwen/example")
        for value in ("https://example.com/a/b", "foo/..", "../repo", "/mnt/model"):
            with self.assertRaises(ValueError):
                model_reference(value, "modelscope")
        with tempfile.TemporaryDirectory() as directory:
            mounted = Path(directory) / "model"
            mounted.mkdir()
            with patch.dict("os.environ", {"GPUSTACK_TRAINING_MODEL_ROOT": directory}):
                self.assertEqual(
                    model_reference(str(mounted), "local_path"), str(mounted.resolve())
                )
                local_job = {"model_id": f"{mounted}/", "model_source": "local_path"}
                validate_model_selection(local_job, "model")
                self.assertEqual(local_job["model_id"], f"{mounted}/")
                self.assertEqual(
                    resolve_model_source(local_job, Path(directory), "model"),
                    str(mounted.resolve()),
                )
                for value in ("Qwen/example", "/etc"):
                    with self.assertRaises(ValueError):
                        model_reference(value, "local_path")
        job = {"recipe": "opd", "model_id": "Qwen/example"}
        self.assertNotEqual(
            input_key(job), input_key({**job, "model_source": "modelscope"})
        )
        self.assertEqual(input_key(job), input_key({**job, "model_source": None}))

    def test_modelscope_download_is_frozen_for_resume(self):
        job = {"model_id": "Qwen/example", "model_source": "modelscope", "attempt": 1}

        def download(*, local_dir, **kwargs):
            folder = Path(local_dir)
            folder.mkdir(parents=True, exist_ok=True)
            (folder / "config.json").write_text("{}")
            (folder / "model.safetensors").touch()
            return str(folder)

        snapshot = Mock(side_effect=download)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with patch.dict(
                sys.modules, {"modelscope": SimpleNamespace(snapshot_download=snapshot)}
            ):
                initial = resolve_model_source(job, root, "model")
                resumed = resolve_model_source({**job, "attempt": 2}, root, "model")
                self.assertEqual(initial, resumed)
                self.assertEqual(snapshot.call_count, 1)
                self.assertEqual(snapshot.call_args.kwargs["model_id"], "Qwen/example")
                self.assertNotIn("*.py", snapshot.call_args.kwargs["allow_patterns"])
                with self.assertRaisesRegex(ValueError, "snapshot"):
                    resolve_model_source(
                        {**job, "attempt": 2}, root / "missing", "model"
                    )

    def test_dpo_parameters_reach_trainer_and_checkpoint_identity(self):
        parameters = {
            "learning_rate": 0.00015,
            "per_device_train_batch_size": 2,
            "gradient_accumulation_steps": 3,
            "lora_rank": 4,
            "lora_alpha": 8,
            "max_length": 768,
            "beta": 0.25,
        }
        row = {
            "messages": [{"role": "user", "content": "What is 2 + 2?"}],
            "chosen": "4",
            "rejected": "6",
        }
        job = {
            "recipe": "dpo",
            "model_id": "owner/student",
            "max_steps": 5,
            "dataset": {"rows": [row]},
            "dpo_options": parameters,
            "assigned_gpu": _ASSIGNED_GPU,
            "min_gpu_memory_gib": 24,
        }
        options, lora = Mock(), Mock()
        cuda = Mock()
        cuda.is_available.return_value = True
        cuda.device_count.return_value = 1
        cuda.get_device_properties.return_value = SimpleNamespace(
            uuid=_GPU_UUID, total_memory=24 * 1024**3
        )
        modules = {
            "torch": SimpleNamespace(cuda=cuda, bfloat16="bf16", float32="fp32"),
            "datasets": SimpleNamespace(Dataset=Mock()),
            "peft": SimpleNamespace(LoraConfig=lora),
            "transformers": SimpleNamespace(
                AutoModelForCausalLM=Mock(),
                AutoTokenizer=Mock(),
            ),
            "trl": SimpleNamespace(
                DistillationConfig=Mock(),
                DistillationTrainer=Mock(),
                DPOConfig=options,
                DPOTrainer=Mock(
                    return_value=SimpleNamespace(model=SimpleNamespace(peft_config={}))
                ),
                GRPOConfig=Mock(),
                GRPOTrainer=Mock(),
                SFTConfig=Mock(),
                SFTTrainer=Mock(),
            ),
        }
        with (
            patch.dict(sys.modules, modules),
            patch.dict("os.environ", {"GPUSTACK_TRAINING_CPU": "0"}),
            patch("train.validate_dpo_targets"),
        ):
            build_trainer(job, Path("output"), {"model_revision": None}, None)
        cuda.get_device_properties.assert_called_once_with(0)
        for name in parameters.keys() - {"lora_rank", "lora_alpha"}:
            self.assertEqual(options.call_args.kwargs.get(name), parameters[name])
        self.assertEqual(lora.call_args.kwargs["r"], 4)
        self.assertEqual(lora.call_args.kwargs["lora_alpha"], 8)
        self.assertNotEqual(input_key(job), input_key({**job, "dpo_options": None}))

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
                AutoConfig=Mock(from_pretrained=Mock(return_value=SimpleNamespace())),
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
