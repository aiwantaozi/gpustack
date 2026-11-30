# Post-training job image

Build the image locally on the training Worker.

```sh
docker build -t gpustack/post-training:dev pack/training
```

The image runs a Transformers/TRL training process with PEFT LoRA on a CUDA GPU. The Worker passes the read-only job spec and a writable directory dedicated to that job:

```sh
docker run --rm --gpus '"device=0"' \
  -v "$PWD/input:/input:ro" -v "$PWD/output:/output" \
  gpustack/post-training:dev /input/job.json /output
```

For example, the input JSON can contain:

```json
{
  "id": 1,
  "attempt": 1,
  "recipe": "sft-lora",
  "model_id": "Qwen/Qwen2.5-0.5B-Instruct",
  "max_steps": 2,
  "dataset": {
    "rows": [
      {"messages": [{"role": "user", "content": "What is 2 + 2?"}, {"role": "assistant", "content": "4"}]}
    ]
  }
}
```

Set `model_revision` to the full commit hash to pin a Hugging Face model. The image loads model weights from safetensors and uses built-in model classes. For an offline run, mount a local model directory into `/models` and set `model_id` to its absolute container path. Operators can bind a Hugging Face cache via `HF_HOME`.

| Recipe | Training input |
| --- | --- |
| `sft-lora` | Message sequence ending with the assistant answer. The loss is computed over the final answer. |
| `dpo` | Prompt messages ending with the user turn, plus separate and distinct `chosen` and `rejected` answer strings. |
| `grpo` | Prompt messages and a separate string `answer`. The trainer samples four replies and scores exact matches, including the final boxed answer if present. |
| `opd` | Prompt messages and a job-level `teacher_model_id`. Teacher and student must share the same token ID mapping. The teacher is frozen and scores the student's sampled answers. |

`validation_rows` optionally supplies a separate validation set. The downstream task evaluator can consume `evaluation_rows`.

The process appends metric points to `metrics.jsonl`, with `step`, `attempt`, `name` and `value`. Checkpoints under `checkpoints` include optimizer, scheduler, RNG and trainer state. A `.complete` marker identifies a checkpoint eligible for continuation. Each job owns one writable output directory. Rerunning the same job continues from the latest complete checkpoint, and a new attempt must have one available. On SIGTERM, the trainer requests a checkpoint at the next completed update. A successful process commits a PEFT adapter in a new job-relative directory and atomically writes `result.json` with its path.

Run contract tests from this directory with `python -m unittest discover -v`. Set `GPUSTACK_TRAINING_CPU=1` only for small CPU probes.

## Offline adapter comparison

Use the base snapshot referenced in the adapter configuration and matching prompt and label JSONL files. The evaluator checks case IDs, reloads the exported ZIP with PEFT, and compares greedy decoding for the same held-out cases. Its report includes paired responses, JSON format validity, category accuracy, and the change in next-token logits on the first case.

```sh
python evaluate.py /models/base adapter.zip banking77-eval-prompts.jsonl banking77-eval.jsonl comparison.json
```
