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
| `agentic-grpo` | Prompt messages, a string `answer`, and a `facts` map with 1–32 string entries. The answer must match a fact value. Each of the four samples gets an independent copy of the same data. |
| `opd` | Prompt messages and a job-level `teacher_model_id`. Teacher and student must share the same token ID mapping. The teacher is frozen and scores the student's sampled answers. |

`validation_rows` optionally supplies a separate validation set. The downstream task evaluator can consume `evaluation_rows`.

For `agentic-grpo`, the model needs a tool-calling chat template and response parser. The environment exposes `list_fact_keys()` and `lookup(key)`. An exact final answer earns `1.0` after a lookup returns the reference value. A grounded lookup alone earns `0.25`. TRL runs up to four tool-call rounds and excludes tool observations from the loss. `trajectories.jsonl` stores the rollout start, tool results and final score, up to 512 events per attempt. Previews can be clipped to fit the Worker transport.

The process appends metric points to `metrics.jsonl`, with `step`, `attempt`, `name` and `value`. Checkpoints under `checkpoints` include optimizer, scheduler, RNG and trainer state. A `.complete` marker identifies a checkpoint eligible for continuation. Each job owns one writable output directory. Rerunning the same job continues from the latest complete checkpoint, and a new attempt must have one available. On SIGTERM, the trainer requests a checkpoint at the next completed update. A successful process commits a PEFT adapter in a new job-relative directory and atomically writes `result.json` with its path.

Run contract tests from this directory with `python -m unittest discover -v`. Set `GPUSTACK_TRAINING_CPU=1` only for small CPU probes.

## GPU capacity requests

A GPUStack training job can request `min_gpu_memory_gib` on a dedicated Docker
Worker. Update the Worker and rebuild the image configured by
`GPUSTACK_POST_TRAINING_IMAGE` before enabling the request. The server matches
against the reported total bytes of a single CUDA device. One GiB is
1,073,741,824 bytes. A request of 24 GiB requires at least that much reported
capacity, regardless of the product's advertised size.

The server records the selected device for the attempt, and the runner checks
the visible device UUID and CUDA capacity before loading model weights. The
request is a device selection constraint. Actual training memory depends on
the recipe, model, batch, sequence length, and other activity on the device.
Jobs that omit the request use the default single-GPU selection.

## SFT and DPO tokenizer preview

Pass `--tokenizer-preview /input/job.json /output` to the image to inspect samples using the same chat template and TRL preprocessing as training. Run this mode without requesting a GPU. It loads only the tokenizer from a mounted local model or a Hugging Face repository pinned with `model_revision`.

Use the usual model and dataset fields with at most 10 rows across `rows` and `validation_rows` and a 1 MiB JSON limit. `tokenizer-preview.json` contains counts before and after truncation, the tokens that contribute to loss, and row-specific input errors. DPO reports chosen and rejected sequences independently. Row numbers start at 1 within the submitted split. An input or tokenizer error prevents report creation and is written to `training-error.txt`.

## Offline adapter comparison

Use the base snapshot referenced in the adapter configuration and matching prompt and label JSONL files. The evaluator checks case IDs, reloads the exported ZIP with PEFT, and compares greedy decoding for the same held-out cases. Its report includes paired responses, JSON format validity, category accuracy, and the change in next-token logits on the first case.

```sh
python evaluate.py /models/base adapter.zip banking77-eval-prompts.jsonl banking77-eval.jsonl comparison.json
```

For the GPUStack Worker flow, configure `GPUSTACK_POST_TRAINING_TOKENIZER_PREVIEW=1`
on the server and on each Worker with the preview-enabled runner image and the
mounted model directory. An inference Worker can opt in to CPU previews with
`post-training-tokenizer-preview=enabled`. Dedicated training Workers with
`post-training=enabled` can also claim previews.
