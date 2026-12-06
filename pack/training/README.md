# Post-training job image

The image trains LoRA adapters with [ms-swift 4.6.1](https://github.com/modelscope/ms-swift/blob/v4.6.1) (tag `v4.6.1`,
commit `58808cc`). `train.py` is a thin runner around it: it validates the
job, checks the container's GPUs, downloads pinned safetensors models,
converts the dataset rows to ms-swift JSONL, renders a whitelisted
`swift sft|rlhf` command line, runs it on `NPROC_PER_NODE` processes and turns
the outcome into the Worker's output contract. GPUStack-specific behavior
(metrics, checkpoint markers, graceful stop, rewards and the fact-lookup
environment) lives in an ms-swift plugin (`swift_plugin.py` →
`runner_plugin.py`) loaded with `--external_plugins` on every rank.

## Build

```sh
docker build -t gpustack/post-training:dev pack/training
```

The build downloads wheels only and compiles nothing: the three sdists in the
lock (`deepspeed`, `oss2`, `transformers-stream-generator`) are pure Python,
DeepSpeed is installed with `DS_BUILD_OPS=0`, and `crcmod` uses its pure
Python fallback because `gcc` is installed only afterwards (Triton needs it at
run time to build its CUDA launcher).

### vLLM image

GRPO and agentic GRPO can generate rollouts with vLLM instead of Transformers.
vLLM ships in a separate variant of the image:

```sh
docker build -f pack/training/Dockerfile.vllm \
  -t gpustack/post-training:ms-swift-4.6.1-vllm pack/training
```

| | Default image (`Dockerfile`) | vLLM image (`Dockerfile.vllm`) |
| --- | --- | --- |
| Lock | `requirements-lock.txt` | `requirements-vllm-lock.txt` |
| torch | 2.11.0+cu128 (CUDA 12.8) | 2.11.0 from PyPI (CUDA 13.0) |
| vLLM | not installed | 0.26.0 |
| NVIDIA driver | CUDA 12.8 capable (>= 570) | CUDA 13.0 capable (>= 580) |
| `use_vllm=true` | `input` error before launch | GRPO/agentic GRPO generate with vLLM colocate |
| Size | 8.3 GB | 9.2 GB |

Every other package (ms-swift, transformers, trl, peft, deepspeed, …) has the
same version in both locks, and both images run the same runner code. The
runner allows `use_vllm` exactly when `importlib.util.find_spec("vllm")` finds
the package, so the decision follows what the image contains and needs no
separate flag that could disagree with it.

With `use_vllm=true` the runner renders `--use_vllm true --vllm_mode colocate
--vllm_gpu_memory_utilization <value>`
([`args_mixin.py#L37`](https://github.com/modelscope/ms-swift/blob/v4.6.1/swift/rlhf_trainers/args_mixin.py#L37),
[`#L169-L170`](https://github.com/modelscope/ms-swift/blob/v4.6.1/swift/rlhf_trainers/args_mixin.py#L169-L170); `vllm_mode`
is required once `use_vllm` is true,
[`rlhf_args.py#L444-L448`](https://github.com/modelscope/ms-swift/blob/v4.6.1/swift/arguments/rlhf_args.py#L444-L448)). Each
rank then runs its own in-process vLLM engine on its GPU. The other engine
arguments keep ms-swift's defaults on purpose:

- `vllm_max_model_len` stays unset
  ([`args_mixin.py#L42`](https://github.com/modelscope/ms-swift/blob/v4.6.1/swift/rlhf_trainers/args_mixin.py#L42)), so vLLM
  uses the model's context length. Agentic GRPO limits each turn separately,
  so a trajectory's context can exceed `max_length + max_completion_length`,
  and ms-swift raises when an input leaves no room to generate
  ([`infer_engine.py#L245-L250`](https://github.com/modelscope/ms-swift/blob/v4.6.1/swift/infer_engine/infer_engine.py#L245-L250)).
- `sleep_level` stays 0
  ([`args_mixin.py#L188`](https://github.com/modelscope/ms-swift/blob/v4.6.1/swift/rlhf_trainers/args_mixin.py#L188)): vLLM's
  weights and KV cache stay on the GPU during the optimizer step, which
  `vllm_gpu_memory_utilization` accounts for.
- `vllm_enable_lora` stays false
  ([`#L174`](https://github.com/modelscope/ms-swift/blob/v4.6.1/swift/rlhf_trainers/args_mixin.py#L174)): the merged
  weights are synced to vLLM after each optimizer step.
- OPD keeps `--use_vllm false`.

On an RTX 5090 D (32 GB) with Qwen2.5-0.5B-Instruct, LoRA, 5 steps,
`num_generations` 4 and `vllm_gpu_memory_utilization` 0.3:

| Run | Mean step time (steps 2–5) | Peak device memory | Wall time |
| --- | --- | --- | --- |
| GRPO, Transformers | 1.43 s | 3.0 GB | 18 s |
| GRPO, vLLM | 0.69 s | 12.4 GB | 116 s (43 s with a warm CUDA cache) |
| Agentic GRPO (3 turns), Transformers | 1.39 s | 2.7 GB | 20 s |
| Agentic GRPO (3 turns), vLLM | 0.72 s | 12.4 GB | 116 s |

vLLM halves the step time, holds its share of the device for the whole run,
and starts slowly: the engine compiles the model and captures CUDA graphs,
and about 47 s of that is the driver compiling PTX into its cache under
`$HOME/.nv`, which lives in the per-attempt scratch directory and is rebuilt
on every attempt. It pays off for long runs and long completions, not for
short smoke tests.

To enable vLLM rollouts:

1. Build or pull the vLLM image and set `GPUSTACK_POST_TRAINING_IMAGE` to it
   on every training Worker that should run such jobs. The Worker's driver
   must support CUDA 13.0.
2. Set `GPUSTACK_POST_TRAINING_VLLM_ROLLOUT=true` on the Server. Until then
   the Server rejects jobs with `use_vllm=true`. The flag is cluster-wide: a
   job with `use_vllm=true` that lands on a Worker running the default image
   fails with an `input` error, so either run the vLLM image on every training
   Worker or keep such jobs off the others.

## Run

The Worker passes the read-only job spec and a writable directory dedicated to
the job:

```sh
docker run --rm --gpus '"device=0,1"' --shm-size 16g -e NPROC_PER_NODE=2 \
  -v "$PWD/input:/input:ro" -v "$PWD/output:/output" \
  gpustack/post-training:dev [--verify-gpu-assignment] /input/job.json /output
```

```json
{
  "id": 1,
  "attempt": 1,
  "recipe": "sft-lora",
  "model_id": "Qwen/Qwen2.5-0.5B-Instruct",
  "max_steps": 2,
  "gpu_count": 2,
  "assigned_gpus": [{"index": 0, "uuid": "GPU-…"}, {"index": 1, "uuid": "GPU-…"}],
  "training_options": {"distributed": "zero2", "max_length": 2048},
  "dataset": {
    "rows": [
      {"messages": [{"role": "user", "content": "What is 2 + 2?"}, {"role": "assistant", "content": "4"}]}
    ]
  }
}
```

The runner launches as many ranks as there are assigned GPUs (`gpu_count`
when `assigned_gpus` is empty; then a multi-GPU job must see exactly that many
devices and a single-GPU job uses the first visible one). It fails with a
`device` error unless the visible CUDA devices match the assignment by count
and UUID and each meets `min_gpu_memory_gib`. `--verify-gpu-assignment`
additionally requires a non-empty assignment.

Set `model_revision` to a full commit hash to pin a Hugging Face model; the
first attempt otherwise resolves the branch head and records it in
`input-manifest.json` so that every retry loads the same commit. ModelScope
models are snapshotted once into `output/model-snapshots/`. A local model is
an absolute directory under `GPUSTACK_TRAINING_MODEL_ROOT` (`/models`).
Downloads fetch only `*.safetensors`, JSON configs and tokenizer files; never
repository Python code or pickle weights.

## Recipes

| Recipe | Dataset row | ms-swift |
| --- | --- | --- |
| `sft-lora` | `messages` ending with the assistant answer | `swift sft --loss_scale last_round --truncation_strategy right`: loss on the final answer |
| `dpo` | prompt `messages` ending with the user turn, distinct `chosen` and `rejected` | `swift rlhf --rlhf_type dpo`; row → `messages` + chosen reply, `rejected_response` |
| `grpo` | prompt `messages` and `answer` | `swift rlhf --rlhf_type grpo --reward_funcs gpustack_exact`; `answer` → `solution` column |
| `agentic-grpo` | prompt `messages`, `answer` and `facts` (1–32 strings, one equal to the answer) | GRPO with `--multi_turn_scheduler gpustack_fact_lookup --max_turns N --reward_funcs gpustack_grounded`; `tools` column carries the tool schemas |
| `opd` | prompt `messages` (plus the reply when `lmbda < 1`) and a job-level `teacher_model_id` | `swift rlhf --rlhf_type gkd --teacher_model <dir>`; frozen in-process teacher |

`validation_rows` becomes `--val_dataset` with evaluation every `eval_steps`
(default `save_steps`).

`gpustack_exact` scores 1.0 when the reply, or its last `\boxed{}`, equals
the reference (case and commas ignored). For `agentic-grpo` the model sees
`list_fact_keys()` and `lookup(key)` through its agent template; the
scheduler answers each parsed tool call with a `tool` message, ends the
rollout on a reply without tool calls, a truncated reply or `max_turns`, and
ms-swift's multi-turn default `loss_scale` trains assistant turns only, so
observations are masked. `gpustack_grounded` gives 1.0 for the exact answer
after a lookup returned it, 0.25 for a grounded lookup alone, 0 otherwise.
Rank 0 writes its rollouts to `trajectories.jsonl` (at most 512 events per
attempt). OPD checks before loading weights that student and teacher
tokenizers share vocabulary, BOS and EOS.

### Option mapping

`training_options` is whitelisted per recipe; an unknown key is an `input`
error. Jobs without it use the legacy `dpo_options`/`opd_options` keys that
still apply.

| Option | ms-swift argument | Notes |
| --- | --- | --- |
| `max_steps` (job) / `num_train_epochs` | `--max_steps` / `--num_train_epochs` | exactly one; neither → `--max_steps 5` |
| `learning_rate`, `per_device_train_batch_size`, `gradient_accumulation_steps`, `max_length`, `seed`, `warmup_ratio`, `save_steps`, `eval_steps`, `gradient_checkpointing` | same names | `seed` also sets `--data_seed` |
| `lr_scheduler_type` | `--lr_scheduler_type` | `constant` → `constant_with_warmup` so warmup applies |
| `lora_rank`, `lora_alpha`, `lora_dropout`, `target_modules` | same names, `--tuner_type lora` | |
| `distributed` | `ddp`: none; `zero2`/`zero3`: `--deepspeed zero2|zero3` | |
| `beta`, `loss_type` (DPO) | same names | |
| `num_generations`, `max_completion_length`, `temperature`, `top_p`, `beta` (GRPO) | same names | eval batch = `num_generations`; accumulation is derived only when absent |
| `use_vllm`, `vllm_gpu_memory_utilization` | `--use_vllm`, `--vllm_mode colocate`, same name | vLLM image only (see "vLLM image"); `false` renders `--use_vllm false` and no other vLLM flag |
| `max_turns` (agentic) | `--max_turns` | |
| `lmbda`, `beta`, `temperature`, `max_completion_length` (OPD) | same names, `--use_vllm false` | |

Fixed arguments: `--add_version false` (stable `output/checkpoints` for
resume), `--check_model false` (no ModelScope call at start), `--attn_impl
sdpa`, `--torch_dtype bfloat16` on compute capability 8.0+ else `float32`,
`--save_total_limit 2`, `--save_only_model false`, `--logging_steps 1`,
`--report_to none`, `--dataset_num_proc 1`, `--load_from_cache_file false`.
The executor runs with `HF_HUB_OFFLINE=1` on the local model paths, and its
dataset, Triton and extension caches live in the per-attempt scratch
directory (`TMPDIR`).

## Output contract

| Path | Content |
| --- | --- |
| `metrics.jsonl` | `{"attempt","seq","step","name","value"}` appended by rank 0 only; `seq` restarts at 1 per attempt and strictly increases. Names: `train/loss`, `train/learning_rate`, `train/grad_norm`, `eval/loss`, `train/reward`, `train/rewards/exact_reward/mean`, `train/completions/mean_length`, … plus `resource/cuda_peak_*_gib` and probe `timing/*` |
| `trajectories.jsonl` | agentic rollout events, rank 0 |
| `checkpoints/checkpoint-N/` | ms-swift checkpoint; `.complete` is written by rank 0 after a barrier once the backend's files exist for every rank (`rng_state[_r].pth`, and `optimizer.pt` for DDP or one `global_step*/…optim_states.pt` per rank for ZeRO) |
| `result.json` | `{"attempt","artifact","checkpoint","executor":{"name":"ms-swift","version":"4.6.1"},"model_id","model_revision","step","calibration_runtime"?}`; `artifact` is a new `adapter-<attempt>-*` directory whose `adapter_config.json` names the selected model ID and revision |
| `training-error.json` / `.txt` | `{"category","message"}` with category `oom`, `device`, `model_load`, `input`, `network` or `executor`; the message is at most 500 characters and never contains dataset rows |
| `training.log` | complete runner and executor output, recreated each attempt |
| `input-manifest.json` | job identity and resolved revisions shared by retries |

A new attempt resumes with `--resume_from_checkpoint` from the newest
checkpoint carrying `.complete`; a retry without one, or with a different GPU
count or distributed backend than the checkpoint's marker, is an `input`
error. On SIGTERM the runner creates a stop file; all ranks agree on it at
the next optimizer step, save a checkpoint and exit, and the runner exits with
143. If ms-swift is still running after `GPUSTACK_TRAINING_STOP_GRACE_SECONDS`
(120) the process group gets SIGTERM, then SIGKILL after
`GPUSTACK_TRAINING_KILL_GRACE_SECONDS` (20); the container stop timeout must
exceed their sum.

## Security

- ms-swift defaults to `trust_remote_code=True`
  ([`register.py#L160-L161`](https://github.com/modelscope/ms-swift/blob/v4.6.1/swift/model/register.py#L160-L161)). The
  plugin (and the tokenizer preview) forces every Transformers
  `resolve_trust_remote_code` to False, makes the dynamic-module loaders
  raise, and sets `default_trust_remote_code=False` on ms-swift's loaders;
  `test_safe_loading.py` proves with a real Transformers load that a
  repository's `configuration_*.py` never runs.
- Only safetensors are downloaded; `HF_HUB_DISABLE_TELEMETRY=1`;
  `SWIFT_TRUST_REMOTE_PLUGINS` is cleared so a checkpoint's `args.json`
  cannot import plugins. No WebUI or other service is started.

## Dependencies

`requirements.txt` lists the direct pins; the image installs the fully
resolved `requirements-lock.txt` (command in its header).

| Package | Version | Reason |
| --- | --- | --- |
| Python | 3.12 | ms-swift 4.6.1 and torch 2.11 wheels; matches the GPUStack toolchain |
| torch | 2.11.0+cu128 | CUDA 12.8 wheels include sm_120 (RTX 50xx / Blackwell) kernels |
| ms-swift | 4.6.1 | |
| transformers | 5.22.2 | newest below ms-swift's `<5.23.0` bound |
| trl | 0.29.1 | ms-swift requires `trl>=0.15,<1.0` |
| peft | 0.20.0 | ms-swift requires `<0.21` |
| datasets | 4.8.4 | ms-swift requires `<4.8.5` |
| huggingface-hub | 1.33.0 | `datasets` 4.8.4 requires `<2.0` |
| accelerate 1.16.0, safetensors 0.8.0, tokenizers 0.23.3, modelscope 1.38.0 | | compatible with the above |
| deepspeed | 0.19.7 | ZeRO-2/3; sdist installed without building ops |
| vLLM | not installed (vLLM image: 0.26.0) | the default image keeps torch's CUDA 12.8 build and generates with Transformers; see "vLLM image" |
| flash-attn | not installed | needs a source build; `--attn_impl sdpa` |

The vLLM image (`requirements-vllm.txt`, `requirements-vllm-lock.txt`) keeps
every pin above except torch:

| Package | Version | Reason |
| --- | --- | --- |
| vLLM | 0.26.0 | ms-swift 4.6.1 needs `>=0.5.1` and recommends 0.11.0/0.23.0 ([installation table](https://github.com/modelscope/ms-swift/blob/v4.6.1/docs/source_en/GetStarted/SWIFT-installation.md#L167-L185)); 0.23.0–0.26.0 are the releases that pin `torch==2.11.0`, and 0.26.0 is the newest of them. 0.27–0.32 pin torch 2.13, 0.33 pins torch 2.14 and `transformers<5.21`, and 0.34 requires `huggingface_hub>=2.0`, which `datasets` 4.8.4 forbids |
| torch | 2.11.0 (PyPI, CUDA 13.0) | vLLM's PyPI wheel is built against PyPI's torch 2.11.0, which is the CUDA 13.0 build; it includes sm_120 kernels |
| transformers | 5.22.2 | vLLM 0.26.0 requires `>=5.5.3`; its release was tested with 5.13, so newer combinations are validated only by the GPU runs above |

Resolving the vLLM lock changes a few transitive pins (`numpy` 2.3.5,
`protobuf` 6.33.6, `fastapi` 0.136.3, `setuptools` 80.10.2) and replaces the
CUDA 12 NVIDIA wheels with their CUDA 13 counterparts. trl 0.29.1 warns that
it was tested with vLLM 0.10–0.12; ms-swift drives vLLM through its own engine,
not TRL's.

## Tests

```sh
uv run pytest pack/training
```

The tests need no GPU, network, torch or ms-swift: ms-swift modules,
`torch.cuda`, downloads and the executor process are faked, while the
remote-code guard and the SIGTERM handling run against real Transformers and
real child processes.

## GPU capacity requests

Automatic sizing uses the separately released `gpustack-training-estimator`
package (protocol 1, first release 0.1.0). Install its wheel in the Server's
Python environment. Install the same wheel on training Workers for local
Safetensors inspection. Public Hub inspection uses the package's Hub extra
and the HTTP dependencies included with the Server. For example, from a local
release directory:

```sh
python -m pip install './gpustack_training_estimator-0.1.0-py3-none-any.whl[hub]'
gpustack-training-estimator --version
```

A missing or incompatible tool produces an actionable error for a new
automatic task. Explicit capacity requests continue to use the scheduler
directly. Estimates created by older versions remain readable.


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
When the request is omitted, the server reads the base model configuration
and, for OPD, the teacher configuration. Standard dense Llama, Mistral, Qwen2
and Qwen3 layouts have a single-GPU estimate for each supported recipe. The
server saves the BF16 and FP32 estimates with the job and uses the candidate
device's compute capability to choose a capacity floor. A manual minimum takes
precedence. Older jobs and jobs with unavailable or unsupported metadata use
the default single-GPU selection.

The static model estimates resident weights, LoRA state and the peak of the
training, generation and scoring phases. It assumes memory-efficient attention.
Online jobs can count up to 32 sampled training/validation prompts using a CPU
container and the training tokenizer. It reads mounted local or already
cached, revision-pinned HF tokenizers. The 1,024-token assumption applies
when the measurement is unavailable; partial samples can raise that floor.
Agentic rollouts include a separate allowance for tool context. CUDA workspace and allocator headroom use
heuristic allowances. Job metrics `resource/cuda_peak_allocated_gib` and
`resource/cuda_peak_reserved_gib` report PyTorch allocator high-water marks
from the training process for comparison. A successful first attempt on the
same dataset, options, cluster and owner can inform later estimates. Automatic
upward calibration requires matching immutable HF revisions, runner digest
and hardware/runtime signatures. Other observations are advisory. The saved
estimate records the tool version, inputs used as evidence and phase costs.

## SFT and DPO tokenizer preview

Pass `--tokenizer-preview /input/job.json /output` to inspect samples with the
same ms-swift template, `last_round` loss scale and right truncation that
training uses. Run this mode without a GPU. It loads only the tokenizer from a
mounted local model or a Hugging Face repository pinned with `model_revision`.

Use the usual model and dataset fields with at most 10 rows across `rows` and
`validation_rows` and a 1 MiB JSON limit. The sequence limit is the payload's
top-level `max_length` (64–32768); older payloads fall back to
`dpo_options.max_length` and then 1024. `tokenizer-preview.json` contains
counts before and after truncation, the tokens that contribute to loss, and
row-specific input errors. DPO reports chosen and rejected sequences
independently. Row numbers start at 1 within the submitted split. An input or
tokenizer error prevents report creation and is written to
`training-error.txt`.

`measure_prompts.py` counts online-recipe prompt tokens for capacity
estimates. It must finish within the server's 12-second CPU budget, so it uses
the Transformers chat template (with the fact-lookup tool schemas for
`agentic-grpo`) rather than importing ms-swift.

## Offline adapter comparison

The evaluator checks case IDs, reloads the exported ZIP with PEFT, and compares
greedy decoding for the same held-out cases. Its report includes paired
responses, JSON format validity, category accuracy, and the change in
next-token logits on the first case. The model directory must be the
adapter's base: the same absolute path for a local model, or for a hub model
a Hugging Face cache snapshot (`models--org--name/snapshots/<revision>`) of
the recorded repository and revision. Confirm any other copy with
`--base-model-id`.

```sh
python evaluate.py /models/base adapter.zip banking77-eval-prompts.jsonl banking77-eval.jsonl comparison.json
python evaluate.py ./qwen adapter.zip prompts.jsonl labels.jsonl out.json --base-model-id Qwen/Qwen2.5-0.5B-Instruct
```

For the GPUStack Worker flow, configure `GPUSTACK_POST_TRAINING_TOKENIZER_PREVIEW=1`
on the server and on each Worker with the preview-enabled runner image and the
mounted model directory. An inference Worker can opt in to CPU previews with
`post-training-tokenizer-preview=enabled`. Dedicated training Workers with
`post-training=enabled` can also claim previews.
