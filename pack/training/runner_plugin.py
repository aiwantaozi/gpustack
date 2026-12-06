"""GPUStack extensions loaded into every ms-swift training process.

``swift_plugin.py`` is passed to ms-swift with ``--external_plugins``; ms-swift
imports it on every rank while parsing arguments, before any model is loaded
(``BaseArguments._import_external_plugins`` in
https://github.com/modelscope/ms-swift/blob/v4.6.1/swift/arguments/base_args/base_args.py#L182-L209).
Since v4.6.1 plugins are not restored from a checkpoint's ``args.json``, so the
runner passes the flag on every attempt, including resumes.

The plugin registers, by name:

* ``gpustack_runner`` in ``swift.callbacks.callbacks_map`` (``--callbacks``):
  metrics, checkpoint commit markers, probe timing and graceful stop.
* ``gpustack_exact`` and ``gpustack_grounded`` in ``swift.rewards.orms``
  (``--reward_funcs``).
* ``gpustack_fact_lookup`` in ``swift.rollout.multi_turn.multi_turns``
  (``--multi_turn_scheduler``).

The runner configures it through ``GPUSTACK_TRAINING_*`` environment
variables, which ms-swift's launcher and torchrun pass to every rank.
"""

import json
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from agentic_rl import FactEnvironment, TrajectoryWriter, grounded_score
from checkpoints import commit_checkpoint
from metrics import MetricsWriter, cuda_peaks, trainer_log_metrics

CALLBACK_NAME = "gpustack_runner"
EXACT_REWARD_NAME = "gpustack_exact"
GROUNDED_REWARD_NAME = "gpustack_grounded"
SCHEDULER_NAME = "gpustack_fact_lookup"


def _env_path(name: str) -> Optional[Path]:
    value = os.getenv(name)
    return Path(value) if value else None


def _attempt() -> int:
    return int(os.getenv("GPUSTACK_TRAINING_ATTEMPT", "1"))


def _is_rank_zero() -> bool:
    return os.getenv("RANK", "0") == "0"


def _torch():
    import torch

    return torch


def _distributed():
    torch = _torch()
    dist = torch.distributed
    return dist if dist.is_available() and dist.is_initialized() else None


def _synchronized_now() -> float:
    torch = _torch()
    if torch.cuda.is_available() and torch.cuda.is_initialized():
        torch.cuda.synchronize()
    return time.monotonic()


def _any_rank(flag: bool) -> bool:
    """True on every rank when any rank sees ``flag``; one tiny all-reduce."""
    dist = _distributed()
    if dist is None:
        return flag
    torch = _torch()
    device = (
        torch.device("cuda", torch.cuda.current_device())
        if torch.cuda.is_available()
        else torch.device("cpu")
    )
    value = torch.tensor([1 if flag else 0], dtype=torch.int32, device=device)
    dist.all_reduce(value, op=dist.ReduceOp.MAX)
    return bool(value.item())


class RunnerCallbackLogic:
    """Trainer callback behavior; combined with ms-swift's base in ``install``.

    * Metrics: rank 0 maps every ``on_log`` entry to ``metrics.jsonl`` and adds
      CUDA allocator peaks. A callback sees the numeric log values before
      ms-swift's progress callback formats them, and runs in the process that
      owns the step counter; tailing ``logging.jsonl`` would see rounded values
      and race the writer.
    * Checkpoints: every rank calls ``on_save`` after its own shard is written;
      a barrier makes rank 0 verify and mark the checkpoint only after all
      ranks are done.
    * Stop: the runner creates the stop file on SIGTERM. Ranks agree on it with
      an all-reduce at each step end so they all save the same step, then stop.
    """

    def __init__(self, args=None, trainer=None):
        self.args = args
        self.trainer = trainer
        self.output = _env_path("GPUSTACK_TRAINING_OUTPUT")
        self.stop_file = _env_path("GPUSTACK_TRAINING_STOP_FILE")
        self.world_size = int(os.getenv("WORLD_SIZE", "1"))
        self.distributed = os.getenv("GPUSTACK_TRAINING_DISTRIBUTED", "ddp")
        started = os.getenv("GPUSTACK_TRAINING_PROBE_STARTED_AT")
        self.probe_started_at = float(started) if started else None
        self.primary = _is_rank_zero()
        self.writer = (
            MetricsWriter(self.output / "metrics.jsonl", _attempt())
            if self.primary and self.output is not None
            else None
        )
        self.peaks: Dict[str, float] = {}
        self.step_started_at = None
        self.save_started_at = None
        self.pending_stop = False

    def _append(self, step, values):
        if self.writer is not None:
            self.writer.append(step, values)

    def record_cuda_peaks(self, step):
        if self.writer is None:
            return
        try:
            values = cuda_peaks(_torch())
        except Exception:
            return
        increases = {
            name: value
            for name, value in values.items()
            if value > self.peaks.get(name, 0)
        }
        self.peaks.update(increases)
        self._append(step, increases)

    def on_step_begin(self, args, state, control, **kwargs):
        if self.probe_started_at is not None and self.primary:
            self.step_started_at = _synchronized_now()
        return control

    def on_step_end(self, args, state, control, **kwargs):
        step = state.global_step
        if self.step_started_at is not None:
            now = _synchronized_now()
            values = {"timing/optimizer_step_seconds": now - self.step_started_at}
            if step == 1:
                values["timing/startup_before_first_optimizer_step_seconds"] = (
                    self.step_started_at - self.probe_started_at
                )
            self._append(step, values)
            self.step_started_at = None
        stop = self.stop_file is not None and self.stop_file.exists()
        if _any_rank(stop):
            control.should_save = True
            self.pending_stop = True
        if self.probe_started_at is not None and self.primary:
            self.save_started_at = _synchronized_now()
        return control

    def on_save(self, args, state, control, **kwargs):
        dist = _distributed()
        if dist is not None:
            dist.barrier()
        step = state.global_step
        if self.primary:
            path = Path(args.output_dir) / f"checkpoint-{step}"
            commit_checkpoint(path, step, self.world_size, self.distributed)
            if self.save_started_at is not None:
                name = (
                    "timing/final_adapter_save_seconds"
                    if step >= state.max_steps
                    else "timing/checkpoint_save_seconds"
                )
                self._append(step, {name: _synchronized_now() - self.save_started_at})
        self.save_started_at = None
        if self.pending_stop:
            control.should_training_stop = True
        return control

    def on_log(self, args, state, control, logs=None, **kwargs):
        if self.primary:
            self._append(state.global_step, trainer_log_metrics(logs))
            self.record_cuda_peaks(state.global_step)
        return control

    def on_train_end(self, args, state, control, **kwargs):
        self.record_cuda_peaks(state.global_step)
        return control


def _normalized(value: str) -> str:
    return value.strip().replace(",", "").casefold()


def _completion_text(completion: Any) -> str:
    if isinstance(completion, list):
        completion = completion[-1].get("content") if completion else ""
    return completion if isinstance(completion, str) else ""


def exact_reward(completions: List[Any], solution: List[str], **kwargs) -> List[float]:
    """1.0 when the reply, or its last ``\\boxed{}`` answer, matches the reference."""
    if len(completions) != len(solution):
        raise ValueError("Each sampled completion needs a reference answer.")

    def extract(completion):
        text = _completion_text(completion)
        boxed = re.findall(r"\\boxed\{([^{}]+)\}", text)
        return _normalized(boxed[-1] if boxed else text)

    return [
        float(extract(completion) == _normalized(expected))
        for completion, expected in zip(completions, solution)
    ]


def _trajectory_writer() -> Optional[TrajectoryWriter]:
    output = _env_path("GPUSTACK_TRAINING_OUTPUT")
    # Each rank scores its own rollouts; rank 0's sample keeps one writer
    # per file and a single sequence per attempt.
    if output is None or not _is_rank_zero():
        return None
    return TrajectoryWriter(output / "trajectories.jsonl", _attempt())


class GroundedRewardLogic:
    """Score fact-lookup trajectories from the scheduler's ``rollout_infos``."""

    def __init__(self, args=None, **kwargs):
        self.args = args
        self.writer = _trajectory_writer()

    def __call__(self, completions, solution, rollout_infos=None, **kwargs):
        infos = rollout_infos or [{}] * len(completions)
        state = kwargs.get("trainer_state")
        step = getattr(state, "global_step", None)
        rewards = []
        for completion, expected, info in zip(
            completions, solution, infos, strict=True
        ):
            info = info or {}
            score = grounded_score(
                _completion_text(completion),
                expected,
                info.get("fact_lookups", []),
                bool(info.get("pending_tool_calls")),
            )
            if self.writer is not None:
                self.writer.record(
                    info.get("rollout_id"),
                    "rollout_finished",
                    {"tool_calls": info.get("tool_calls", 0), **score},
                    step=step,
                )
            rewards.append(score["reward"])
        return rewards


def _tool_arguments(raw: Any) -> Any:
    if isinstance(raw, str):
        try:
            return json.loads(raw) if raw.strip() else {}
        except ValueError:
            return None
    return raw


class FactLookupSchedulerLogic:
    """Multi-turn rollout over the read-only fact environment.

    ms-swift appends each sampled assistant turn; ``step`` answers its tool
    calls with ``tool`` messages. On re-encoding, the template trains assistant
    turns only (multi-turn GRPO defaults to ``--loss_scale default``,
    https://github.com/modelscope/ms-swift/blob/v4.6.1/swift/arguments/rlhf_args.py#L301-L314),
    so tool observations are masked from the loss. Rollouts end on a reply
    without tool calls, a truncated reply or ``--max_turns``.
    """

    def _setup(self):
        self._environments: Dict[str, FactEnvironment] = {}
        self._writer = _trajectory_writer()

    @staticmethod
    def _key(request) -> str:
        return getattr(request, "uuid", None) or str(id(request))

    async def on_trajectory_start(self, requests) -> None:
        for request in requests:
            data = getattr(request, "data_dict", None) or {}
            facts = json.loads(data.get("facts_json") or "{}")
            self._environments[self._key(request)] = FactEnvironment(
                facts, self._writer, data.get("task_id")
            )

    def _environment(self, request) -> FactEnvironment:
        key = self._key(request)
        if key not in self._environments:
            self._environments[key] = FactEnvironment({}, self._writer)
        return self._environments[key]

    async def on_turn_end(self, request, response_choice, current_turn) -> Dict:
        pending = bool(getattr(response_choice.message, "tool_calls", None))
        return {"rollout_infos": self._environment(request).summary(pending)}

    def check_finished(self, request, response_choice, current_turn) -> bool:
        # ``on_turn_end`` has already captured this turn's summary.
        finished = not getattr(
            response_choice.message, "tool_calls", None
        ) or self._base_check_finished(request, response_choice, current_turn)
        if finished:
            self._environments.pop(self._key(request), None)
        return finished

    def _base_check_finished(self, request, response_choice, current_turn):
        if response_choice.finish_reason == "length":
            return True
        return bool(self.max_turns and current_turn >= self.max_turns)

    def step(self, request, response_choice, current_turn) -> Dict:
        environment = self._environment(request)
        for call in response_choice.message.tool_calls or []:
            function = getattr(call, "function", None)
            name = getattr(function, "name", "")
            result = environment.call(
                name, _tool_arguments(getattr(function, "arguments", None))
            )
            request.messages.append({"role": "tool", "content": result})
        return {
            "infer_request": request,
            "rollout_infos": environment.summary(pending_tool_calls=False),
        }


def install() -> None:
    """Register the GPUStack extensions in this ms-swift process."""
    from safe_loading import force_safe_model_loading

    force_safe_model_loading()

    from swift.callbacks import TrainerCallback, callbacks_map
    from swift.rewards import ORM, orms
    from swift.rollout.multi_turn import MultiTurnScheduler, multi_turns

    class GpustackRunnerCallback(RunnerCallbackLogic, TrainerCallback):
        def __init__(self, args=None, trainer=None):
            RunnerCallbackLogic.__init__(self, args, trainer)

    class ExactMatchReward(ORM):
        def __call__(self, completions, solution, **kwargs):
            return exact_reward(completions, solution, **kwargs)

    class GroundedReward(GroundedRewardLogic, ORM):
        def __init__(self, args=None, **kwargs):
            GroundedRewardLogic.__init__(self, args, **kwargs)

    class FactLookupScheduler(FactLookupSchedulerLogic, MultiTurnScheduler):
        def __init__(self, *args, **kwargs):
            MultiTurnScheduler.__init__(self, *args, **kwargs)
            self._setup()

        def _base_check_finished(self, request, response_choice, current_turn):
            return MultiTurnScheduler.check_finished(
                self, request, response_choice, current_turn
            )

    callbacks_map[CALLBACK_NAME] = GpustackRunnerCallback
    orms[EXACT_REWARD_NAME] = ExactMatchReward
    orms[GROUNDED_REWARD_NAME] = GroundedReward
    multi_turns[SCHEDULER_NAME] = FactLookupScheduler
