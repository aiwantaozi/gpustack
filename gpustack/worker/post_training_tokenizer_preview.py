"""Run bounded, CPU-only tokenizer previews on an opted-in training worker."""

import json
import logging
import os
import shutil
from pathlib import Path

from gpustack_runtime.deployer import (
    Container,
    ContainerEnv,
    ContainerExecution,
    ContainerMount,
    ContainerMountModeEnum,
    ContainerResources,
    ContainerRestartPolicyEnum,
    WorkloadPlan,
    WorkloadStatusStateEnum,
    create_workload,
    delete_workload,
    get_workload,
)

from gpustack.utils.runtime import transform_workload_plan

logger = logging.getLogger(__name__)

_API = "/post-training/worker/tokenizer-previews"


class TrainingTokenizerPreview:
    def __init__(self, config, image: str, root: Path):
        self._config = config
        self._image = image
        self._directory = root / "tokenizer-previews"

    def sync(self, client, worker) -> None:
        response = client.post(f"{_API}/claim", json={"worker_id": worker.id})
        response.raise_for_status()
        job = response.json()
        active = str(job["id"]) if job else None
        self._cleanup(worker.id, active)
        if job:
            self._reconcile(client, worker.id, job)

    def _paths(self, worker_id: int, job_id: str) -> tuple[str, Path]:
        return (
            f"gpustack-tokenizer-preview-{worker_id}-{job_id}",
            self._directory / str(worker_id) / job_id,
        )

    def _cleanup(self, worker_id: int, active: str | None) -> None:
        for directory in (self._directory / str(worker_id)).glob("*"):
            if directory.name == active or not directory.name.isdecimal():
                continue
            name, _ = self._paths(worker_id, directory.name)
            if get_workload(name) is not None:
                delete_workload(name)
                if get_workload(name) is not None:
                    continue
            shutil.rmtree(directory)

    def _reconcile(self, client, worker_id: int, job: dict) -> None:
        name, root = self._paths(worker_id, str(int(job["id"])))
        inputs, output = root / "input", root / "output"
        workload = get_workload(name)
        if workload is None and not inputs.exists():
            try:
                self._launch(job, name, inputs, output)
            except Exception:
                logger.exception("Could not start tokenizer preview %s", job["id"])
                if get_workload(name) is None:
                    self._report(
                        client,
                        worker_id,
                        job,
                        error="Could not start the tokenizer preview workload.",
                    )
            return
        if workload is not None and workload.state not in {
            WorkloadStatusStateEnum.INACTIVE,
            WorkloadStatusStateEnum.FAILED,
        }:
            return
        result = self._result(workload, output)
        error = self._read(output / "training-error.txt", 500)
        self._report(
            client,
            worker_id,
            job,
            result=result,
            error=error or "The tokenizer preview did not return a valid result.",
        )
        if workload is not None:
            delete_workload(name)
            if get_workload(name) is not None:
                return
        shutil.rmtree(root)

    def _result(self, workload, output: Path) -> dict | None:
        if workload is not None and (
            workload.state == WorkloadStatusStateEnum.FAILED
            or any(status.exit_code not in (None, 0) for status in workload.exits or [])
        ):
            return None
        try:
            data = json.loads(self._read(output / "tokenizer-preview.json", 65536))
        except ValueError:
            return None
        return data if isinstance(data, dict) else None

    @staticmethod
    def _read(path: Path, limit: int) -> str:
        if not path.is_file() or path.is_symlink():
            return ""
        try:
            with path.open(encoding="utf-8") as stream:
                return stream.read(limit).strip()
        except (OSError, UnicodeError):
            return ""

    def _launch(self, job: dict, name: str, inputs: Path, output: Path) -> None:
        local_models = os.getenv("GPUSTACK_POST_TRAINING_MODEL_DIR")
        if not local_models:
            raise RuntimeError("The worker has no mounted training model directory")
        inputs.mkdir(parents=True, mode=0o700)
        output.mkdir(mode=0o700)
        config = inputs / "job.json"
        config.write_text(
            json.dumps(job, ensure_ascii=False, separators=(",", ":")), encoding="utf-8"
        )
        config.chmod(0o600)
        container = Container(
            name="tokenizer",
            image=self._image,
            execution=ContainerExecution(
                args=["--tokenizer-preview", str(config), str(output)],
                privileged=False,
            ),
            restart_policy=ContainerRestartPolicyEnum.NEVER,
            resources=ContainerResources(cpu=2, memory="3Gi"),
            mounts=[
                ContainerMount(path=str(inputs), mode=ContainerMountModeEnum.ROX),
                ContainerMount(path=str(output)),
                ContainerMount(path=local_models, mode=ContainerMountModeEnum.ROX),
            ],
            envs=[
                ContainerEnv(name="GPUSTACK_TRAINING_MODEL_ROOT", value=local_models),
                ContainerEnv(name="HF_HUB_OFFLINE", value="1"),
                ContainerEnv(name="HF_DATASETS_OFFLINE", value="1"),
                ContainerEnv(name="CUDA_VISIBLE_DEVICES", value=""),
            ],
        )
        plan = WorkloadPlan(
            name=name,
            containers=[container],
            labels={"type": "post-training"},
        )
        create_workload(transform_workload_plan(self._config, plan))

    @staticmethod
    def _report(
        client, worker_id: int, job: dict, *, result: dict | None = None, error: str
    ) -> None:
        payload = {"worker_id": worker_id}
        if result is None:
            payload.update(state="failed", error=error)
        else:
            payload.update(state="succeeded", result=result)
        client.post(f"{_API}/{job['id']}/report", json=payload).raise_for_status()
