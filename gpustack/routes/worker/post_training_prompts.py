"""Count prompts in a bounded CPU container using the configured trainer image."""

import asyncio
from contextlib import closing
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import BoundedSemaphore

import docker
from docker.errors import DockerException, NotFound
from fastapi import APIRouter, Depends, HTTPException, Request, Response

from gpustack.api.auth import worker_auth
from gpustack.schemas.post_training_prompts import (
    MAX_PROMPT_BYTES,
    PromptMeasurementRequest,
    PromptTokenCounts,
)

router = APIRouter(dependencies=[Depends(worker_auth)])
_slot = BoundedSemaphore()


def _tokenizer_mount(request, cache):
    if request.model_source == "huggingface":
        if not cache.is_dir():
            return None
        mount = docker.types.Mount("/hf", str(cache), type="bind", read_only=True)
        return mount, request.model_id
    configured = os.getenv("GPUSTACK_POST_TRAINING_MODEL_DIR")
    if not configured:
        return None
    root = Path(configured).resolve(strict=True)
    directory = Path(request.model_id).resolve(strict=True)
    if (
        root == Path("/")
        or not directory.is_dir()
        or not directory.is_relative_to(root)
    ):
        return None
    mount = docker.types.Mount("/models", str(root), type="bind", read_only=True)
    return mount, str(Path("/models") / directory.relative_to(root))


def _run_measurement(request, data_dir):
    image = os.getenv("GPUSTACK_POST_TRAINING_IMAGE")
    if not image or not _slot.acquire(blocking=False):
        return None
    try:
        directory = Path(data_dir) / "post-training"
        selection = _tokenizer_mount(request, directory / "model-cache")
        if selection is None:
            return None
        mount, model_id = selection
        directory.mkdir(parents=True, exist_ok=True)
        with (
            TemporaryDirectory(dir=directory) as tmp,
            closing(docker.from_env(timeout=3)) as client,
        ):
            probe = Path(tmp)
            payload = request.model_copy(update={"model_id": model_id})
            (probe / "input.json").write_text(
                payload.model_dump_json(), encoding="utf-8"
            )
            counts = _run_container(client, image, mount, probe)
            if counts and len(counts.counts) == len(request.prompts):
                return counts
    except (DockerException, OSError, ValueError, RuntimeError):
        # Missing files, a cold cache, old images and unavailable runtimes use
        # the static estimate. Training datasets never enter exception logs.
        return None
    finally:
        _slot.release()
    return None


def _run_container(client, image, mount, probe):
    container = client.containers.create(
        image=image,
        entrypoint=[
            "timeout",
            "-k",
            "1",
            "12",
            "python",
            "-u",
            "/training/measure_prompts.py",
        ],
        command=["/probe/input.json", "/probe/result.json"],
        mounts=[mount, docker.types.Mount("/probe", str(probe), type="bind")],
        user=f"{os.getuid()}:{os.getgid()}",
        network_mode="none",
        read_only=True,
        cap_drop=["ALL"],
        security_opt=["no-new-privileges:true"],
        pids_limit=96,
        nano_cpus=2_000_000_000,
        mem_limit="3g",
        memswap_limit="3g",
        auto_remove=True,
        tmpfs={"/tmp": "rw,nosuid,nodev,noexec,size=96m"},
        log_config=docker.types.LogConfig(type="none"),
        environment={
            "HF_HOME": "/hf",
            "HF_HUB_OFFLINE": "1",
            "CUDA_VISIBLE_DEVICES": "",
            "NVIDIA_VISIBLE_DEVICES": "void",
            "GPUSTACK_TRAINING_MODEL_ROOT": "/models",
        },
    )
    try:
        container.start()
        try:
            container.wait(timeout=14)
        except NotFound:
            pass  # Auto-removed after a fast exit.
        result = probe / "result.json"
        if result.is_symlink() or not result.is_file():
            return None
        with result.open("rb") as stream:
            body = stream.read(2049)
        return (
            PromptTokenCounts.model_validate_json(body) if len(body) <= 2048 else None
        )
    finally:
        try:
            container.remove(force=True)
        except NotFound:
            pass


@router.post("/post-training/measure-prompts", response_model=PromptTokenCounts)
async def measure_prompts(request: Request):
    content = bytearray()
    async for data in request.stream():
        if len(content) + len(data) > MAX_PROMPT_BYTES:
            raise HTTPException(413, detail="Prompt measurement input is too large")
        content.extend(data)
    try:
        payload = PromptMeasurementRequest.model_validate_json(content)
    except ValueError:
        raise HTTPException(422, detail="Invalid training prompt measurement input")
    result = await asyncio.to_thread(
        _run_measurement, payload, request.app.state.config.data_dir
    )
    return result if result else Response(status_code=204)
