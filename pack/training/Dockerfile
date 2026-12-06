FROM python:3.12.16-slim-bookworm

ENV PYTHONUNBUFFERED=1 PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_DISABLE_XET=1 TOKENIZERS_PARALLELISM=false \
    USE_HF=1
WORKDIR /training
COPY requirements.txt requirements-lock.txt ./
# Three sdists without wheels (deepspeed, oss2, transformers-stream-generator)
# are pure Python. DS_BUILD_OPS=0 keeps DeepSpeed from compiling CUDA ops, and
# crcmod falls back to pure Python because no compiler is installed yet.
# --no-build-isolation lets DeepSpeed's setup.py see the installed torch.
RUN pip install --no-cache-dir pip==26.3 setuptools==84.2.1 wheel==0.48.0 \
    && pip install --no-cache-dir torch==2.11.0+cu128 \
        --index-url https://download.pytorch.org/whl/cu128 \
    && DS_BUILD_OPS=0 pip install --no-cache-dir --no-build-isolation \
        --index-url https://pypi.org/simple \
        --extra-index-url https://download.pytorch.org/whl/cu128 \
        -r requirements-lock.txt
# Triton compiles its CUDA launcher on the Worker.
RUN apt-get update \
    && apt-get install -y --no-install-recommends gcc libc6-dev \
    && rm -rf /var/lib/apt/lists/*
COPY train.py training_job.py swift_command.py model_sources.py checkpoints.py \
    errors.py metrics.py runner_plugin.py swift_plugin.py safe_loading.py \
    agentic_rl.py tokenizer_preview.py measure_prompts.py evaluate.py ./
ENTRYPOINT ["python", "-u", "/training/train.py"]
