# Hardened CPU-only worker image for EchoSight Local Distillation Pipeline
# - Runs Pass 1 CPU Audio Team (CED ONNX + CLAP2 + Qwen3-ASR + ForcedAligner)
# - Runs Pass 1 Vision & Pass 2 Fusion API clients against host Unsloth Studio
# - Non-root user; raw dataset, scripts, config, and soul.md are mounted read-only (:ro)

FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    TZ=America/New_York \
    ECHOSIGHT_WORKSPACE=/workspace \
    UNSLOTH_API_BASE=http://host.docker.internal:8888/v1 \
    HF_HOME=/home/echosight/.cache/huggingface

RUN apt-get update && apt-get install -y --no-install-recommends \
        ffmpeg \
        libsndfile1 \
        libglib2.0-0 \
        tzdata \
    && rm -rf /var/lib/apt/lists/*

# Install pinned CPU-only PyTorch + TorchVision + TorchAudio together (prevents ABI drift)
RUN pip install --upgrade pip \
    && pip install --index-url https://download.pytorch.org/whl/cpu \
        torch==2.6.0 \
        torchaudio==2.6.0 \
        torchvision==0.21.0 \
    && pip install \
        soundfile==0.14.0 \
        numpy==2.2.4 \
        opencv-python-headless==5.1.0.95 \
        "optimum[onnxruntime]==2.1.0" \
        transformers==4.57.6 \
        open_clip_torch==4.3.0 \
        qwen-asr==0.0.6

# Run as non-root user
RUN useradd --create-home --shell /bin/bash --uid 1000 echosight \
    && mkdir -p /workspace /home/echosight/.cache/huggingface \
    && chown -R echosight:echosight /workspace /home/echosight

USER echosight
WORKDIR /workspace

CMD ["sleep", "infinity"]
