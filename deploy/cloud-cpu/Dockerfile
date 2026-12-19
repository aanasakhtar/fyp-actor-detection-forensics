# CPU-only image of the likeness monitoring prototype, for a public cloud host
# (Google Cloud Run, a Hugging Face Docker Space, or any Linux VM with Docker).
#
# Build from the repository root:
#   docker build -f deploy/cloud-cpu/Dockerfile -t likeness-prototype-cpu .
#
# What runs on CPU: SCRFD face detection, ArcFace identity matching, GenD (PE-L, or CLIP-L when
# weights/p3_temporal_pe.pt is absent) and the P3 temporal head. Skyra-RL needs a CUDA GPU and is
# shown as unavailable in this image. Model files are downloaded while building, so the
# container needs no network access to model hosts at run time. See deploy/cloud-cpu/README.md.

ARG BASE_IMAGE=python:3.11-slim
FROM ${BASE_IMAGE}

# CPU wheels keep the image about 2 GB smaller than the default CUDA build of PyTorch.
ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HUB_DISABLE_XET=1 \
    HF_HUB_DISABLE_TELEMETRY=1

# g++ is needed to build insightface's small Cython extension; ffmpeg lets OpenCV and yt-dlp read most videos.
RUN apt-get update \
 && apt-get install -y --no-install-recommends build-essential ffmpeg libgl1 libglib2.0-0 ca-certificates \
 && rm -rf /var/lib/apt/lists/*

# Hugging Face Spaces run the container as uid 1000; Cloud Run accepts it too.
RUN useradd -m -u 1000 user
ENV HOME=/home/user \
    HF_HOME=/home/user/.cache/huggingface \
    PATH=/home/user/.local/bin:$PATH

COPY deploy/cloud-cpu/requirements-cpu.txt /tmp/requirements-cpu.txt
RUN pip install --index-url "$TORCH_INDEX_URL" --extra-index-url https://pypi.org/simple torch torchvision \
 && pip install -r /tmp/requirements-cpu.txt \
 && apt-get purge -y build-essential && apt-get autoremove -y && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY --chown=user:user . /app
USER user
ENV PYTHONPATH=/app:/app/src \
    FYP_DATA_DIR=/home/user/data \
    FYP_GEND_DEVICE=cpu \
    FYP_ENABLE_SKYRA=0

# Optional build argument: which GenD backbone to download (default: as settings.py decides).
ARG FYP_GEND_BACKBONE=""
ENV FYP_GEND_BACKBONE=${FYP_GEND_BACKBONE}

# Download and check every CPU model now, so a cold start does not wait for 2 GB of downloads
# and a broken model fails the build instead of a visitor's analysis.
RUN python deploy/cloud-cpu/warm_models.py

EXPOSE 8080
CMD ["bash", "deploy/cloud-cpu/start.sh"]
