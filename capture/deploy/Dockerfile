# Capture pipeline image (API, scheduler and worker all use it). Build from the REPO ROOT:
#   docker build -f capture/deploy/Dockerfile -t fyp-capture .
FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg libglib2.0-0 libgl1 build-essential \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY capture/requirements.txt capture/requirements.txt
RUN pip install --no-cache-dir -r capture/requirements.txt boto3
COPY src ./src
COPY configs ./configs
COPY capture ./capture

ENV CAPTURE_DATA_DIR=/data \
    CAPTURE_MEDIA_ROOT=/data/media \
    CAPTURE_ACTORS_DIR=/app/capture/actors \
    PYTHONUNBUFFERED=1
VOLUME ["/data", "/root/.insightface"]
EXPOSE 8000
CMD ["uvicorn", "capture.api:app", "--host", "0.0.0.0", "--port", "8000"]
