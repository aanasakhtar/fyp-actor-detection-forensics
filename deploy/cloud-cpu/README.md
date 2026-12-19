# Public CPU copy on Google Cloud Run, with GPU hand-off

This folder puts the likeness monitoring prototype on a public HTTPS address that does not depend on
the home GPU PC. The cloud copy runs on CPU. When the GPU PC is on and runs
`prototype/scripts/gpu_worker.py`, new analyses go to the PC instead, so they include Skyra-RL.

```
Visitors ──HTTPS──> Cloud Run (CPU, password login) ──> Cloud Storage bucket
                         ^                               (uploads, photos, evidence, DB copy)
                         │ HTTPS, outgoing from the PC only
                    GPU PC: gpu_worker.py (SCRFD, ArcFace, GenD PE-L, P3, Skyra-RL on CUDA)
```

## What runs where

| Stage | Cloud Run (CPU) | GPU worker |
|---|---|---|
| SCRFD face detection, ArcFace identity | yes | yes |
| GenD PE-L manipulation score | yes | yes |
| P3 temporal head | yes, when `weights/p3_temporal_pe.pt` was in the build | yes |
| Skyra-RL (Stage 2) | **unavailable** (needs a CUDA GPU); the case says so and shows no Stage-2 score | yes, with `FYP_ENABLE_SKYRA=1` |

Checked on 19 December 2026 by building this image in a 4-core Linux container: SCRFD, ArcFace,
GenD PE-L (310 of 310 checkpoint tensors matched) and P3 all loaded on CPU. No accuracy figures
are claimed. Each case page shows **Analysed on** (Cloud Run or the GPU worker's name), and the
Models page shows whether a GPU worker is online.

## Deploy

Needs the `gcloud` CLI, a Google Cloud project with billing enabled, and (optionally) the P3 checkpoint
copied to `weights/p3_temporal_pe.pt` (it is not in git; without it GenD uses CLIP-L and P3 shows as unavailable).

```bash
gcloud auth login
GCP_PROJECT=<project-id> ./deploy/cloud-cpu/deploy_cloud_run.sh
```

The script enables the APIs, creates a private bucket, stores the access password and a generated
worker token in Secret Manager, builds the image with Cloud Build (about 10 minutes; the model files
are downloaded during the build) and deploys it. It prints the public URL at the end.

Settings it uses: 4 vCPU, 8 GiB, `--max-instances 1` (the database and job queue live in one
instance), `--min-instances 0` (scales to zero when idle), no CPU throttling (analysis keeps running
between status polls), uploads up to 150 MB (`FYP_MAX_UPLOAD_MB`).

Cost, from the [Cloud Run pricing page](https://cloud.google.com/run/pricing) on 19 December 2026:
with instance-based billing the free tier is 240,000 vCPU-seconds and 450,000 GiB-seconds a month,
about 15 hours of this 4 vCPU / 8 GiB instance being up. Beyond that it is roughly $0.32 an hour while
an instance is up (it stays up about 15 minutes after the last request). Artifact Registry storage for
the image (about 3 GB) and the bucket are a few cents a month. Set a budget alert in the console.

Cold start: when the service has scaled to zero, the first visit waits for the container to start and
load SCRFD and ArcFace (usually well under a minute). GenD and P3 load on the first analysis.

## Data

* Uploaded videos, reference photos and evidence images are written to the bucket (`FYP_MEDIA_DIR=/mnt/store/media`).
* The SQLite database stays on the container's local disk and is copied to the bucket every 15 s and at
  shutdown (`FYP_DB_BACKUP_PATH`, see `prototype/backend/persistence.py`). A new container restores it.
  Changes in the last few seconds before an instance is killed without warning can be lost.
* The bucket is private (public access prevention on). Everything on the site needs the access password.

## Connect the GPU PC

On the PC, stop the local prototype server (both would load the models onto the GPU), then:

```powershell
cd C:\Users\haris\Downloads\fyp\fyp-actor-detection-forensics
git pull
$env:PYTHONPATH = "$PWD;$PWD\src"
$env:HF_HUB_DISABLE_XET = "1"; $env:USE_HUB_KERNELS = "NO"
$env:FYP_ENABLE_SKYRA = "1"; $env:FYP_SKYRA_4BIT = "1"; $env:FYP_SKYRA_MAX_TOKENS = "1024"
$env:FYP_WORKER_SERVER = "https://<service-url>"
$env:FYP_WORKER_TOKEN = "<worker token>"   # gcloud secrets versions access latest --secret likeness-prototype-worker-token
.venv\Scripts\python.exe prototype\scripts\gpu_worker.py
```

The worker only makes outgoing HTTPS requests, so no tunnel or open port is needed. It loads the
models, then asks the server for queued jobs every 5 seconds and sends a heartbeat every 15.

* While the server has heard from a worker in the last 45 s (`FYP_WORKER_ONLINE_SEC`), new analyses wait for it.
* When the worker stops, the server analyses on its own CPU again. A job the worker took but stopped
  reporting on goes back in the queue after 5 minutes (`FYP_WORKER_STALE_SEC`).
* Pasted links are downloaded by the server first; the worker then fetches the file from the server.
* The worker token only lets the worker take jobs, download their videos and the consenting actors'
  reference embeddings, and post results. It cannot sign in to the site.

## Run the image elsewhere

```bash
docker build -f deploy/cloud-cpu/Dockerfile -t likeness-prototype-cpu .
docker run -p 8080:8080 -e FYP_ACCESS_PASSWORD='at least 12 chars' -e FYP_WORKER_TOKEN='24+ random chars' likeness-prototype-cpu
```

The container refuses to start without `FYP_ACCESS_PASSWORD` (set `FYP_ALLOW_NO_PASSWORD=1` for a private test).
