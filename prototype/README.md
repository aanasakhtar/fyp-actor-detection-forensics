# Likeness Monitoring Prototype

A local web prototype for the **Talent Marketplace and AI Likeness Monitoring System**. It puts an interface
on the repository's existing pipeline (SCRFD face detection, ArcFace identity matching, GenD manipulation
detection) and adds prototype-level marketplace screens.

What a user can do:

1. Browse actor profiles, their approved reference photos and monitoring consent (**Actors**).
2. Browse listed actors, their AI likeness licence offers, and send booking or licence requests (**Marketplace**).
3. Upload a permitted video with its source link and metadata, pick an actor and follow processing status (**Monitoring**).
4. Open a case: timestamped face tracks, evidence frames, separate identity / manipulation / detection scores,
   model details, and any stage that could not run (**Case**).
5. Mark a case for follow-up, no action or escalation, with notes and history, next to the actor's recorded
   permission terms (**Case review**).
6. See which models are loaded on this machine and why any are unavailable (**Models**).

Every result screen states that findings are *possible* matches or *possible* AI alteration, need human review,
and do not by themselves establish a consent or licence violation.

## Quick start

From the repository root (Python 3.10 to 3.12 recommended; tested with 3.13 on Linux):

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt            # repository pipeline: torch, insightface, onnxruntime, transformers, timm, ...
pip install -r prototype/requirements.txt  # fastapi, uvicorn, python-multipart, safetensors
./prototype/run.sh                         # or: PYTHONPATH=. uvicorn prototype.backend.app:app --port 8000
```

Open <http://127.0.0.1:8000>.

Demo flow:

1. **Actors** → open a profile (or **Add actor**), record monitoring consent, upload 3 to 10 approved photos of
   that person (one face per photo). Each photo is run through SCRFD + ArcFace; a photo that does not resemble
   the actor's other references is rejected.
2. **Monitoring** → choose the actor, choose a video, fill in the source link / title / publisher, tick the
   permission box, **Submit**. The case page shows each stage as it runs.
3. On the case page, review the evidence and the **Recorded permission terms** panel, then save a decision.

The three seeded profiles are fictional samples with licence terms but **no reference photos**. Identity matching
needs real, approved photos of a consenting person, so add them yourself.

## Required software and model files

| Component | Used for | Software | Model files (downloaded automatically on first run) |
|---|---|---|---|
| SCRFD 10G KPS | face detection, 5 landmarks | `insightface`, `onnxruntime`, `opencv-python-headless` | `~/.insightface/models/buffalo_l/det_10g.onnx` (InsightFace `buffalo_l` pack, ~280 MB zip from GitHub releases) |
| ArcFace R50 | identity embeddings (512-d) | same | `~/.insightface/models/buffalo_l/w600k_r50.onnx` (same pack) |
| GenD CLIP-L/14 (default) | manipulation score p(fake) | `torch`, `transformers`, `timm`, `safetensors`, `huggingface_hub` | Hugging Face `yermandy/GenD_CLIP_L_14` (1.2 GB) plus `openai/clip-vit-large-patch14` (1.7 GB), in `~/.cache/huggingface` |

Network: first run needs `github.com` (InsightFace pack) and `huggingface.co` (GenD). After that everything
runs offline. If Hugging Face downloads stall behind a proxy, `HF_HUB_DISABLE_XET=1` (set by `run.sh`) makes
`huggingface_hub` use plain HTTPS.

macOS: `pip install insightface` compiles a small extension, so install the Xcode command line tools first
(`xcode-select --install`). On Apple Silicon, PyTorch may pick the `mps` device for GenD; if it errors, start
with `FYP_GEND_DEVICE=cpu`.

Hardware: everything runs on CPU. On a 4-core Linux container (no GPU) an 8.6 s clip took about 15 s end to end
with GenD CLIP, plus about 25 s to load GenD the first time. GenD needs about 4 GB of RAM.

Licences: the InsightFace `buffalo_l` weights are for non-commercial research use (see `docs/MODEL_AVAILABILITY.md`).

## Settings (environment variables)

| Variable | Default | Meaning |
|---|---|---|
| `FYP_DATA_DIR` | `prototype/data` | SQLite database, uploaded videos, reference photos, evidence images |
| `FYP_INGEST_ROOTS` | `prototype/data/incoming` | Folders a scraper may reference with `media_path` (`:`-separated) |
| `FYP_GEND_BACKBONE` | `clip_vit_l14` (from `configs/gend.yaml`) | Or `perception_encoder`. See the DINOv3 note below |
| `FYP_GEND_DEVICE` | auto (cuda, then mps, then cpu) | Force e.g. `cpu` |
| `FYP_DISABLE_GEND` | `0` | `1` skips the alteration stage; it is then shown as unavailable, never as a score |
| `FYP_MAX_FRAMES` | 32 (from `configs/dataset.yaml`) | Max sampled frames per video (sampling is 2 fps up to this cap) |
| `FYP_MAX_UPLOAD_MB` | 500 | Upload size limit |
| `HF_TOKEN` | unset | Only needed for gated Hugging Face models |

Decision thresholds come from the repository configs, not from this prototype:
identity match ≥ 0.45 and uncertain ≥ 0.35 (`configs/arcface.yaml`), alteration threshold 0.50 with a ±0.08
uncertain band and trimmed-mean aggregation (`configs/gend.yaml`), detection confidence ≥ 0.50 (`configs/scrfd.yaml`).
They are configured operating points, not calibrated accuracy figures. Some repository scripts use other values
(for example `demo_marketplace_monitoring.py` uses ArcFace 0.55 and `audit_social_media_videos.py` uses a 0.75
GenD threshold), so choose one set deliberately before quoting results.

## How a video is analysed

`prototype/backend/analysis.py` calls the repository modules directly:

1. `VideoReader.sample_uniform`: 2 fps, at most 32 frames.
2. `SCRFDDetector.detect_frame` on each frame, then `IoUFaceTracker` groups detections into face tracks.
3. For each detection, `align_face_5point` + `ArcFaceEncoder.extract_embedding`. A track's identity similarity is
   the cosine between the mean of its embeddings and the actor's prototype (mean of approved reference embeddings,
   as in `ActorReferenceGallery`). Only actors with monitoring consent and enrolled references are matched.
4. Only tracks that are a possible or uncertain match go to GenD (`align_face_gend`, 1.3 scale, 224 px).
   Frame p(fake) scores are aggregated with `BaseGenDDetector.aggregate_scores` (trimmed mean).
5. Evidence images (annotated frame, face crop, GenD input crop) are saved for up to three frames per track:
   clearest detection, highest identity similarity, highest manipulation score.

Results keep three separate numbers per track: **face detection confidence** (SCRFD), **identity similarity**
(ArcFace) and **manipulation score** (GenD). Labels: possible match / uncertain match / no match, and possible AI
alteration / alteration uncertain / no alteration indicated / not assessed.

### Guarding against silent fallbacks

The repository wrappers were written for notebooks and fall back quietly when a model is missing:
`SCRFDDetector` returns no faces, `ArcFaceEncoder` returns `None`, and `BaseGenDDetector.predict_crops` returns
`0.0` for every crop on any error. `prototype/backend/models.py` therefore:

* checks each wrapper actually loaded and runs a smoke test before marking it **available**;
* for GenD, compares every tensor in the checkpoint with the loaded model (the repository loader uses
  `strict=False`) and refuses to score if anything is missing, mismatched or different;
* scores GenD crops with its own small loop that raises on errors instead of returning 0.0.

A stage that cannot run is shown as **unavailable** with the reason, the job is marked *completed with
limitations*, and no score is displayed for that stage.

## What was verified (17 December 2026, Linux container, CPU only)

* SCRFD (`det_10g.onnx`) and ArcFace (`w600k_r50.onnx`) load from the `buffalo_l` pack and run.
* GenD CLIP-L/14 and GenD PE-L load with all checkpoint tensors matched (394 of 394 and 310 of 310).
* **GenD DINOv3-L does not load correctly**: its backbone `facebook/dinov3-vitl16-pretrain-lvd1689m` is gated, the
  repository's `DINOEncoder` silently substitutes `facebook/dinov2-large`, and 437 model tensors are then not in
  the checkpoint. The prototype detects this and shows the DINOv3 variant as unavailable.
* End to end on `video_storage/instagram_DgGRyMNRWUg.mp4` with references enrolled from frames of that clip
  (a functional test only, not an accuracy measurement): 18 frames sampled, 14 detections in 3 tracks, all
  three stages produced scores, and evidence images were written. The same run with `FYP_DISABLE_GEND=1` showed
  the alteration stage as unavailable with no score.
* `PYTHONPATH=. pytest prototype/tests tests` passes (8 prototype tests, 16 repository tests).

No benchmark or accuracy figures are claimed by this prototype.

## Continuous integration

`.github/workflows/tests.yml` runs on every pull request and push to `main`:

* **Core pipeline tests**: `python -m pytest tests -q`
* **Prototype tests**: `python -m pytest prototype/tests -q` (models are mocked) and a syntax check of `app.js`
* **Scraper tests**: `scraper/` tests against a PostgreSQL 16 service; Apify and downloads are faked

The **real-model smoke test** (`prototype/tests/test_model_smoke.py`) is skipped by default and shown as skipped.
Run it from the Actions tab (*Tests → Run workflow → model smoke*): it downloads the InsightFace weights, optionally
GenD CLIP (~3 GB), and analyses `video_storage/instagram_DgGRyMNRWUg.mp4`. Live platform search and accuracy
benchmarks are not run in CI.

## Known limitations

* The IoU tracker runs on 2 fps samples, so one person can be split into several tracks after a cut or fast motion.
* Faces between sampled frames, small faces or profile views may be missed; "no faces found" does not mean the
  actor is absent.
* GenD scores on compressed social-media video are not calibrated here; treat them as a prompt for review.
* Marketplace data (profiles, offers, agreements, requests) is local to this app's SQLite file. There are no
  accounts, roles, payments or notifications.
* One analysis job runs at a time in a background thread; jobs survive a restart.

## Connecting the scraper

The collector in `scraper/` (YouTube via yt-dlp, Instagram and Facebook via Apify) is connected through
`scraper/collector/send_to_analysis.py`, which posts each downloaded video to `POST /api/ingest` and writes the
case number and outcome back into the collector's PostgreSQL `videos` table. Full chain:

```bash
FYP_INGEST_ROOTS="$PWD/scraper/video_storage" ./prototype/run.sh      # repository root
cd scraper
python -m database.create_tables
python -m collector.discover "actor name" -p youtube instagram facebook
python -m collector.admin download --all
python -m collector.send_to_analysis run --wait
```

Discovered videos appear in **Monitoring** with intake `collector/<platform>` and their platform, channel and
publication details on the case page. The intake contract for any other adapter is in
[docs/SCRAPER_ADAPTER.md](docs/SCRAPER_ADAPTER.md).

Collector requirements: PostgreSQL, `pip install -r scraper/requirements.txt`, network access to the platforms,
and an `APIFY_TOKEN` (paid Apify account) for Instagram and Facebook search.

## Layout

```
prototype/
  backend/
    app.py        FastAPI routes and static file serving
    analysis.py   pipeline runner, labels, evidence
    models.py     model registry, availability checks
    ingest.py     CandidateVideo + submit_candidate(): the scraper boundary
    worker.py     background job queue
    db.py         SQLite schema and fictional sample data
    settings.py   paths, env vars, thresholds read from configs/*.yaml
  frontend/       index.html, app.js, styles.css (no build step)
  scripts/submit_candidate.py   example adapter client
  docs/SCRAPER_ADAPTER.md
  tests/test_prototype.py
  run.sh
```
