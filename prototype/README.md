# Likeness Monitoring Prototype

A local web prototype for the **Talent Marketplace and AI Likeness Monitoring System**. It puts an interface
on the repository's full forensic pipeline (`SCRFD` face detection, `ArcFace` identity matching, `GenD PE-L` +
`P3_Temporal_PE` Stage-1 temporal forensics, and selective Stage-2 `Skyra-RL` VLM verification) and adds
prototype-level marketplace screens.

What a user can do:

1. Browse actor profiles, their approved reference photos and monitoring consent (**Actors**).
2. Browse listed actors, their AI likeness licence offers, and send booking or licence requests (**Marketplace**).
3. Upload a permitted video with its source link and metadata, pick an actor and follow processing status (**Monitoring**).
4. Open a case: cross-cut merged face tracks, evidence frames, separate identity / manipulation / detection scores,
   Stage-1 temporal & Stage-2 Skyra-RL VLM reasoning details, and any stage that could not run (**Case**).
5. Mark a case for follow-up, no action or escalation, with notes and history, next to the actor's recorded
   permission terms (**Case review**).
6. See which models are loaded on this machine and why any are unavailable or disabled (**Models**).

Every result screen states that findings are *possible* matches or *possible* AI alteration, need human review,
and do not by themselves establish a consent or licence violation.

## Benchmark Foundation (`100/tech` Source-of-Truth)

When configured with the full **`P3_Temporal_PE -> selective Skyra-RL`** cascade (with `weights/p3_temporal_pe.pt`
and a Stage-2 GPU), this pipeline was evaluated on `N = 4,320` held-out test videos across `35` manipulation and
generative T2V methods (strictly zero training/test leakage; see `docs/BENCHMARK_RESULTS_100X.md`):

* **Final Cascade (`P3_Temporal_PE -> Skyra-RL`):** **`91.17% (±0.85%)` BalAcc**, **`92.50%` RawAcc**, **`0.9327` AUROC**
* **Stage-1 Alone (`P3_Temporal_PE`, `T* = 0.9564`):** `86.52% (±1.02%)` BalAcc, `82.94%` RawAcc, `0.8626` AUROC
* **Heavy VLM Compute Saved:** **`67.94%`** of videos exit cleanly at Stage 1 without running `Skyra-RL`.

*(If `weights/p3_temporal_pe.pt` or `Skyra-RL` is disabled in a lightweight CPU-only session, the Models tab clearly
indicates which stages are `disabled` or `unavailable` and falls back to configured repository cutoffs rather than
inventing scores.)*

If `Skyra-RL` is loaded but a run fails (for example out of GPU memory, or no `Real`/`Fake` answer), the
detector's `0.50` / `Error` placeholder is not shown as a score. The case marks Stage 2 as `failed` with the
reason, and each escalated track keeps its Stage-1 result (`decided_by = Stage1_Only (Stage2 failed)`).

## Quick start

### Linux / macOS
From the repository root (Python 3.10–3.12 recommended):

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt            # repository pipeline: torch, insightface, onnxruntime, transformers, timm, ...
pip install -r prototype/requirements.txt  # fastapi, uvicorn, python-multipart, safetensors
./prototype/run.sh                         # or: PYTHONPATH=. uvicorn prototype.backend.app:app --port 8000
```

### Windows (Dedicated Conda Env on `D:\`)
```powershell
cd d:\FYP2027\fyp-actor-detection-forensics
$env:PYTHONPATH = "d:\FYP2027\fyp-actor-detection-forensics"
$env:HF_HUB_DISABLE_XET = "1"
$env:INSIGHTFACE_HOME = "D:\FYP2027\.cache\insightface"
$env:HF_HOME = "D:\FYP2027\.cache\huggingface"
$env:TEMP = "D:\FYP2027\.tmp"
$env:TMP = "D:\FYP2027\.tmp"
# Optional on low-disk / CPU-only laptops:
# $env:FYP_DISABLE_GEND = "1"
D:\CondaEnvs\fyp\python.exe -m uvicorn prototype.backend.app:app --host 127.0.0.1 --port 8000
```

Open <http://127.0.0.1:8000>.

Demo flow:

1. **Actors** → open a profile (or **Add actor**), record monitoring consent, upload 3 to 10 approved photos of
   that person (one face per photo). Each photo is run through SCRFD + ArcFace; a photo that does not resemble
   the actor's other references is rejected.
2. **Monitoring** → choose the actor, then either **Paste a link** (a YouTube or other platform page, or a direct
   `.mp4` link) or **Upload a file** with its source link / title / publisher. Tick the permission box and
   **Submit**. The case page shows each stage as it runs, starting with the download for a link.
3. On the case page, review the evidence and the **Recorded permission terms** panel, then save a decision.

The three seeded profiles are fictional samples with licence terms but **no reference photos**. Identity matching
needs real, approved photos of a consenting person, so add them yourself.

## GitHub Pages copy

`.github/workflows/pages.yml` publishes a static copy of the front end to
<https://aanasakhtar.github.io/fyp-actor-detection-forensics/> on every push to `main` that touches the prototype
or `configs/`. GitHub Pages only serves files, so that copy **cannot run SCRFD, ArcFace or GenD**:

* Without a server it runs as a **static demo**. The fictional sample profiles, licence terms, thresholds and model
  descriptions come from `demo-data.json`, which `prototype/scripts/build_static_site.py` generates from the backend
  code (`db._seed`, `settings`, `analysis.STAGES`, the model registry). Every model shows as unavailable, and a
  submitted video becomes a case whose stages are all *unavailable* with no findings. Reference photos cannot be
  enrolled. Profiles, requests, terms and review decisions are saved in the visitor's browser (`localStorage`) only;
  the video file itself is never read or uploaded.
* **Connect a local server** (banner at the top) points the page at a prototype running on your own machine, so
  the real pipeline runs there and its results show on the Pages site. Start the server with the Pages origin allowed:

  ```bash
  FYP_CORS_ORIGINS=https://aanasakhtar.github.io ./prototype/run.sh
  ```

  then enter `http://127.0.0.1:8000` and press **Connect**. Uploaded videos and photos go only to that server. Chrome,
  Edge and Firefox allow an https page to call `http://127.0.0.1`; Chrome may ask to allow local network access.
  Safari blocks it, so use `http://127.0.0.1:8000` directly there. **Disconnect** returns to the static demo.

One-time setup (repository admin): **Settings → Pages → Build and deployment → Source: GitHub Actions**. Then run
*Actions → Deploy prototype to GitHub Pages → Run workflow*, or push to `main`.

Build and preview locally:

```bash
pip install numpy pyyaml
python prototype/scripts/build_static_site.py --out _site
python -m http.server -d _site 8080     # open http://127.0.0.1:8080
```

The published site contains only the front-end files and `demo-data.json`: no videos, face images, reference
photos, evidence frames or model outputs.

## Access password (required before exposing the server publicly)

Without a password the server lets anyone who can reach it see and change actor profiles, reference photos,
evidence frames and cases. That is fine on `127.0.0.1`, but **not** behind a public tunnel such as Tailscale Funnel
or Cloudflare Tunnel. Start the server with a password of at least 12 characters:

```powershell
# Windows (PowerShell), before starting uvicorn
$env:FYP_ACCESS_PASSWORD = "<a long passphrase you share only with reviewers>"
$env:FYP_CORS_ORIGINS    = "https://aanasakhtar.github.io"
```

```bash
# Linux / macOS
FYP_ACCESS_PASSWORD='<long passphrase>' FYP_CORS_ORIGINS=https://aanasakhtar.github.io ./prototype/run.sh
```

Then, on the GitHub Pages copy, **Connect a local server** with the public address (for example the Funnel URL)
and sign in with that password. Opening the server's own address directly shows the same sign-in screen.

What it protects (`prototype/backend/auth.py`):

* Every `/api/...` route, every `/media/...` file (reference photos, evidence frames), uploaded videos and the
  FastAPI docs need a session token. Only `/api/auth/status`, `/api/auth/login` and the page files
  (`index.html`, `app.js`, `styles.css`, which hold no data) are public.
* Signing in returns a token valid for `FYP_SESSION_HOURS` (default 12). The page keeps it for that browser tab only
  (`sessionStorage`) and sends it as `Authorization: Bearer ...`. Images and videos cannot send headers, so media
  links carry the same token as `?access=...`; API routes never accept it that way.
* Tokens are signed with a key derived from the password and a random secret in `FYP_DATA_DIR/.session_secret`.
  Changing the password, or deleting that file, signs everyone out. The password is never written to disk.
* After 10 wrong passwords in 5 minutes, sign-in is refused for everyone for the rest of that window. The limit is
  server-wide because a tunnel makes every visitor look like `127.0.0.1`.
* Protected responses are sent with `Cache-Control: private, no-store` and `Referrer-Policy: no-referrer`.

Limits: it is one shared password, not user accounts or roles, and it does not log who did what (the reviewer name
on a case is still typed in by hand). uvicorn's access log on the server machine records media URLs, including
their `?access=` token. With `FYP_CORS_ORIGINS` set and no password, the server prints a warning when it starts.

## Required software and model files

| Component | Used for | Software | Model files (loaded / downloaded on first run) |
|---|---|---|---|
| **SCRFD 10G KPS** | Face detection & 5 landmarks | `insightface`, `onnxruntime`, `opencv-python-headless` | `~/.insightface/models/buffalo_l/det_10g.onnx` (`buffalo_l` pack, ~280 MB zip) |
| **ArcFace R50** | Identity embeddings (512-d) | same | `~/.insightface/models/buffalo_l/w600k_r50.onnx` (same pack) |
| **GenD PE-L (default w/ Temporal Head)** | Penultimate features & frame scores | `torch`, `transformers`, `timm`, `safetensors`, `huggingface_hub` | Hugging Face `yermandy/GenD_PE_L` (~2.5 GB total in HF cache; falls back to `yermandy/GenD_CLIP_L_14` if temporal head disabled) |
| **Stage-1 `P3_Temporal_PE`** | Temporal BiGRU compression-robust forensics | `torch` | `weights/p3_temporal_pe.pt` (3.5 MB checkpoint, `T* = 0.9564`, trained on 4,320 videos) |
| **Stage-2 `Skyra-RL` (opt-in GPU)** | Full-scene VLM verification & no-face AI screening | `torch` (CUDA ≥ 12 GB), `transformers>=4.49.0`, `qwen-vl-utils`, `bitsandbytes` | Hugging Face `JoeLeelyf/Skyra-RL` (4-bit NF4, 16 frames, 1024 tokens) |

> **DINOv3 Permanently Disabled (`dinov3_vitl16` Blocked):** `facebook/dinov3-vitl16-pretrain-lvd1689m` is gated and the
> upstream loader falls back silently to `facebook/dinov2-large` with 437 mismatched checkpoint tensors. The prototype
> explicitly blocks `dinov3_vitl16` / `dinov3` in `prototype/backend/models.py` and never loads it.

Network: first run needs `github.com` (InsightFace pack) and `huggingface.co` (GenD / Skyra-RL). After caching,
inference runs offline. `HF_HUB_DISABLE_XET=1` makes `huggingface_hub` use plain HTTPS if proxy stalls occur.

Licences: the InsightFace `buffalo_l` weights are for non-commercial research use (see `docs/MODEL_AVAILABILITY.md`).

### Paste-a-link downloads

The **Paste a link** option on the Monitoring page makes the analysis server download the video, then run the
same pipeline as an upload. The video is saved to `prototype/data/videos` first, because frames are sampled with
random access and the case page plays the video next to its evidence frames.

| Download method | Used for | Needs |
|---|---|---|
| **Direct file link** | A link that is itself a video file (`.mp4 .webm .mov .mkv .avi .m4v`, or a `video/*` response) | `requests` |
| **yt-dlp** | A page on YouTube, Vimeo, Instagram, TikTok, X, Facebook and the [other sites yt-dlp supports](https://github.com/yt-dlp/yt-dlp/blob/master/supportedsites.md) | `pip install -U "yt-dlp[default]"` |
| **Automatic** (default) | Direct for file links, yt-dlp for everything else | both |

For YouTube, yt-dlp also needs a JavaScript runtime on `PATH` to solve YouTube's player challenges. Install
[Deno](https://deno.com) (recommended; `winget install DenoLand.Deno` on Windows, `brew install deno` on macOS),
or have Node.js 20+ or Bun installed; the server passes whichever it finds to yt-dlp. Install
[ffmpeg](https://ffmpeg.org) too (`winget install Gyan.FFmpeg`, `brew install ffmpeg`): without it yt-dlp can only
take a single-file format, which on YouTube is usually 360p. **Models and intake** shows what this machine has.

YouTube changes often and yt-dlp follows it, so if YouTube links start failing, update first:
`pip install -U "yt-dlp[default]"`. No cookies or account credentials are given to yt-dlp, so private,
age-restricted or members-only videos fail with a clear message on the case page. Title, publisher, source ID,
upload date, length and view count are filled in from the platform when the form leaves them empty.

Only fetch videos you are permitted to process for this research. A failed download marks the case as failed with
the reason, and no findings are shown. **Run again** retries the download.

## Settings (environment variables)

| Variable | Default | Meaning |
|---|---|---|
| `FYP_DATA_DIR` | `prototype/data` | SQLite database, uploaded videos, reference photos, evidence images |
| `FYP_INGEST_ROOTS` | `prototype/data/incoming` | Folders a scraper may reference with `media_path` (`:`-separated on Linux/macOS, `;` on Windows) |
| `FYP_GEND_BACKBONE` | `perception_encoder` if `weights/p3_temporal_pe.pt` exists, else `clip_vit_l14` | GenD backbone (`dinov3_vitl16` / `dinov3` is explicitly blocked) |
| `FYP_GEND_DEVICE` | auto (cuda, then mps, then cpu) | Force e.g. `cpu` |
| `FYP_DISABLE_GEND` | `0` | `1` skips Stage-1 GenD (useful on low-disk laptops); shown as `disabled`, never as a score |
| `FYP_TEMPORAL_HEAD_PATH` | `weights/p3_temporal_pe.pt` | Path to trained `TemporalConsistencyHead` checkpoint (`T* = 0.9564`) |
| `FYP_DISABLE_TEMPORAL_HEAD` | `0` | `1` forces legacy frame-averaged GenD instead of `P3_Temporal_PE` |
| `FYP_ENABLE_SKYRA` | `0` | `1` enables Stage-2 `Skyra-RL` verification when Stage 1 is below `T*` or no faces are found (requires CUDA ≥ 12 GB) |
| `FYP_SKYRA_4BIT` | `1` | Load `Skyra-RL` in 4-bit NF4 (`1`) or FP16 (`0`) |
| `FYP_SKYRA_FRAMES` | `16` | Uniform frames sampled for `Skyra-RL` |
| `FYP_SKYRA_MAX_TOKENS` | `1024` | Max generation tokens for `Skyra-RL` reasoning + verdict. At `512`, long multi-scene clips can end mid-reasoning with no `<answer>`, so Stage 2 reports a failure |
| `FYP_MAX_FRAMES` | `32` (from `configs/dataset.yaml`) | Max sampled frames per video (2 fps up to this cap) |
| `FYP_MAX_UPLOAD_MB` | `500` | Upload size limit, also applied to videos fetched from a link |
| `FYP_LINK_MAX_DURATION_SEC` | `1200` | Longest video yt-dlp will fetch from a link (20 minutes) |
| `FYP_LINK_ALLOW_PRIVATE` | `0` | `1` lets links point at `localhost` or the local network. Off by default, because the server fetches the link itself |
| `FYP_ACCESS_PASSWORD` | unset | Shared password (12+ characters) required for every API route and media file. Unset means no login. See *Access password* |
| `FYP_SESSION_HOURS` | 12 | How long a sign-in lasts |
| `FYP_CORS_ORIGINS` | unset | Comma-separated browser origins allowed to call this server from another site, e.g. `https://aanasakhtar.github.io` for the GitHub Pages copy. Unset means same origin only |
| `HF_TOKEN` | unset | Only needed for gated Hugging Face models |

## How a video is analysed (6 Stages)

`prototype/backend/analysis.py` orchestrates the repository modules directly:

1. **Read (`VideoReader.sample_uniform`):** 2 fps, up to 32 frames.
2. **Detect & Track (`SCRFDDetector` + `_detect_with_padding` + `IoUFaceTracker`):** Runs SCRFD per sampled frame with automatic 25% border-replicate padding fallback on tight/small frames (`min(h, w) <= 640`), then groups detections via IoU tracking.
3. **Identity & Cross-Cut Track Merge (`ArcFaceEncoder` + `_merge_reid_tracks`):** Computes 512-d L2-normalized embeddings from 5-point aligned crops, merges temporally non-overlapping tracks broken by shot cuts/motion when mean ArcFace similarity `>= 0.55`, and matches tracks against consenting actors' reference prototypes (`match >= 0.45`, `uncertain >= 0.35`).
4. **Stage-1 Forensics (`GenD PE-L` + `P3_Temporal_PE`):** For matched/uncertain actor tracks, extracts 224x224 5-point crops (`align_face_gend`, scale 1.3), computes penultimate `PE-L` embeddings + frame logits + 11 geometric/delta temporal cues + SCRFD quality weights, and scores the full track via `TemporalConsistencyHead` (`T* = 0.9564`). High-confidence fakes (`p >= T*`) exit here immediately (`Stage1_P3_Temporal_PE`). Falls back cleanly to frame-averaged GenD if `temporal_head` is disabled.
5. **Stage-2 VLM Verification (Selective `Skyra-RL`):** Triggered only when a matched track scores below `T*` (uncertain / compressed) OR when zero faces are found in the clip (full-scene AI check), fusing predictions with `combine_cascade_prediction`. When `FYP_ENABLE_SKYRA=0` (default on CPU laptops), this stage is clearly marked `disabled` without failing the job.
6. **Evidence:** Saves annotated frames, face crops, and GenD input crops for up to three frames per track: clearest detection, highest identity similarity, and highest manipulation score.

### Guarding against silent fallbacks

The repository notebook wrappers fall back quietly when a model is missing (`SCRFDDetector` returns no faces, `ArcFaceEncoder` returns `None`, `BaseGenDDetector.predict_crops` returns `0.0`). `prototype/backend/models.py` therefore:

* blocks `dinov3_vitl16` / `dinov3` before loading;
* verifies every GenD checkpoint tensor matches the loaded state dict before allowing scoring;
* runs forward smoke tests on SCRFD, ArcFace, GenD, and `TemporalConsistencyHead`;
* marks any missing or disabled stage explicitly (`unavailable` / `disabled`) rather than reporting `0.0`.

## Limitations Addressed vs. Remaining Scope

### Technical limitations addressed in this integration
* **Cut/motion track fragmentation:** `_merge_reid_tracks` automatically reunites non-overlapping face tracks of the same person across camera cuts using ArcFace cosine similarity (`>= 0.55`).
* **Tightly cropped / small-frame faces missed by SCRFD:** `_detect_with_padding` retries empty detections on small frames (`<= 640 px`) with 25% border-replicate padding and maps landmarks back to frame coordinates.
* **Uncalibrated GenD scores on compressed social-media video:** Replaced legacy uncalibrated frame averaging with `P3_Temporal_PE` (trained with Twin-View compression consistency + temporal deltas and calibrated via macro-domain Youden `T* = 0.9564`).
* **Full-scene AI videos with no detected faces:** Added Stage-2 `Skyra-RL` routing so zero-face clips and sub-threshold tracks can escalate to full-scene VLM verification instead of unconditionally stopping at Stage 1.

### Remaining prototype scope & constraints
* Faces completely between 2 fps sampled frames or in extreme profile poses may still be missed; "no faces found" triggers Stage-2 AI screening (when `FYP_ENABLE_SKYRA=1`) rather than assuming an actor is absent.
* **Stage-2 `Skyra-RL` requires a CUDA GPU (≥12 GB VRAM):** On CPU-only laptops `FYP_ENABLE_SKYRA` defaults to `0` (`disabled`), so only Stage-1 forensics run locally.
* Marketplace data (profiles, offers, agreements, requests) is stored locally in SQLite without user accounts, auth roles, payments, or external notifications. Access can be limited with one shared password (`FYP_ACCESS_PASSWORD`).
* One analysis job runs at a time in a background thread (jobs persist across server restarts).

## Continuous integration

`.github/workflows/tests.yml` runs on every pull request and push to `main`:

* **Core pipeline tests**: `python -m pytest tests -q`
* **Prototype tests**: `python -m pytest prototype/tests -q` (models mocked) and a syntax check of `app.js`

`.github/workflows/pages.yml` builds and deploys the static GitHub Pages copy (see above).
* **Scraper tests**: `scraper/` tests against PostgreSQL 16 (Apify and downloads mocked)

The **real-model smoke test** (`prototype/tests/test_model_smoke.py`) is skipped by default and can be triggered manually from GitHub Actions (*Tests → Run workflow → model smoke*).

## Connecting the scraper

The collector in `scraper/` (YouTube via yt-dlp, Instagram and Facebook via Apify) posts downloaded videos to `POST /api/ingest` via `scraper/collector/send_to_analysis.py` and writes case IDs/outcomes back to PostgreSQL:

```bash
FYP_INGEST_ROOTS="$PWD/scraper/video_storage" ./prototype/run.sh      # repository root
cd scraper
python -m database.create_tables
python -m collector.discover "actor name" -p youtube instagram facebook
python -m collector.admin download --all
python -m collector.send_to_analysis run --wait
```

A scraper can also skip the download and hand over the link: `POST /api/ingest` with `media_url` in place of
`media_path`, and the server fetches it with the same direct / yt-dlp downloader as the Paste a link option.

See [docs/SCRAPER_ADAPTER.md](docs/SCRAPER_ADAPTER.md) for the full ingestion contract.
