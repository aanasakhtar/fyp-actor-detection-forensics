# Actor capture pipeline (YouTube): v0.2

A focused crawler for **10–20 onboarded actors**. Every day it finds new YouTube videos of each actor and
keeps only the ones where the actor's face really appears. Each kept video is labelled real / fake / unknown
and handed to the deepfake AI pipeline. It runs unattended and recovers from failures on its own.

Demo actors (simulated as onboarded): **Hania Aamir**, **Mahira Khan**, **Fawad Khan**.

## Where everything is stored

| What | Where | Notes |
|---|---|---|
| **Media**: video files, evidence frames | `CAPTURE_STORAGE=local` (default): `capture_data/media/` on disk · `gdrive`: Google Drive folder "FYP Capture Media" · `s3`: S3/R2/MinIO bucket | keys `videos/<actor>/<youtube_id>.mp4`, `evidence/<actor>/<youtube_id>/frame_*.jpg` (`capture/storage.py`) |
| **Metadata**: actors, aliases, channels, videos, face scores, runs | **PostgreSQL** (`DATABASE_URL`). With no URL set it uses a local SQLite file (laptop/tests) | `capture/db.py`. Same code for both |
| **Labels** | Postgres table `labels`: one row per label, full history | `weak` (automatic: title/channel/keywords) · `model` (AI verdict + p(fake) + stage) · `human` (reviewer) |
| **Final label** | `videos.label` + `videos.label_source` | **human > model > weak**. An "uncertain" model verdict does not override the weak label |
| Reference photos | `capture/actors/<id>/references/images/` (mounted volume on the server) | face gallery cache in `capture_data/reference_cache/` |

**Access for the other pipelines.** Everything goes through the REST API below. Anas's AI worker pulls the
queue, downloads `file_url`, and posts verdicts back. Haris's frontend reads actors, videos, labels and
evidence. They can also connect to Postgres directly with a read-only role (uncomment the `ports` line in
docker-compose). The export (`/api/dataset/export?format=csv`) gives the weak, model, human and final labels
in separate columns, so the model can be evaluated against weak/human labels without circularity.

## How a media file is tied to its actor and labels

```
FYP Capture Media/                        (Google Drive, or capture_data/media/ on disk: same layout)
├── videos/
│   ├── hania-aamir/   dQw4w9WgXcQ.mp4   abc123XYZ00.mp4 ...
│   ├── mahira-khan/   ...
│   └── fawad-khan/    ...
└── evidence/
    └── hania-aamir/dQw4w9WgXcQ/   frame_0_12.0s.jpg  frame_1_15.0s.jpg ...
```

* **Folder = actor.** File name = YouTube video id, which is unique.
* **Postgres row ↔ file:** `videos.actor_id` + `videos.source_video_id` give the path. `videos.storage_key` holds the
  path and `videos.storage_ref` holds the **Drive file id**, so the API can fetch it and `drive_url` opens it.
  Each Drive file also carries hidden properties `{actor_id, youtube_id}`.
* **Labels are not folders.** A label can change (weak → model → human), so it lives in Postgres (`labels`
  table + `videos.label`), not in the file name. To get "all fake videos of Hania", query the API
  (`/api/actors/hania-aamir/videos?label=fake`) or the CSV export, which lists each file's path, Drive id and labels.

## Google Drive setup (Windows, one time, about 10 minutes)

1. Go to <https://console.cloud.google.com>, create a project (for example "fyp-capture").
2. **APIs & Services → Library →** enable **Google Drive API**.
3. **Google Auth Platform / OAuth consent screen:** choose *External*, fill in the app name and your email,
   and add your Gmail under **Test users**.
4. **Clients → Create client → Desktop app → Download JSON.** Save it as
   `capture_data\gdrive_client_secret.json` inside the repo.
5. `pip install google-api-python-client google-auth-oauthlib`
6. `python -m capture.cli gdrive-auth`. A browser opens. Sign in and allow access. This creates
   `capture_data\gdrive_token.json` and the folder **FYP Capture Media** in your Drive.
7. `set CAPTURE_STORAGE=gdrive` (or add it to your environment), then run the pipeline as usual.

The app only gets the `drive.file` permission, so it can see **only the files and folders it created**, not the
rest of your Drive. Share the "FYP Capture Media" folder with Anas and Haris from Drive if they need it.
While the Google app is in *Testing* mode, the sign-in expires after 7 days. Re-run `gdrive-auth` when that
happens, or publish the app on the consent screen. Downloads are first written to `capture_data\work\` and then
uploaded. A local cache copy stays there so the dashboard plays videos without downloading them again.

## How it works

```
actor registry (DB): name, aliases (incl. Urdu), official channels, trusted channels, queries, reference media
        │  enroll: SCRFD + ArcFace (src/pipeline) -> 512-d gallery, outliers removed, contact sheet
        ▼
TRACK A  official channels   RSS feed every run (free, rarely blocked) + one-time yt-dlp backfill
                             of videos / shorts / live archives
TRACK B  appearance search   yt-dlp "ytsearchN:" per real-intent and fake-intent query
        ▼
METADATA  relevance + weak label + filters: too long, irrelevant, explicit (never downloaded),
          news reports / reactions / news channels / real-vs-fake comparisons (excluded)
DEDUP     on YouTube id per actor; each video stores first-seen time, track and run_id
        ▼
DOWNLOAD QUEUE  rate limited (CAPTURE_REQUEST_PAUSE_SEC), <=720p, first 120 s, <=200 MB
          transient error -> automatic retry with backoff 15 min, 45 min, 2h15 (max 4 attempts)
          private/removed/age-locked -> media_unavailable (not retried)
          "confirm you're not a bot" -> run stops early, unfinished work stays queued for next run
        ▼
FACE CHECK  1 frame/s (max 40) -> cosine vs gallery: confirmed (>=2 frames >=0.45 or one >=0.55),
            uncertain, not_present, no_face, split_screen (actor twice in one frame = comparison video)
        ▼
AI HAND-OFF  confirmed -> /api/analysis/queue -> verdict posted back -> model label
```

## Daily scheduler

```bash
python -m capture.cli scheduler            # long-running; runs every day at CAPTURE_SCHEDULE_AT (03:00)
python -m capture.cli run-daily            # one run and exit (Windows Task Scheduler / cron)
python -m capture.cli runs                 # run log: start, end, status, new videos, errors
```

Each run is a row in `runs` with per-actor counts and errors. A failing actor never stops the others.
If the machine was off and the last daily run is more than 26 h old, a run starts right away on boot.
A run that died mid-way is closed as `failed` (no heartbeat for 3 h), and its queue simply continues.
"New since last run" is `GET /api/videos?new=true` (or the checkbox on the monitor page).

## Settings file (.env)

Copy `capture/.env.example` to the **repo root** as `.env`. Every command reads it, so you don't need `set ...`
in each new terminal. Real environment variables still win.

## Fixing / adding videos by hand

```bash
python -m capture.cli submit hania-aamir https://youtu.be/LQIG30AqMH0 --label fake   # download + face check now
python -m capture.cli retry                      # re-try every failed download now
python -m capture.cli retry --ids 118 120        # force these videos through (any status, e.g. filtered_out)
python -m capture.cli label 118 fake             # human label (wins over weak/model)
```

If ffmpeg crashes while cutting clips (seen on Windows), the downloader automatically falls back to a full
download, and then to a single-file download that needs no ffmpeg at all.

## Setup on a laptop (SQLite, nothing else to install)

```bash
pip install -r capture/requirements.txt          # + ffmpeg (winget install Gyan.FFmpeg)
# reference photos: 5-10 clear face photos per actor in capture/actors/<id>/references/images/
python -m capture.cli enroll --all               # check capture_data/reference_cache/<id>/contact_sheet.jpg
python -m capture.cli channel add hania-aamir @<her_official_handle>    # optional, enables Track A
python -m capture.cli run-daily
python -m capture.cli serve                      # http://127.0.0.1:8000 (monitor page), /docs (Swagger)
```

To use Postgres locally as well: `set DATABASE_URL=postgresql://user:pass@localhost:5432/capture`.

## Server deployment (Docker: Postgres + API + scheduler)

```bash
cd capture/deploy
cp .env.example .env          # set POSTGRES_PASSWORD, TZ, CAPTURE_PUBLIC_BASE_URL
touch cookies.txt             # leave empty, or put YouTube cookies here (see below)
docker compose up -d --build
docker compose logs -f scheduler
docker compose exec api python -m capture.cli enroll --all
```

`restart: unless-stopped` brings crashed services back. Postgres data, media and face models live in named
volumes. **YouTube often blocks data-centre IPs.** If the run log says "confirm you're not a bot", export
cookies from a logged-in browser into `capture/deploy/cookies.txt` and set `YTDLP_COOKIES=/app/cookies.txt`,
or run the crawler from a home or university network. Test this early on the server.

## API

Existing endpoints are unchanged. New ones are marked ★.

| Method | Path | Use |
|---|---|---|
| GET | `/api/health` | db type, storage type, last run |
| GET/POST | `/api/actors` | list (with channels + stats) / onboard `{name, aliases[], official_channels[{handle\|channel_id}], ...}` |
| GET / ★PATCH | `/api/actors/{id}` | profile / edit aliases, queries, keywords, `active` |
| ★GET/POST/DELETE | `/api/actors/{id}/channels[/{row}]` | channel registry `{kind: official\|trusted, handle, channel_id, name}` |
| GET | `/api/actors/{id}/photo` · POST `/references` · POST `/enroll` · GET `/references/contact-sheet` | reference media |
| POST | `/api/actors/{id}/capture` | run both tracks for one actor → `{job_id}` |
| ★GET/POST | `/api/runs` · GET `/api/runs/latest` | run log / start a full crawl now |
| GET | `/api/jobs/{id}` | background job status |
| GET | `/api/videos` · `/api/actors/{id}/videos` `?label=&status=&track=&★new=true&★since=ISO` | videos with final label, ★`labels` per kind, face result, AI result, evidence URLs, ★`is_new` |
| GET | `/api/videos/{id}` · `/file` · `/evidence/{n}` | media (local file or S3 redirect) |
| ★GET | `/api/videos/{id}/labels` | full label history + final |
| PATCH | `/api/videos/{id}/label` | human label `{label, note, reviewer}` (always wins; `label_source` = `human`) |
| POST | `/api/submissions` | user-submitted link `{actor_id, url}` |
| GET | `/api/analysis/queue` | **AI**: confirmed videos without a verdict (`file_url`, `callback_url`) |
| POST | `/api/videos/{id}/analysis` | **AI**: `{verdict: fake\|real\|uncertain, fake_score, stage, model, details}` → also a model label |
| GET | `/api/dataset/summary` · `/api/dataset/export?format=csv` | counts / manifest |

Changes from v0.1 for API users: `label_source` values are now `weak:<rule>`, `model:<stage>` or `human`
(it used to be `official_channel`, `metadata` or `manual`). Each video also has a `labels` object.

## Config (env vars, `capture/config.py`)
`DATABASE_URL`, `CAPTURE_STORAGE` (local|s3), `CAPTURE_MEDIA_ROOT`, `CAPTURE_S3_BUCKET`, `CAPTURE_S3_ENDPOINT_URL`,
`CAPTURE_SCHEDULE_AT` (03:00), `CAPTURE_MAX_DOWNLOADS_PER_ACTOR` (10), `CAPTURE_RESULTS_PER_QUERY` (8),
`CAPTURE_REQUEST_PAUSE_SEC` (2), `CAPTURE_MAX_ATTEMPTS` (4), `CAPTURE_RETRY_BASE_SEC` (900),
`CAPTURE_BACKFILL_LIMIT` (30), `CAPTURE_MAX_DURATION_SEC` (600), `CAPTURE_CLIP_SECONDS` (120),
`CAPTURE_MATCH_THRESHOLD` (0.45), `YTDLP_COOKIES` / `YTDLP_BROWSER`, `AI_PIPELINE_URL`, `CAPTURE_PUBLIC_BASE_URL`.

## Tests
`python -m pytest capture/tests -q` runs offline with fake YouTube, face models and Drive (14 tests).
To also run them against Postgres: `set CAPTURE_TEST_DATABASE_URL=postgresql://...` (23 tests).
