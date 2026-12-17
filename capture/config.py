"""All settings for the capture pipeline. Every value can be overridden with an environment variable."""
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
CAPTURE_DIR = Path(__file__).resolve().parent


def _load_env_file(path):
    """KEY=VALUE lines from a .env file. Real environment variables always win."""
    try:
        lines = Path(path).read_text(encoding="utf-8-sig").splitlines()
    except OSError:
        return
    for line in lines:
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k, v = k.strip(), v.strip().strip('"').strip("'")
        if k and k not in os.environ:
            os.environ[k] = v


# Settings file so you don't need `set ...` in every new terminal:  <repo>/.env  (see capture/.env.example)
_load_env_file(os.getenv("CAPTURE_ENV_FILE", REPO_ROOT / ".env"))

# Where actor profiles (profile.json + references/) live. Each sub-folder is one onboarded actor.
ACTORS_DIR = Path(os.getenv("CAPTURE_ACTORS_DIR", CAPTURE_DIR / "actors"))
# Everything the pipeline produces: sqlite db, downloaded videos, evidence frames.
DATA_DIR = Path(os.getenv("CAPTURE_DATA_DIR", REPO_ROOT / "capture_data"))
# METADATA database. Set DATABASE_URL=postgresql://user:pass@host:5432/capture on the server.
# Without it, a local SQLite file is used (handy on a laptop / for tests).
DATABASE_URL = os.getenv("DATABASE_URL")
DB_PATH = Path(os.getenv("CAPTURE_DB", DATA_DIR / "capture.sqlite3"))

# MEDIA storage (video files + evidence frames). "local" = folder on disk, "s3" = any S3-compatible
# bucket (AWS S3, Cloudflare R2, MinIO). Keys look like videos/<actor>/<youtube_id>.mp4
STORAGE_BACKEND = os.getenv("CAPTURE_STORAGE", "local")
MEDIA_ROOT = Path(os.getenv("CAPTURE_MEDIA_ROOT", DATA_DIR / "media"))
S3_BUCKET = os.getenv("CAPTURE_S3_BUCKET")
S3_ENDPOINT_URL = os.getenv("CAPTURE_S3_ENDPOINT_URL")      # e.g. https://<account>.r2.cloudflarestorage.com
S3_PREFIX = os.getenv("CAPTURE_S3_PREFIX", "")
# Google Drive (CAPTURE_STORAGE=gdrive). OAuth "Desktop app" client file from Google Cloud Console;
# the token is created by `python -m capture.cli gdrive-auth`.
GDRIVE_CLIENT_SECRETS = os.getenv("CAPTURE_GDRIVE_CLIENT_SECRETS", str(DATA_DIR / "gdrive_client_secret.json"))
GDRIVE_TOKEN = os.getenv("CAPTURE_GDRIVE_TOKEN", str(DATA_DIR / "gdrive_token.json"))
GDRIVE_SERVICE_ACCOUNT_JSON = os.getenv("CAPTURE_GDRIVE_SERVICE_ACCOUNT_JSON")   # only for a Shared Drive
GDRIVE_FOLDER_ID = os.getenv("CAPTURE_GDRIVE_FOLDER_ID")                         # optional fixed root folder
GDRIVE_ROOT_NAME = os.getenv("CAPTURE_GDRIVE_ROOT_NAME", "FYP Capture Media")
VIDEOS_DIR = MEDIA_ROOT / "videos"
EVIDENCE_DIR = MEDIA_ROOT / "evidence"
WORK_DIR = DATA_DIR / "work"                      # scratch space when media goes to S3
REFERENCE_CACHE_DIR = DATA_DIR / "reference_cache"

# ---- Discovery ---------------------------------------------------------------------------
RESULTS_PER_QUERY = int(os.getenv("CAPTURE_RESULTS_PER_QUERY", "8"))
# Skip videos longer than this (seconds). Deepfake clips are mostly Shorts / short clips.
MAX_DURATION_SEC = int(os.getenv("CAPTURE_MAX_DURATION_SEC", "600"))
MIN_DURATION_SEC = int(os.getenv("CAPTURE_MIN_DURATION_SEC", "3"))
# Minimum metadata relevance (0..1) before a video is downloaded. Name in the title = 0.6.
MIN_RELEVANCE = float(os.getenv("CAPTURE_MIN_RELEVANCE", "0.35"))
MAX_DOWNLOADS_PER_RUN = int(os.getenv("CAPTURE_MAX_DOWNLOADS_PER_RUN", "20"))

# ---- Crawler behaviour (daily run) --------------------------------------------------------
REQUEST_PAUSE_SEC = float(os.getenv("CAPTURE_REQUEST_PAUSE_SEC", "2"))     # politeness between YouTube calls
MAX_DOWNLOADS_PER_ACTOR = int(os.getenv("CAPTURE_MAX_DOWNLOADS_PER_ACTOR", "10"))  # per daily run
MAX_ATTEMPTS = int(os.getenv("CAPTURE_MAX_ATTEMPTS", "4"))                 # download tries before giving up
RETRY_BASE_SEC = int(os.getenv("CAPTURE_RETRY_BASE_SEC", "900"))           # 15 min, 45 min, 2h15 ...
BACKFILL_LIMIT = int(os.getenv("CAPTURE_BACKFILL_LIMIT", "30"))            # per tab (videos/shorts/streams)
SCHEDULE_AT = os.getenv("CAPTURE_SCHEDULE_AT", "03:00")                   # daily run, local time of the server
# Bump this to force a run when the last successful run is older than this (catch-up after downtime).
CATCH_UP_AFTER_HOURS = int(os.getenv("CAPTURE_CATCH_UP_AFTER_HOURS", "26"))

# ---- Download ----------------------------------------------------------------------------
MAX_HEIGHT = int(os.getenv("CAPTURE_MAX_HEIGHT", "720"))
MAX_FILESIZE_MB = int(os.getenv("CAPTURE_MAX_FILESIZE_MB", "200"))
# Only keep the first N seconds of long videos (needs ffmpeg). 0 = keep the whole video.
CLIP_SECONDS = int(os.getenv("CAPTURE_CLIP_SECONDS", "120"))
COOKIES_FILE = os.getenv("YTDLP_COOKIES")          # optional, if YouTube asks to "confirm you're not a bot"
COOKIES_BROWSER = os.getenv("YTDLP_BROWSER")       # e.g. "chrome" / "firefox"

# ---- Face verification (same thresholds as configs/arcface.yaml) ---------------------------
FACE_MODEL_PACK = os.getenv("CAPTURE_FACE_MODEL_PACK", "buffalo_l")
SAMPLE_FPS = float(os.getenv("CAPTURE_SAMPLE_FPS", "1.0"))
MAX_SAMPLED_FRAMES = int(os.getenv("CAPTURE_MAX_FRAMES", "40"))
MATCH_THRESHOLD = float(os.getenv("CAPTURE_MATCH_THRESHOLD", "0.45"))
UNCERTAIN_THRESHOLD = float(os.getenv("CAPTURE_UNCERTAIN_THRESHOLD", "0.35"))
# A video counts as "actor present" when at least this many sampled frames match ...
MIN_MATCHED_FRAMES = int(os.getenv("CAPTURE_MIN_MATCHED_FRAMES", "2"))
# ... or a single frame matches very strongly.
STRONG_MATCH_THRESHOLD = float(os.getenv("CAPTURE_STRONG_MATCH_THRESHOLD", "0.55"))

# The actor's face matched twice in the same frame in this many frames => side-by-side
# real-vs-fake comparison video => excluded.
MIN_SPLIT_FRAMES = int(os.getenv("CAPTURE_MIN_SPLIT_FRAMES", "2"))

# ---- AI pipeline hand-off ------------------------------------------------------------------
# If set, verified videos are POSTed to this URL ({video_id, file_url, ...}). Otherwise the AI
# worker pulls from GET /api/analysis/queue and posts back to /api/videos/{id}/analysis.
AI_PIPELINE_URL = os.getenv("AI_PIPELINE_URL")
PUBLIC_BASE_URL = os.getenv("CAPTURE_PUBLIC_BASE_URL", "http://localhost:8000")


def ensure_dirs():
    for d in (DATA_DIR, MEDIA_ROOT, WORK_DIR, REFERENCE_CACHE_DIR, ACTORS_DIR):
        d.mkdir(parents=True, exist_ok=True)
