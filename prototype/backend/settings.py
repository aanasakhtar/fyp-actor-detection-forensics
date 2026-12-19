"""
Prototype settings.

Decision thresholds are read from the repository's own YAML configs
(configs/arcface.yaml, configs/gend.yaml, configs/scrfd.yaml, configs/dataset.yaml)
so the interface shows the same values the pipeline was configured with.
Nothing here is a calibrated benchmark result.
"""

import os
from pathlib import Path

import yaml

PROTOTYPE_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = PROTOTYPE_DIR.parent
SRC_DIR = REPO_ROOT / "src"
CONFIG_DIR = REPO_ROOT / "configs"
FRONTEND_DIR = PROTOTYPE_DIR / "frontend"

DATA_DIR = Path(os.environ.get("FYP_DATA_DIR", PROTOTYPE_DIR / "data")).resolve()
DB_PATH = DATA_DIR / "prototype.sqlite3"
VIDEO_DIR = DATA_DIR / "videos"
REFERENCE_DIR = DATA_DIR / "references"
EVIDENCE_DIR = DATA_DIR / "evidence"

# Directories a scraper/adapter may point at with `media_path`. Paths outside
# these roots are refused, so the API cannot be used to read arbitrary files.
# Separate several roots with os.pathsep (":" on macOS/Linux).
INGEST_ROOTS = [
    Path(p).expanduser().resolve()
    for p in os.environ.get("FYP_INGEST_ROOTS", str(DATA_DIR / "incoming")).split(os.pathsep)
    if p.strip()
]

ALLOWED_VIDEO_EXT = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v"}
ALLOWED_IMAGE_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
MAX_UPLOAD_MB = int(os.environ.get("FYP_MAX_UPLOAD_MB", "500"))

# Paste-a-link intake (prototype/backend/fetch.py). The size limit is FYP_MAX_UPLOAD_MB.
LINK_MAX_DURATION_SEC = int(os.environ.get("FYP_LINK_MAX_DURATION_SEC", "1200"))
# The server downloads the link itself, so links to localhost / the local network are refused unless allowed.
LINK_ALLOW_PRIVATE = os.environ.get("FYP_LINK_ALLOW_PRIVATE", "0") == "1"

# Browser origins allowed to call this server from another site, e.g. the GitHub Pages copy
# of the front end: FYP_CORS_ORIGINS=https://<owner>.github.io  (comma-separated). Empty = same origin only.
CORS_ORIGINS = [o.strip().rstrip("/") for o in os.environ.get("FYP_CORS_ORIGINS", "").split(",") if o.strip()]


def _load_yaml(name: str) -> dict:
    path = CONFIG_DIR / name
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


SCRFD_CFG = _load_yaml("scrfd.yaml")["scrfd"]
ARCFACE_CFG = _load_yaml("arcface.yaml")["arcface"]
GEND_CFG = _load_yaml("gend.yaml")["gend"]
DATASET_CFG = _load_yaml("dataset.yaml")["dataset"]

# Explicit blocklist: DINOv3 falls back to gated DINOv2 with 437 mismatched tensors.
BLOCKED_GEND_BACKBONES = {"dinov3_vitl16", "dinov3"}

WEIGHTS_DIR = REPO_ROOT / "weights"
TEMPORAL_HEAD_PATH = Path(os.environ.get("FYP_TEMPORAL_HEAD_PATH", WEIGHTS_DIR / "p3_temporal_pe.pt"))
DISABLE_TEMPORAL_HEAD = os.environ.get("FYP_DISABLE_TEMPORAL_HEAD", "0") == "1"
ENABLE_SKYRA = os.environ.get("FYP_ENABLE_SKYRA", "0") == "1"
SKYRA_4BIT = os.environ.get("FYP_SKYRA_4BIT", "1") == "1"
SKYRA_FRAMES = int(os.environ.get("FYP_SKYRA_FRAMES", "16"))
# 1024, the detector's own default: at 512 Skyra-RL can run out of tokens mid-reasoning on long,
# multi-scene clips and never write its <answer>, which leaves Stage 2 without a verdict.
SKYRA_MAX_TOKENS = int(os.environ.get("FYP_SKYRA_MAX_TOKENS", "1024"))

# Remote GPU forensics server (e.g., Kaggle T4 via cloudflared tunnel).
# Set FYP_REMOTE_GPU_URL to offload BOTH Stage 1 (GenD PE-L + P3_Temporal_PE)
# and Stage 2 (Skyra-RL), or override individually with FYP_STAGE1_API_URL / FYP_SKYRA_API_URL.
REMOTE_GPU_URL = os.environ.get("FYP_REMOTE_GPU_URL", "").strip().rstrip("/")
REMOTE_STAGE1_URL = os.environ.get("FYP_STAGE1_API_URL", REMOTE_GPU_URL).strip().rstrip("/")
REMOTE_SKYRA_URL = os.environ.get("FYP_SKYRA_API_URL", REMOTE_GPU_URL).strip().rstrip("/")
REMOTE_API_KEY = os.environ.get("FYP_REMOTE_API_KEY", "").strip()
REMOTE_STAGE1_TIMEOUT = int(os.environ.get("FYP_REMOTE_STAGE1_TIMEOUT", "120"))
REMOTE_SKYRA_TIMEOUT = int(os.environ.get("FYP_REMOTE_SKYRA_TIMEOUT", "300"))

# GenD backbone: prefer perception_encoder whenever P3_Temporal_PE weights are present
# OR a remote GPU Stage-1 endpoint is configured, unless explicitly overridden.
if "FYP_GEND_BACKBONE" in os.environ:
    GEND_BACKBONE = os.environ["FYP_GEND_BACKBONE"]
elif (not DISABLE_TEMPORAL_HEAD) and (TEMPORAL_HEAD_PATH.exists() or bool(REMOTE_STAGE1_URL)):
    GEND_BACKBONE = "perception_encoder"
else:
    GEND_BACKBONE = GEND_CFG["selected_default_backbone"]

# Set FYP_DISABLE_GEND=1 to skip the alteration stage (e.g. on a laptop
# without the GenD weights). The interface then shows the
# stage as unavailable rather than inventing a score.
DISABLE_GEND = os.environ.get("FYP_DISABLE_GEND", "0") == "1"

THRESHOLDS = {
    "face_detection_min_confidence": float(SCRFD_CFG["confidence_threshold"]),
    "identity_match": float(ARCFACE_CFG["decision_thresholds"]["match_threshold"]),
    "identity_uncertain_lower": float(ARCFACE_CFG["decision_thresholds"]["uncertain_lower_bound"]),
    "alteration_decision": float(GEND_CFG["inference"]["decision_threshold"]),
    "alteration_uncertainty_margin": float(GEND_CFG["inference"]["uncertainty_margin"]),
    "alteration_aggregation": GEND_CFG["inference"]["aggregation_method"],
    "alteration_trim_ratio": float(GEND_CFG["inference"]["aggregation_percentile"]),
    "stage1_temporal_threshold": 0.9564,
    "stage2_skyra_threshold": 0.50,
    "reid_track_merge_threshold": 0.55,
    "tracking_iou": float(SCRFD_CFG["tracking"]["iou_threshold"]),
    "tracking_max_lost_frames": int(SCRFD_CFG["tracking"]["max_lost_frames"]),
    "sampling_target_fps": float(DATASET_CFG["sampling"]["target_fps"]),
    "sampling_max_frames": int(os.environ.get("FYP_MAX_FRAMES", DATASET_CFG["sampling"]["max_frames_per_video"])),
    "min_reference_images": int(ARCFACE_CFG["gallery"]["min_reference_images"]),
    "max_reference_images": int(ARCFACE_CFG["gallery"]["max_reference_images"]),
}

THRESHOLD_SOURCES = {
    "face_detection_min_confidence": "configs/scrfd.yaml: scrfd.confidence_threshold",
    "identity_match": "configs/arcface.yaml: decision_thresholds.match_threshold",
    "identity_uncertain_lower": "configs/arcface.yaml: decision_thresholds.uncertain_lower_bound",
    "alteration_decision": "configs/gend.yaml: inference.decision_threshold",
    "alteration_uncertainty_margin": "configs/gend.yaml: inference.uncertainty_margin",
    "alteration_aggregation": "configs/gend.yaml: inference.aggregation_method",
    "stage1_temporal_threshold": "weights/p3_temporal_pe.pt metadata (frozen macro-domain Youden T*)",
    "stage2_skyra_threshold": "Stage-2 Skyra-RL default cutoff (0.50)",
    "reid_track_merge_threshold": "Cross-cut ArcFace ReID track merge cosine cutoff (0.55)",
    "sampling_target_fps": "configs/dataset.yaml: sampling.target_fps",
    "sampling_max_frames": "configs/dataset.yaml: sampling.max_frames_per_video (or FYP_MAX_FRAMES)",
}


def ensure_dirs() -> None:
    for d in (DATA_DIR, VIDEO_DIR, REFERENCE_DIR, EVIDENCE_DIR, *INGEST_ROOTS):
        d.mkdir(parents=True, exist_ok=True)
