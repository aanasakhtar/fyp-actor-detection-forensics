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


def _load_yaml(name: str) -> dict:
    path = CONFIG_DIR / name
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


SCRFD_CFG = _load_yaml("scrfd.yaml")["scrfd"]
ARCFACE_CFG = _load_yaml("arcface.yaml")["arcface"]
GEND_CFG = _load_yaml("gend.yaml")["gend"]
DATASET_CFG = _load_yaml("dataset.yaml")["dataset"]

# GenD backbone. Defaults to the repository's `selected_default_backbone`
# (clip_vit_l14). Override with FYP_GEND_BACKBONE=perception_encoder, etc.
GEND_BACKBONE = os.environ.get("FYP_GEND_BACKBONE", GEND_CFG["selected_default_backbone"])

# Set FYP_DISABLE_GEND=1 to skip the alteration stage (e.g. on a laptop
# without the ~3 GB of GenD + CLIP weights). The interface then shows the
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
    "sampling_target_fps": "configs/dataset.yaml: sampling.target_fps",
    "sampling_max_frames": "configs/dataset.yaml: sampling.max_frames_per_video (or FYP_MAX_FRAMES)",
}


def ensure_dirs() -> None:
    for d in (DATA_DIR, VIDEO_DIR, REFERENCE_DIR, EVIDENCE_DIR, *INGEST_ROOTS):
        d.mkdir(parents=True, exist_ok=True)
