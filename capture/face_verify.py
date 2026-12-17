"""Face-similarity stage: is the onboarded actor actually in this video?

Re-uses the project's own model pipeline (src/pipeline): SCRFD 10G for detection, 5-point alignment,
and ArcFace w600k_r50 embeddings, with the same 0.45 / 0.35 thresholds as configs/arcface.yaml.

Two parts:
  * enroll_actor(): builds the actor's reference gallery from hand-picked images / reference videos.
  * verify_video(): samples frames from a downloaded video and compares every face to the gallery.
"""
import json
import sys
from pathlib import Path

import numpy as np

from capture import config

SRC = config.REPO_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


class FaceModelsUnavailable(RuntimeError):
    pass


# ---------------------------------------------------------------- backend
class InsightFaceBackend:
    """SCRFD + ArcFace from src/pipeline. Returns [(bbox, embedding, det_score)] per image."""

    def __init__(self):
        try:
            from pipeline.detection.scrfd_detector import SCRFDDetector
            from pipeline.recognition.arcface_encoder import ArcFaceEncoder
            from pipeline.preprocessing.face_alignment import align_face_5point
        except Exception as e:  # pragma: no cover - depends on install
            raise FaceModelsUnavailable(f"could not import src/pipeline face modules: {e}")
        self.detector = SCRFDDetector(model_pack=config.FACE_MODEL_PACK)
        self.encoder = ArcFaceEncoder(model_pack=config.FACE_MODEL_PACK)
        self.align = align_face_5point
        if self.detector._app is None or self.encoder._rec_model is None:
            raise FaceModelsUnavailable(
                "SCRFD/ArcFace not loaded. Install:  pip install insightface onnxruntime opencv-python  "
                "(models download to ~/.insightface on first run)")

    def faces(self, image_bgr):
        out = []
        for det in self.detector.detect_frame(image_bgr):
            crop = self.align(image_bgr, det.landmarks_5, 112)
            emb = self.encoder.extract_embedding(crop) if crop is not None else None
            if emb is not None:
                out.append((det.bbox.tolist(), emb, float(det.confidence)))
        return out


_BACKEND = None


def get_backend():
    global _BACKEND
    if _BACKEND is None:
        _BACKEND = InsightFaceBackend()
    return _BACKEND


def set_backend(backend):
    """Used by tests (and could be used to plug in a GPU service)."""
    global _BACKEND
    _BACKEND = backend


# ---------------------------------------------------------------- helpers
def _l2(v):
    v = np.asarray(v, dtype=np.float32)
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(n, 1e-9)


def _largest(faces):
    if not faces:
        return None
    return max(faces, key=lambda f: (f[0][2] - f[0][0]) * (f[0][3] - f[0][1]))


def sample_frames(video_path, fps=None, max_frames=None, start=0.0, end=None):
    """Yield (timestamp_sec, frame_bgr) sampled uniformly at `fps`."""
    import cv2
    fps = fps or config.SAMPLE_FPS
    max_frames = max_frames or config.MAX_SAMPLED_FRAMES
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open video {video_path}")
    native = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    duration = total / native if total else None
    stop = min(end, duration) if (end and duration) else (end or duration)
    if stop:
        n = max(1, min(max_frames, int((stop - start) * fps)))
        times = np.linspace(start, max(start, stop - 0.05), n)
    else:
        times = start + np.arange(max_frames) / fps
    for t in times:
        cap.set(cv2.CAP_PROP_POS_MSEC, float(t) * 1000.0)
        ok, frame = cap.read()
        if ok and frame is not None:
            yield float(t), frame
    cap.release()


# ---------------------------------------------------------------- gallery
def gallery_path(actor_id):
    return config.REFERENCE_CACHE_DIR / actor_id / "gallery.npz"


def load_gallery(actor_id):
    p = gallery_path(actor_id)
    if not p.exists():
        return None
    d = np.load(p)
    return {"embeddings": d["embeddings"], "prototype": d["prototype"]}


def build_gallery(embeddings, outlier_threshold=0.30):
    """Mean-normalised prototype (as in ActorReferenceGallery) after dropping outliers (other people)."""
    E = _l2(np.vstack(embeddings))
    proto = _l2(E.mean(axis=0))
    keep = (E @ proto) >= outlier_threshold
    if keep.sum() >= max(2, int(0.5 * len(E))):
        E = E[keep]
        proto = _l2(E.mean(axis=0))
    return E, proto, int((~keep).sum())


def enroll_actor(actor_id, image_paths=(), video_paths=(), frames_per_video=20, save_crops=True):
    """Build and save the reference gallery. video_paths items: path or (path, start, end)."""
    import cv2
    backend = get_backend()
    out_dir = config.REFERENCE_CACHE_DIR / actor_id
    crops_dir = out_dir / "crops"
    crops_dir.mkdir(parents=True, exist_ok=True)
    embs, sources = [], []

    def _add(img, label):
        f = _largest(backend.faces(img))
        if f is None:
            return
        embs.append(f[1]); sources.append(label)
        if save_crops:
            x1, y1, x2, y2 = [int(max(0, v)) for v in f[0]]
            crop = img[y1:y2, x1:x2]
            if crop.size:
                cv2.imwrite(str(crops_dir / f"ref_{len(embs):03d}.jpg"), cv2.resize(crop, (112, 112)))

    for p in image_paths:
        img = cv2.imread(str(p))
        if img is not None:
            _add(img, str(p))
    for item in video_paths:
        path, start, end = (item if isinstance(item, (tuple, list)) else (item, 0, None))
        for t, frame in sample_frames(path, fps=1.0, max_frames=frames_per_video, start=start or 0, end=end):
            _add(frame, f"{Path(path).name}@{t:.1f}s")

    if len(embs) < 2:
        raise RuntimeError(f"only {len(embs)} reference faces found for {actor_id}; add more reference images/videos")
    E, proto, dropped = build_gallery(embs)
    np.savez(gallery_path(actor_id), embeddings=E, prototype=proto)
    summary = {"actor_id": actor_id, "faces_found": len(embs), "kept": int(len(E)), "dropped_outliers": dropped,
               "sources": sources}
    (out_dir / "enrollment.json").write_text(json.dumps(summary, indent=2))
    _contact_sheet(crops_dir, out_dir / "contact_sheet.jpg")
    return summary


def _contact_sheet(crops_dir, out_path, cols=10):
    import cv2
    files = sorted(crops_dir.glob("*.jpg"))[:100]
    if not files:
        return
    tiles = [cv2.imread(str(f)) for f in files]
    tiles = [t for t in tiles if t is not None]
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]
    cv2.imwrite(str(out_path), np.vstack(rows))


# ---------------------------------------------------------------- verification
def similarity(emb, gallery):
    """max(prototype cosine, mean of top-3 reference cosines)."""
    e = _l2(emb)
    proto_sim = float(e @ gallery["prototype"])
    ref = np.sort(gallery["embeddings"] @ e)[::-1][:3]
    return max(proto_sim, float(ref.mean()) if len(ref) else -1.0)


def decide(sims_per_frame, frames_sampled):
    """sims_per_frame: best similarity per frame that had a face."""
    with_face = len(sims_per_frame)
    if with_face == 0:
        return "no_face", 0
    matched = sum(1 for s in sims_per_frame if s >= config.MATCH_THRESHOLD)
    best = max(sims_per_frame)
    if matched >= config.MIN_MATCHED_FRAMES or best >= config.STRONG_MATCH_THRESHOLD:
        return "confirmed", matched
    if best >= config.UNCERTAIN_THRESHOLD:
        return "uncertain", matched
    return "not_present", matched


def verify_video(video_path, actor_id, evidence_dir=None, gallery=None):
    import cv2
    gallery = gallery or load_gallery(actor_id)
    if gallery is None:
        raise RuntimeError(f"actor {actor_id} is not enrolled (no reference gallery). Run: python -m capture.cli enroll {actor_id}")
    backend = get_backend()
    best_per_frame, evidence = [], []
    sampled = 0
    split_frames = 0     # frames where the actor appears twice (real vs fake side by side)
    for t, frame in sample_frames(video_path):
        sampled += 1
        faces = backend.faces(frame)
        if not faces:
            continue
        scored = [(similarity(f[1], gallery), f) for f in faces]
        if sum(1 for sc, _ in scored if sc >= config.MATCH_THRESHOLD) >= 2:
            split_frames += 1
        s, f = max(scored, key=lambda x: x[0])
        best_per_frame.append(s)
        evidence.append({"t": round(t, 2), "similarity": round(s, 4), "bbox": [round(v, 1) for v in f[0]],
                         "faces_in_frame": len(faces), "_frame": frame})
    decision, matched = decide(best_per_frame, sampled)
    if split_frames >= config.MIN_SPLIT_FRAMES:
        decision = "split_screen"

    # keep the 3 strongest frames as evidence images (with the matched face boxed)
    evidence.sort(key=lambda e: -e["similarity"])
    kept = []
    if evidence_dir:
        Path(evidence_dir).mkdir(parents=True, exist_ok=True)
    for i, ev in enumerate(evidence):
        frame = ev.pop("_frame")
        if evidence_dir and i < 3:
            x1, y1, x2, y2 = [int(v) for v in ev["bbox"]]
            color = (0, 200, 0) if ev["similarity"] >= config.MATCH_THRESHOLD else (0, 165, 255)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)
            cv2.putText(frame, f"sim {ev['similarity']:.2f} @ {ev['t']:.1f}s", (x1, max(20, y1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            p = Path(evidence_dir) / f"frame_{i}_{ev['t']:.1f}s.jpg"
            cv2.imwrite(str(p), frame)
            ev["frame_path"] = str(p)
        if i < 10:
            kept.append(ev)
    return {
        "decision": decision,
        "frames_sampled": sampled,
        "frames_with_face": len(best_per_frame),
        "frames_matched": matched,
        "split_screen_frames": split_frames,
        "max_similarity": round(max(best_per_frame), 4) if best_per_frame else None,
        "mean_similarity": round(float(np.mean(best_per_frame)), 4) if best_per_frame else None,
        "evidence": kept,
    }
