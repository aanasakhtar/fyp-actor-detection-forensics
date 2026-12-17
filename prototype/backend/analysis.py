"""
Runs the repository pipeline on one video and turns it into reviewable findings.

Stages (repository modules in brackets):
  1. read      sample frames uniformly          [pipeline.data.video_reader.VideoReader]
  2. detect    SCRFD faces + IoU tracking       [pipeline.detection.scrfd_detector, pipeline.tracking.face_tracking]
  3. identity  ArcFace embeddings vs. approved  [pipeline.recognition.arcface_encoder,
               actor references (cosine)         pipeline.preprocessing.face_alignment.align_face_5point]
  4. alteration GenD p(Fake) on face tracks that [pipeline.forensics.gend_detector,
               possibly match an actor           pipeline.preprocessing.face_alignment.align_face_gend]
  5. evidence  annotated frames and face crops

Face-detection confidence, identity similarity and the manipulation score are
kept as separate numbers. Labels are "possible match" / "possible AI
alteration" and every result needs human review.
"""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import numpy as np

from . import settings
from .models import registry

STAGES = [
    ("read", "Read video and sample frames"),
    ("detect", "Detect and track faces (SCRFD)"),
    ("identity", "Match faces to actor references (ArcFace)"),
    ("alteration", "Assess possible AI alteration (GenD)"),
    ("evidence", "Save evidence frames"),
]

T = settings.THRESHOLDS


# --------------------------------------------------------------------------- labels
def identity_label(sim: Optional[float]) -> str:
    if sim is None:
        return "not_assessed"
    if sim >= T["identity_match"]:
        return "possible_match"
    if sim >= T["identity_uncertain_lower"]:
        return "uncertain"
    return "no_match"


def alteration_label(score: Optional[float]) -> str:
    if score is None:
        return "not_assessed"
    thr, margin = T["alteration_decision"], T["alteration_uncertainty_margin"]
    if abs(score - thr) <= margin:
        return "uncertain"
    return "possible_alteration" if score > thr else "no_alteration_indicated"


def aggregate(scores: List[float]) -> Optional[float]:
    if not scores:
        return None
    from pipeline.forensics.gend_detector import BaseGenDDetector
    return BaseGenDDetector.aggregate_scores(scores, method=T["alteration_aggregation"],
                                             trim_ratio=T["alteration_trim_ratio"])


# --------------------------------------------------------------------------- reference enrolment
def embed_reference(image_path: Path) -> Dict[str, Any]:
    """Detect exactly one face in an approved reference photo and return its ArcFace embedding."""
    import cv2
    from pipeline.preprocessing.face_alignment import align_face_5point

    s1, s2 = registry.ensure("scrfd"), registry.ensure("arcface")
    if s1.state != "available" or s2.state != "available":
        return {"status": "pending_model",
                "note": f"Stored, not enrolled: face detection is {s1.state}, identity model is {s2.state}."}
    img = cv2.imread(str(image_path))
    if img is None:
        return {"status": "rejected", "note": "Image could not be decoded."}
    dets = registry.scrfd.detect_frame(img)
    if not dets:
        return {"status": "rejected", "note": "No face detected above the SCRFD confidence threshold."}
    if len(dets) > 1:
        areas = sorted(((d.bbox[2] - d.bbox[0]) * (d.bbox[3] - d.bbox[1]) for d in dets), reverse=True)
        if areas[1] > 0.25 * areas[0]:
            return {"status": "rejected", "note": f"{len(dets)} faces found; a reference photo must show one person."}
    d = max(dets, key=lambda d: (d.bbox[2] - d.bbox[0]) * (d.bbox[3] - d.bbox[1]))
    aligned = align_face_5point(img, d.landmarks_5)
    emb = registry.arcface.extract_embedding(aligned) if aligned is not None else None
    if emb is None:
        return {"status": "rejected", "note": "Face found but no identity embedding could be computed."}
    return {"status": "enrolled", "note": None, "face_confidence": float(d.confidence), "embedding": emb.tolist()}


def actor_prototype(embeddings: List[List[float]]) -> Optional[np.ndarray]:
    """L2-normalised mean prototype, as in pipeline.recognition.reference_gallery."""
    if not embeddings:
        return None
    from pipeline.recognition.reference_gallery import ActorReferenceGallery
    g = ActorReferenceGallery()
    g.enroll_actor("a", "a", [np.asarray(e, dtype=np.float32) for e in embeddings])
    return g.get_prototype("a")


# --------------------------------------------------------------------------- video analysis
class StageTracker:
    def __init__(self, on_update: Callable[[Dict[str, Any], str, float], None]):
        self.stages = {k: {"label": lbl, "state": "pending", "message": None} for k, lbl in STAGES}
        self.on_update = on_update

    def set(self, key: str, state: str, message: Optional[str] = None, progress: float = 0.0):
        self.stages[key]["state"] = state
        if message is not None:
            self.stages[key]["message"] = message
        self.on_update(self.stages, key, progress)


def analyse_video(video_path: Path, actors: List[Dict[str, Any]], job_id: int,
                  on_update: Callable[[Dict[str, Any], str, float], None]) -> Dict[str, Any]:
    """
    actors: [{id, name, embeddings: [[512 floats], ...]}] -- consenting actors with enrolled references.
    Returns the result dict stored on the job. Raises only for unexpected errors.
    """
    import cv2
    from pipeline.data.video_reader import VideoReader
    from pipeline.evaluation.detection_metrics import (compute_inter_pupillary_distance,
                                                        compute_landmark_geometric_validity)
    from pipeline.preprocessing.face_alignment import align_face_5point, align_face_gend
    from pipeline.tracking.face_tracking import IoUFaceTracker

    st = StageTracker(on_update)
    limitations: List[str] = []
    timings: Dict[str, float] = {}
    t0 = time.time()

    # ---------------------------------------------------------------- 1. read
    st.set("read", "running", progress=0.02)
    reader = VideoReader(str(video_path))
    n_target = int(min(T["sampling_max_frames"], max(1, math.ceil(reader.duration_sec * T["sampling_target_fps"]))))
    frames = reader.sample_uniform(max_frames=n_target)
    if not frames:
        st.set("read", "failed", "No frames could be decoded from this file.")
        raise RuntimeError("No frames could be decoded from the video.")
    video_info = {"duration_sec": round(reader.duration_sec, 2), "fps": round(reader.fps, 2),
                  "width": reader.width, "height": reader.height, "total_frames": reader.total_frames,
                  "sampled_frames": len(frames),
                  "sampling": f"uniform, {T['sampling_target_fps']} fps target, max {T['sampling_max_frames']} frames"}
    st.set("read", "done", f"Sampled {len(frames)} frames from {video_info['duration_sec']} s of video.", 0.08)
    timings["read"] = time.time() - t0

    # ---------------------------------------------------------------- 2. detect
    t1 = time.time()
    st.set("detect", "running", progress=0.1)
    scrfd = registry.ensure("scrfd")
    if scrfd.state != "available":
        st.set("detect", "unavailable", scrfd.reason)
        for k in ("identity", "alteration", "evidence"):
            st.set(k, "skipped", "Needs face detection, which is unavailable.")
        return {"video": video_info, "faces_detected": None, "tracks": [], "frames": [],
                "limitations": [f"Face detection unavailable: {scrfd.reason}"],
                "model_status": registry.snapshot(), "thresholds": T, "timings": timings,
                "outcome": {"identity": "not_assessed", "alteration": "not_assessed"}}

    tracker = IoUFaceTracker(iou_threshold=T["tracking_iou"], max_lost_frames=T["tracking_max_lost_frames"])
    detections = []  # dicts
    frame_summ = []
    frame_images: Dict[int, np.ndarray] = {}
    for i, f in enumerate(frames):
        dets = registry.scrfd.detect_frame(f.image_bgr, f.frame_index, f.timestamp_sec)
        tracker.update(dets, i)
        frame_summ.append({"frame_index": f.frame_index, "timestamp_sec": round(f.timestamp_sec, 2),
                           "faces": len(dets)})
        if dets:
            frame_images[f.frame_index] = f.image_bgr
        for d in dets:
            ipd = compute_inter_pupillary_distance(d.landmarks_5) if d.landmarks_5 is not None else 0.0
            valid = bool(compute_landmark_geometric_validity(d.landmarks_5, d.bbox)) if d.landmarks_5 is not None else False
            detections.append({"frame_index": f.frame_index, "timestamp_sec": round(f.timestamp_sec, 2),
                               "bbox": [round(float(x), 1) for x in d.bbox], "det_conf": round(float(d.confidence), 4),
                               "landmarks": d.landmarks_5, "track_id": int(d.track_id), "ipd": round(ipd, 1),
                               "landmarks_valid": valid})
        st.set("detect", "running", progress=0.1 + 0.3 * (i + 1) / len(frames))
    n_tracks = len({d["track_id"] for d in detections})
    st.set("detect", "done", f"{len(detections)} face detections in {sum(1 for f in frame_summ if f['faces'])} of "
                             f"{len(frames)} sampled frames, grouped into {n_tracks} face tracks.", 0.4)
    timings["detect"] = time.time() - t1

    # ---------------------------------------------------------------- 3. identity
    t2 = time.time()
    st.set("identity", "running", progress=0.42)
    arc = registry.ensure("arcface")
    protos = []
    for a in actors:
        p = actor_prototype(a.get("embeddings") or [])
        if p is not None:
            protos.append((a["id"], a["name"], p, len(a["embeddings"])))
    identity_ok = arc.state == "available" and bool(protos)
    if arc.state != "available":
        st.set("identity", "unavailable", arc.reason)
        limitations.append(f"Identity matching unavailable: {arc.reason}")
    elif not protos:
        st.set("identity", "skipped", "No selected actor has monitoring consent and enrolled reference photos.")
        limitations.append("No consenting actor with enrolled reference photos was selected, so faces were not matched.")
    else:
        for j, d in enumerate(detections):
            frame = frame_images[d["frame_index"]]
            aligned = align_face_5point(frame, d["landmarks"])
            emb = registry.arcface.extract_embedding(aligned) if aligned is not None else None
            d["embedding"] = emb
            if emb is not None:
                sims = {aid: float(np.dot(emb, p)) for aid, _, p, _ in protos}
                d["similarities"] = {str(k): round(v, 4) for k, v in sims.items()}
            if j % 5 == 0:
                st.set("identity", "running", progress=0.42 + 0.18 * (j + 1) / max(1, len(detections)))

    # Build tracks
    tracks: Dict[int, Dict[str, Any]] = {}
    for d in detections:
        tracks.setdefault(d["track_id"], {"track_id": d["track_id"], "detections": []})["detections"].append(d)

    track_list = []
    for tid, tr in sorted(tracks.items()):
        ds = tr["detections"]
        confs = [d["det_conf"] for d in ds]
        t = {"track_id": tid, "start_sec": ds[0]["timestamp_sec"], "end_sec": ds[-1]["timestamp_sec"],
             "n_detections": len(ds),
             "face_detection": {"mean_confidence": round(float(np.mean(confs)), 4),
                                "min_confidence": round(float(np.min(confs)), 4),
                                "max_confidence": round(float(np.max(confs)), 4),
                                "median_inter_pupillary_px": round(float(np.median([d["ipd"] for d in ds])), 1),
                                "landmarks_valid_ratio": round(float(np.mean([d["landmarks_valid"] for d in ds])), 2)},
             "identity": {"status": "not_assessed", "actor_id": None, "actor_name": None, "similarity": None,
                          "per_actor": []},
             "alteration": {"status": "not_assessed", "score": None, "frame_scores": [], "reason": None}}
        if identity_ok:
            embs = [d["embedding"] for d in ds if d.get("embedding") is not None]
            if embs:
                m = np.mean(np.stack(embs), axis=0)
                m = m / (np.linalg.norm(m) + 1e-8)
                per_actor = []
                for aid, name, p, nref in protos:
                    fs = [d["similarities"][str(aid)] for d in ds if d.get("similarities")]
                    per_actor.append({"actor_id": aid, "actor_name": name, "n_references": nref,
                                      "track_similarity": round(float(np.dot(m, p)), 4),
                                      "frame_similarity_min": round(float(np.min(fs)), 4),
                                      "frame_similarity_max": round(float(np.max(fs)), 4)})
                per_actor.sort(key=lambda x: -x["track_similarity"])
                best = per_actor[0]
                status = identity_label(best["track_similarity"])
                t["identity"] = {"status": status,
                                 "actor_id": best["actor_id"] if status != "no_match" else None,
                                 "actor_name": best["actor_name"] if status != "no_match" else None,
                                 "closest_actor_name": best["actor_name"],
                                 "similarity": best["track_similarity"], "per_actor": per_actor,
                                 "method": "cosine(mean of track ArcFace embeddings, actor prototype)"}
        track_list.append(t)

    if identity_ok:
        n_match = sum(1 for t in track_list if t["identity"]["status"] == "possible_match")
        n_unc = sum(1 for t in track_list if t["identity"]["status"] == "uncertain")
        st.set("identity", "done", f"{n_match} possible match(es), {n_unc} uncertain, "
                                   f"{len(track_list) - n_match - n_unc} unmatched face track(s).", 0.6)
    timings["identity"] = time.time() - t2

    # ---------------------------------------------------------------- 4. alteration
    t3 = time.time()
    candidates = [t for t in track_list if t["identity"]["status"] in ("possible_match", "uncertain")]
    if not identity_ok:
        st.set("alteration", "skipped", "Runs only on face tracks that possibly match an actor; identity matching did not run.")
    elif not candidates:
        st.set("alteration", "skipped", "No face track possibly matches a selected actor, so no alteration assessment was needed.")
        for t in track_list:
            t["alteration"]["reason"] = "Not assessed: face does not match a selected actor."
    else:
        st.set("alteration", "running", "Loading GenD (first run downloads ~3 GB of weights)...", 0.62)
        g = registry.ensure("gend")
        if g.state != "available":
            st.set("alteration", "unavailable", g.reason)
            limitations.append(f"AI alteration analysis unavailable: {g.reason}")
            for t in candidates:
                t["alteration"]["reason"] = "GenD unavailable in this environment."
        else:
            scale = float(settings.GEND_CFG["preprocessing"]["bbox_expansion_factor"])
            size = tuple(settings.GEND_CFG["preprocessing"]["crop_size"])
            for ci, t in enumerate(candidates):
                ds = tracks[t["track_id"]]["detections"]
                crops, used = [], []
                for d in ds:
                    c = align_face_gend(frame_images[d["frame_index"]], d["landmarks"], target_size=size, scale=scale)
                    if c is not None:
                        crops.append(c)
                        used.append(d)
                scores = registry.gend_scores(crops) if crops else []
                for d, s, c in zip(used, scores, crops):
                    d["manipulation_score"] = round(s, 4)
                    d["gend_crop"] = c
                agg = aggregate(scores)
                t["alteration"] = {"status": alteration_label(agg), "score": round(agg, 4) if agg is not None else None,
                                   "frame_scores": [{"timestamp_sec": d["timestamp_sec"], "score": d["manipulation_score"]}
                                                    for d in used],
                                   "aggregation": T["alteration_aggregation"], "reason": None}
                st.set("alteration", "running", f"Scored track {ci + 1} of {len(candidates)}.",
                       0.62 + 0.28 * (ci + 1) / len(candidates))
            for t in track_list:
                if t not in candidates:
                    t["alteration"]["reason"] = "Not assessed: face does not match a selected actor."
            n_alt = sum(1 for t in candidates if t["alteration"]["status"] == "possible_alteration")
            st.set("alteration", "done", f"{n_alt} of {len(candidates)} matched track(s) show possible AI alteration.", 0.9)
    for t in track_list:
        if t not in candidates and identity_ok and not t["alteration"]["reason"]:
            t["alteration"]["reason"] = "Not assessed: face does not match a selected actor."
    timings["alteration"] = time.time() - t3

    # ---------------------------------------------------------------- 5. evidence
    t4 = time.time()
    st.set("evidence", "running", progress=0.92)
    ev_dir = settings.EVIDENCE_DIR / f"job_{job_id}"
    ev_dir.mkdir(parents=True, exist_ok=True)
    for t in track_list:
        ds = tracks[t["track_id"]]["detections"]
        best_aid = t["identity"]["per_actor"][0]["actor_id"] if t["identity"]["per_actor"] else None
        picks = _pick_evidence(ds, t)
        t["evidence"] = []
        for d, why in picks:
            stem = f"t{t['track_id']}_f{d['frame_index']}"
            frame = frame_images[d["frame_index"]].copy()
            x1, y1, x2, y2 = [int(v) for v in d["bbox"]]
            colour = {"possible_match": (40, 40, 220), "uncertain": (0, 170, 255)}.get(t["identity"]["status"], (200, 200, 200))
            cv2.rectangle(frame, (x1, y1), (x2, y2), colour, max(2, frame.shape[1] // 400))
            cv2.putText(frame, f"track {t['track_id']}  {d['timestamp_sec']:.1f}s", (x1, max(18, y1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, max(0.7, frame.shape[1] / 900), colour, 2, cv2.LINE_AA)
            h, w = frame.shape[:2]
            scale = 960 / max(h, w)
            if scale < 1:
                frame = cv2.resize(frame, (int(w * scale), int(h * scale)))
            cv2.imwrite(str(ev_dir / f"{stem}_frame.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
            pad = 0.25
            bw, bh = x2 - x1, y2 - y1
            H, W = frame_images[d["frame_index"]].shape[:2]
            crop = frame_images[d["frame_index"]][max(0, int(y1 - pad * bh)):min(H, int(y2 + pad * bh)),
                                                  max(0, int(x1 - pad * bw)):min(W, int(x2 + pad * bw))]
            if crop.size:
                cv2.imwrite(str(ev_dir / f"{stem}_face.jpg"), crop, [cv2.IMWRITE_JPEG_QUALITY, 90])
            item = {"timestamp_sec": d["timestamp_sec"], "frame_index": d["frame_index"], "why": why,
                    "frame_url": f"/media/evidence/job_{job_id}/{stem}_frame.jpg",
                    "face_url": f"/media/evidence/job_{job_id}/{stem}_face.jpg" if crop.size else None,
                    "det_conf": d["det_conf"],
                    "similarity": (d.get("similarities") or {}).get(str(best_aid)),
                    "manipulation_score": d.get("manipulation_score")}
            if d.get("gend_crop") is not None:
                cv2.imwrite(str(ev_dir / f"{stem}_gend.jpg"), d["gend_crop"], [cv2.IMWRITE_JPEG_QUALITY, 90])
                item["gend_crop_url"] = f"/media/evidence/job_{job_id}/{stem}_gend.jpg"
            t["evidence"].append(item)
        t["timeline"] = [{"timestamp_sec": d["timestamp_sec"], "det_conf": d["det_conf"],
                          "similarity": (d.get("similarities") or {}).get(str(best_aid)),
                          "manipulation_score": d.get("manipulation_score")} for d in ds]
    st.set("evidence", "done", f"Saved evidence for {len(track_list)} face track(s).", 0.98)
    timings["evidence"] = time.time() - t4
    timings["total"] = time.time() - t0

    outcome = _overall_outcome(track_list, identity_ok)
    return {"video": video_info, "faces_detected": len(detections), "tracks": track_list, "frames": frame_summ,
            "limitations": limitations, "model_status": registry.snapshot(), "thresholds": T,
            "threshold_sources": settings.THRESHOLD_SOURCES,
            "timings": {k: round(v, 2) for k, v in timings.items()}, "outcome": outcome,
            "actors_checked": [{"actor_id": aid, "actor_name": n, "n_references": nr} for aid, n, _, nr in protos]}


def _pick_evidence(ds: List[Dict[str, Any]], t: Dict[str, Any]):
    picks = []
    seen = set()

    def add(d, why):
        if d["frame_index"] not in seen:
            seen.add(d["frame_index"])
            picks.append((d, why))

    add(max(ds, key=lambda d: d["det_conf"]), "clearest face detection")
    if t["identity"]["per_actor"]:
        aid = str(t["identity"]["per_actor"][0]["actor_id"])
        sd = [d for d in ds if d.get("similarities")]
        if sd:
            add(max(sd, key=lambda d: d["similarities"][aid]), "highest identity similarity")
    md = [d for d in ds if d.get("manipulation_score") is not None]
    if md:
        add(max(md, key=lambda d: d["manipulation_score"]), "highest manipulation score")
    return sorted(picks, key=lambda p: p[0]["frame_index"])


def _overall_outcome(tracks: List[Dict[str, Any]], identity_ok: bool) -> Dict[str, str]:
    """Strongest identity status across tracks, and strongest alteration status among matched tracks."""
    if not tracks:
        return {"identity": "no_faces", "alteration": "not_assessed"}
    if not identity_ok:
        return {"identity": "not_assessed", "alteration": "not_assessed"}
    id_rank = ["no_match", "uncertain", "possible_match"]
    alt_rank = ["not_assessed", "no_alteration_indicated", "uncertain", "possible_alteration"]
    ident = max((t["identity"]["status"] for t in tracks), key=id_rank.index)
    matched = [t for t in tracks if t["identity"]["status"] in ("possible_match", "uncertain")]
    alt = max((t["alteration"]["status"] for t in matched), key=alt_rank.index) if matched else "not_assessed"
    return {"identity": ident, "alteration": alt}
