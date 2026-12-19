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
    ("alteration", "Stage-1 Forensics (GenD + P3_Temporal_PE)"),
    ("stage2", "Stage-2 VLM verification (Skyra-RL)"),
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


def alteration_label(
    score: Optional[float],
    threshold: Optional[float] = None,
    margin: Optional[float] = None,
) -> str:
    if score is None:
        return "not_assessed"
    thr = float(T["alteration_decision"] if threshold is None else threshold)
    m = float(T["alteration_uncertainty_margin"] if margin is None else margin)
    if abs(score - thr) <= m:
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
    def __init__(self, on_update: Callable[[Dict[str, Any], str, float], None],
                 prior_stages: Optional[Dict[str, Any]] = None):
        # prior_stages: stages that ran before analysis (e.g. fetching the video from a link), kept in front.
        self.stages = dict(prior_stages or {})
        self.stages.update({k: {"label": lbl, "state": "pending", "message": None} for k, lbl in STAGES})
        self.on_update = on_update

    def set(self, key: str, state: str, message: Optional[str] = None, progress: float = 0.0):
        self.stages[key]["state"] = state
        if message is not None:
            self.stages[key]["message"] = message
        self.on_update(self.stages, key, progress)


def _detect_with_padding(scrfd: Any, img_bgr: np.ndarray, f_idx: int, ts_sec: float) -> List[Any]:
    """Run SCRFD detection with 25% border padding retry on small/tight frames."""
    dets = scrfd.detect_frame(img_bgr, f_idx, ts_sec)
    if dets:
        return dets
    h, w = img_bgr.shape[:2]
    if min(h, w) > 640:
        return []
    import cv2
    from pipeline.detection.detection_utils import FaceDetection

    pad_x, pad_y = int(w * 0.25), int(h * 0.25)
    padded = cv2.copyMakeBorder(img_bgr, pad_y, pad_y, pad_x, pad_x, borderType=cv2.BORDER_REPLICATE)
    dets_pad = scrfd.detect_frame(padded, f_idx, ts_sec)
    mapped: List[FaceDetection] = []
    for det in dets_pad:
        bbox = det.bbox.copy()
        bbox[0] = max(0.0, float(bbox[0]) - pad_x)
        bbox[1] = max(0.0, float(bbox[1]) - pad_y)
        bbox[2] = min(float(w), float(bbox[2]) - pad_x)
        bbox[3] = min(float(h), float(bbox[3]) - pad_y)
        if bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
            continue
        kps = det.landmarks_5.copy() if det.landmarks_5 is not None else None
        if kps is not None:
            kps[:, 0] -= pad_x
            kps[:, 1] -= pad_y
        mapped.append(FaceDetection(f_idx, ts_sec, bbox, det.confidence, kps, track_id=det.track_id))
    return mapped


def _merge_reid_tracks(
    tracks: Dict[int, Dict[str, Any]],
    merge_threshold: float = 0.55,
) -> int:
    """
    Merge temporally non-overlapping tracks broken by shot cuts or fast motion when
    their mean L2-normalized ArcFace embeddings exceed `merge_threshold`.
    Returns the number of track merges performed.
    """
    if len(tracks) <= 1:
        return 0

    def _mean_emb(ds: List[Dict[str, Any]]) -> Optional[np.ndarray]:
        embs = [d["embedding"] for d in ds if d.get("embedding") is not None]
        if not embs:
            return None
        m = np.mean(np.stack(embs), axis=0)
        nrm = float(np.linalg.norm(m))
        return (m / nrm) if nrm > 1e-8 else None

    merges = 0
    while True:
        best_pair = None
        best_sim = float(merge_threshold) - 1e-9
        tids = sorted(tracks.keys())
        means = {tid: _mean_emb(tracks[tid]["detections"]) for tid in tids}
        frame_sets = {tid: {d["frame_index"] for d in tracks[tid]["detections"]} for tid in tids}

        for i, ta in enumerate(tids):
            ma = means.get(ta)
            if ma is None:
                continue
            for tb in tids[i + 1:]:
                mb = means.get(tb)
                if mb is None:
                    continue
                if not frame_sets[ta].isdisjoint(frame_sets[tb]):
                    continue
                sim = float(np.dot(ma, mb))
                if sim > best_sim:
                    best_sim = sim
                    best_pair = (ta, tb)

        if best_pair is None:
            break
        ta, tb = best_pair
        merged_ds = sorted(
            tracks[ta]["detections"] + tracks[tb]["detections"],
            key=lambda d: (d["frame_index"], -d["det_conf"]),
        )
        for d in merged_ds:
            d["track_id"] = ta
        tracks[ta]["detections"] = merged_ds
        del tracks[tb]
        merges += 1
    return merges


def analyse_video(video_path: Path, actors: List[Dict[str, Any]], job_id: int,
                  on_update: Callable[[Dict[str, Any], str, float], None],
                  prior_stages: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """
    actors: [{id, name, embeddings: [[512 floats], ...]}] -- consenting actors with enrolled references.
    Returns the result dict stored on the job. Raises only for unexpected errors.
    """
    import cv2
    from pipeline.data.video_reader import VideoReader
    from pipeline.evaluation.detection_metrics import (compute_frame_quality_weight,
                                                        compute_inter_pupillary_distance,
                                                        compute_landmark_geometric_validity)
    from pipeline.preprocessing.face_alignment import align_face_5point, align_face_gend
    from pipeline.tracking.face_tracking import IoUFaceTracker

    st = StageTracker(on_update, prior_stages)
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
        for k in ("identity", "alteration", "stage2", "evidence"):
            st.set(k, "skipped", "Needs face detection, which is unavailable.")
        return {"video": video_info, "faces_detected": None, "tracks": [], "frames": [],
                "limitations": [f"Face detection unavailable: {scrfd.reason}"],
                "model_status": registry.snapshot(), "thresholds": T, "timings": timings,
                "stage2_video_result": None,
                "outcome": {"identity": "not_assessed", "alteration": "not_assessed"}}

    tracker = IoUFaceTracker(iou_threshold=T["tracking_iou"], max_lost_frames=T["tracking_max_lost_frames"])
    detections = []  # dicts
    frame_summ = []
    frame_images: Dict[int, np.ndarray] = {}
    for i, f in enumerate(frames):
        dets = _detect_with_padding(registry.scrfd, f.image_bgr, f.frame_index, f.timestamp_sec)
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

    # Build tracks and merge temporally disjoint tracks of the same person across cuts
    tracks: Dict[int, Dict[str, Any]] = {}
    for d in detections:
        tracks.setdefault(d["track_id"], {"track_id": d["track_id"], "detections": []})["detections"].append(d)
    reid_merges = _merge_reid_tracks(tracks, merge_threshold=float(T["reid_track_merge_threshold"])) if arc.state == "available" else 0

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
        merge_note = f" (merged {reid_merges} split track(s) across cuts)" if reid_merges else ""
        st.set("identity", "done", f"{n_match} possible match(es), {n_unc} uncertain, "
                                   f"{len(track_list) - n_match - n_unc} unmatched face track(s){merge_note}.", 0.6)
    timings["identity"] = time.time() - t2

    # ---------------------------------------------------------------- 4. alteration (Stage 1)
    t3 = time.time()
    candidates = [t for t in track_list if t["identity"]["status"] in ("possible_match", "uncertain")]
    if not identity_ok:
        st.set("alteration", "skipped", "Runs only on face tracks that possibly match an actor; identity matching did not run.")
    elif not candidates:
        st.set("alteration", "skipped", "No face track possibly matches a selected actor, so no alteration assessment was needed.")
        for t in track_list:
            t["alteration"]["reason"] = "Not assessed: face does not match a selected actor."
    else:
        st.set("alteration", "running", f"Loading Stage-1 forensics ({settings.GEND_BACKBONE})...", 0.62)
        g = registry.ensure("gend")
        if g.state != "available":
            st.set("alteration", g.state, g.reason)
            limitations.append(f"Stage-1 AI alteration analysis {g.state}: {g.reason}")
            for t in candidates:
                t["alteration"]["reason"] = g.reason or "GenD unavailable in this environment."
        else:
            th = registry.ensure("temporal_head")
            use_temporal = (th.state == "available")
            scale = float(settings.GEND_CFG["preprocessing"]["bbox_expansion_factor"])
            # GenD_PE_L expects native 336x336 crops (matching Phase A training: pe_model.get_target_size()).
            size = (
                (336, 336)
                if settings.GEND_BACKBONE.lower().strip() == "perception_encoder"
                else tuple(settings.GEND_CFG["preprocessing"]["crop_size"])
            )
            for ci, t in enumerate(candidates):
                ds = sorted(tracks[t["track_id"]]["detections"], key=lambda d: d["frame_index"])
                crops, used = [], []
                norm_bboxes, timestamps, q_weights = [], [], []
                for d in ds:
                    frame = frame_images[d["frame_index"]]
                    c = align_face_gend(frame, d["landmarks"], target_size=size, scale=scale)
                    if c is None:
                        continue
                    crops.append(c)
                    used.append(d)
                    fh, fw = frame.shape[:2]
                    x1, y1, x2, y2 = [float(v) for v in d["bbox"][:4]]
                    norm_bboxes.append([
                        0.5 * (x1 + x2) / max(1.0, float(fw)),
                        0.5 * (y1 + y2) / max(1.0, float(fh)),
                        max(0.0, x2 - x1) / max(1.0, float(fw)),
                        max(0.0, y2 - y1) / max(1.0, float(fh)),
                    ])
                    timestamps.append(float(d["timestamp_sec"]))
                    q_weights.append(float(compute_frame_quality_weight(frame, np.asarray(d["bbox"], dtype=np.float32), float(d["det_conf"]), d["landmarks"])))

                if registry.remote_stage1_url and crops:
                    remote_out = registry.remote_stage1_score(
                        crops_bgr=crops,
                        bboxes=norm_bboxes,
                        timestamps=timestamps,
                        quality_weights=q_weights,
                        use_temporal=use_temporal,
                    )
                    scores = remote_out["frame_scores"]
                    for d, s, c in zip(used, scores, crops):
                        d["manipulation_score"] = round(s, 4)
                        d["gend_crop"] = c
                    if remote_out["used_temporal"] and remote_out["temporal_score"] is not None:
                        p_s1 = float(remote_out["temporal_score"])
                        t_s1 = float(remote_out["threshold"])
                        raw_agg = aggregate(scores)
                        escalate = bool(p_s1 < t_s1)
                        if not escalate:
                            s1_status = "possible_alteration"
                        elif p_s1 >= max(0.0, t_s1 - 0.15):
                            s1_status = "uncertain"
                        else:
                            s1_status = "no_alteration_indicated"
                        t["alteration"] = {
                            "status": s1_status,
                            "score": round(p_s1, 4),
                            "raw_gend_score": round(raw_agg, 4) if raw_agg is not None else None,
                            "threshold": round(t_s1, 4),
                            "method": "P3_Temporal_PE",
                            "aggregation": "P3_Temporal_PE BiGRU (remote GPU)",
                            "escalated_to_stage2": escalate,
                            "decided_by": "Stage1_P3_Temporal_PE" if not escalate else "Pending_Stage2_Skyra",
                            "frame_scores": [{"timestamp_sec": d["timestamp_sec"], "score": d["manipulation_score"]} for d in used],
                            "reason": None,
                        }
                    else:
                        agg = aggregate(scores)
                        s1_status = alteration_label(agg)
                        thr_hi = float(T["alteration_decision"]) + float(T["alteration_uncertainty_margin"])
                        escalate = bool(s1_status != "possible_alteration")
                        t["alteration"] = {
                            "status": s1_status,
                            "score": round(agg, 4) if agg is not None else None,
                            "threshold": round(float(T["alteration_decision"]), 4),
                            "escalation_threshold": round(thr_hi, 4),
                            "method": f"GenD ({settings.GEND_BACKBONE})",
                            "aggregation": f"{T['alteration_aggregation']} (remote GPU)",
                            "escalated_to_stage2": escalate,
                            "decided_by": f"Stage1_GenD ({settings.GEND_BACKBONE})" if not escalate else "Pending_Stage2_Skyra",
                            "frame_scores": [{"timestamp_sec": d["timestamp_sec"], "score": d["manipulation_score"]} for d in used],
                            "reason": None,
                        }
                elif use_temporal and crops:
                    pe_embs, scores = registry.gend_embeddings_and_scores(crops)
                    p_s1, t_s1 = registry.score_temporal_sequence(
                        pe_embs=pe_embs,
                        pe_probs=scores,
                        bboxes=np.asarray(norm_bboxes, dtype=np.float32),
                        timestamps=np.asarray(timestamps, dtype=np.float32),
                        quality_weights=np.asarray(q_weights, dtype=np.float32),
                    )
                    for d, s, c in zip(used, scores, crops):
                        d["manipulation_score"] = round(s, 4)
                        d["gend_crop"] = c
                    raw_agg = aggregate(scores)
                    escalate = bool(p_s1 < t_s1)
                    if not escalate:
                        s1_status = "possible_alteration"
                    elif p_s1 >= max(0.0, t_s1 - 0.15):
                        s1_status = "uncertain"
                    else:
                        s1_status = "no_alteration_indicated"
                    t["alteration"] = {
                        "status": s1_status,
                        "score": round(p_s1, 4),
                        "raw_gend_score": round(raw_agg, 4) if raw_agg is not None else None,
                        "threshold": round(t_s1, 4),
                        "method": "P3_Temporal_PE",
                        "aggregation": "P3_Temporal_PE BiGRU",
                        "escalated_to_stage2": escalate,
                        "decided_by": "Stage1_P3_Temporal_PE" if not escalate else "Pending_Stage2_Skyra",
                        "frame_scores": [{"timestamp_sec": d["timestamp_sec"], "score": d["manipulation_score"]} for d in used],
                        "reason": None,
                    }
                else:
                    scores = registry.gend_scores(crops) if crops else []
                    for d, s, c in zip(used, scores, crops):
                        d["manipulation_score"] = round(s, 4)
                        d["gend_crop"] = c
                    agg = aggregate(scores)
                    s1_status = alteration_label(agg)
                    thr_hi = float(T["alteration_decision"]) + float(T["alteration_uncertainty_margin"])
                    escalate = bool(s1_status != "possible_alteration")
                    t["alteration"] = {
                        "status": s1_status,
                        "score": round(agg, 4) if agg is not None else None,
                        "threshold": round(float(T["alteration_decision"]), 4),
                        "escalation_threshold": round(thr_hi, 4),
                        "method": f"GenD ({settings.GEND_BACKBONE})",
                        "aggregation": T["alteration_aggregation"],
                        "escalated_to_stage2": escalate,
                        "decided_by": f"Stage1_GenD ({settings.GEND_BACKBONE})" if not escalate else "Pending_Stage2_Skyra",
                        "frame_scores": [{"timestamp_sec": d["timestamp_sec"], "score": d["manipulation_score"]} for d in used],
                        "reason": None,
                    }
                st.set("alteration", "running", f"Scored track {ci + 1} of {len(candidates)}.",
                       0.62 + 0.20 * (ci + 1) / len(candidates))
            for t in track_list:
                if t not in candidates:
                    t["alteration"]["reason"] = "Not assessed: face does not match a selected actor."
            n_alt = sum(1 for t in candidates if t["alteration"]["status"] == "possible_alteration")
            mode_lbl = "P3_Temporal_PE" if use_temporal else f"GenD ({settings.GEND_BACKBONE})"
            st.set("alteration", "done", f"{mode_lbl}: {n_alt} of {len(candidates)} matched track(s) flagged above cutoff.", 0.82)
    for t in track_list:
        if t not in candidates and identity_ok and not t["alteration"]["reason"]:
            t["alteration"]["reason"] = "Not assessed: face does not match a selected actor."
    timings["alteration"] = time.time() - t3

    # ---------------------------------------------------------------- 5. stage2 (Selective Skyra-RL Cascade)
    t_s2 = time.time()
    stage1_video_flagged = any(
        t["identity"]["status"] == "possible_match"
        and t["alteration"].get("status") == "possible_alteration"
        and not t["alteration"].get("escalated_to_stage2")
        for t in candidates
    )
    if stage1_video_flagged:
        for t in candidates:
            if t["alteration"].get("decided_by") == "Pending_Stage2_Skyra":
                t["alteration"]["escalated_to_stage2"] = False
                t["alteration"]["decided_by"] = "Stage1_Only (video exited at Stage 1)"
        escalated_tracks = []
    else:
        escalated_tracks = [t for t in candidates if t["alteration"].get("escalated_to_stage2")]
    no_face_escalation = (len(track_list) == 0)
    stage2_video_result: Optional[Dict[str, Any]] = None

    if stage1_video_flagged:
        st.set("stage2", "skipped", "Stage-1 flagged possible AI alteration on a matched actor track (Stage-2 GPU compute saved).", 0.90)
    elif not escalated_tracks and not no_face_escalation:
        has_s1_exit = any(str(t["alteration"].get("decided_by", "")).startswith("Stage1_") for t in candidates)
        s1_label = "P3_Temporal_PE" if any(t["alteration"].get("method") == "P3_Temporal_PE" for t in candidates) else f"GenD ({settings.GEND_BACKBONE})"
        msg_s2 = (f"Stage-1 {s1_label} exited with high confidence (Stage-2 GPU compute saved)."
                  if has_s1_exit else "No track required Stage-2 escalation.")
        st.set("stage2", "skipped", msg_s2, 0.90)
    else:
        st.set("stage2", "running", "Checking Stage-2 Skyra-RL VLM availability...", 0.84)
        sky = registry.ensure("skyra")
        if sky.state != "available":
            st.set("stage2", sky.state, sky.reason, 0.90)
            limitations.append(f"Stage-2 Skyra-RL verification {sky.state}: {sky.reason}")
            stage2_video_result = {
                "state": sky.state,
                "reason": sky.reason,
                "triggered_by": "no_face" if no_face_escalation else "stage1_uncertain",
            }
            for t in escalated_tracks:
                t["alteration"]["decided_by"] = f"Stage1_Only (Stage2 {sky.state})"
        else:
            try:
                from pipeline.forensics.hybrid_cascade import combine_cascade_prediction

                st.set("stage2", "running", "Running Skyra-RL full-scene VLM verification...", 0.86)
                sky_out = registry.skyra_analyze_video(video_path)
                t_sky = float(T["stage2_skyra_threshold"])
                if no_face_escalation:
                    comb = combine_cascade_prediction(
                        p_stage1=0.0,
                        t_stage1=float(T["stage1_temporal_threshold"]),
                        has_face=False,
                        escalated=True,
                        p_skyra=sky_out["score"],
                        skyra_verdict=sky_out["verdict"],
                        t_skyra=t_sky,
                        skyra_artifacts=sky_out["artifacts"],
                    )
                    stage2_video_result = {
                        **sky_out,
                        "state": "available",
                        "triggered_by": "no_face",
                        "cascade_score": round(float(comb["cascade_score"]), 4),
                        "cascade_pred": int(comb["cascade_pred"]),
                        "decided_by": comb["decided_by"],
                    }
                else:
                    last_comb = None
                    for t in escalated_tracks:
                        p_s1 = float(t["alteration"]["score"]) if t["alteration"].get("score") is not None else 0.0
                        s1_method = t["alteration"].get("method") or "Stage1"
                        if s1_method == "P3_Temporal_PE":
                            t_s1 = float(t["alteration"].get("threshold", T["stage1_temporal_threshold"]))
                        else:
                            t_s1 = float(
                                t["alteration"].get(
                                    "escalation_threshold",
                                    float(T["alteration_decision"]) + float(T["alteration_uncertainty_margin"]),
                                )
                            )
                        comb = combine_cascade_prediction(
                            p_stage1=p_s1,
                            t_stage1=t_s1,
                            has_face=True,
                            escalated=True,
                            p_skyra=sky_out["score"],
                            skyra_verdict=sky_out["verdict"],
                            t_skyra=t_sky,
                            skyra_artifacts=sky_out["artifacts"],
                        )
                        last_comb = comb
                        t["alteration"].update({
                            "stage1_score": t["alteration"].get("score"),
                            "stage1_threshold": round(t_s1, 4),
                            "score": round(float(comb["cascade_score"]), 4),
                            "threshold": round(t_sky, 4),
                            "status": "possible_alteration" if comb["cascade_pred"] == 1 else "no_alteration_indicated",
                            "method": f"{s1_method} -> Skyra-RL",
                            "decided_by": comb["decided_by"],
                            "skyra_score": round(float(sky_out["score"]), 4),
                            "skyra_verdict": sky_out["verdict"],
                            "skyra_artifacts": sky_out["artifacts"],
                            "skyra_reasoning": sky_out["reasoning"],
                        })
                    stage2_video_result = {
                        **sky_out,
                        "state": "available",
                        "triggered_by": "stage1_uncertain",
                        "cascade_score": round(float(last_comb["cascade_score"]), 4) if last_comb else None,
                        "cascade_pred": int(last_comb["cascade_pred"]) if last_comb else None,
                        "decided_by": last_comb["decided_by"] if last_comb else None,
                    }
                st.set("stage2", "done", f"Skyra-RL verdict: {sky_out['verdict']} (p={sky_out['score']:.2f}).", 0.90)
            except Exception as e:
                # Stage 2 failed: keep each track's Stage-1 result, show no Stage-2 score.
                reason = f"{type(e).__name__}: {e}"
                st.set("stage2", "failed", f"Skyra-RL inference failed: {reason}", 0.90)
                limitations.append(f"Stage-2 Skyra-RL verification failed: {reason}")
                stage2_video_result = {
                    "state": "failed",
                    "reason": reason,
                    "triggered_by": "no_face" if no_face_escalation else "stage1_uncertain",
                }
                for t in escalated_tracks:
                    t["alteration"]["decided_by"] = "Stage1_Only (Stage2 failed)"
                    for k in ("skyra_score", "skyra_verdict", "skyra_artifacts", "skyra_reasoning"):
                        t["alteration"].pop(k, None)
    timings["stage2"] = time.time() - t_s2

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

    outcome = _overall_outcome(track_list, identity_ok, stage2_video_result=stage2_video_result)
    return {"video": video_info, "faces_detected": len(detections), "tracks": track_list, "frames": frame_summ,
            "limitations": limitations, "model_status": registry.snapshot(), "thresholds": T,
            "threshold_sources": settings.THRESHOLD_SOURCES,
            "stage2_video_result": stage2_video_result,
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


def _overall_outcome(
    tracks: List[Dict[str, Any]],
    identity_ok: bool,
    stage2_video_result: Optional[Dict[str, Any]] = None,
) -> Dict[str, str]:
    """Strongest identity status across tracks, and strongest alteration status among matched tracks (or no-face Stage 2)."""
    if not tracks:
        alt = "not_assessed"
        if stage2_video_result and stage2_video_result.get("cascade_pred") is not None:
            alt = "possible_alteration" if stage2_video_result["cascade_pred"] == 1 else "no_alteration_indicated"
        return {"identity": "no_faces", "alteration": alt}
    if not identity_ok:
        return {"identity": "not_assessed", "alteration": "not_assessed"}
    id_rank = ["no_match", "uncertain", "possible_match"]
    alt_rank = ["not_assessed", "no_alteration_indicated", "uncertain", "possible_alteration"]
    ident = max((t["identity"]["status"] for t in tracks), key=id_rank.index)
    primary = [t for t in tracks if t["identity"]["status"] == "possible_match"]
    if not primary:
        primary = [t for t in tracks if t["identity"]["status"] == "uncertain"]
    alt = max((t["alteration"]["status"] for t in primary), key=alt_rank.index) if primary else "not_assessed"
    return {"identity": ident, "alteration": alt}
