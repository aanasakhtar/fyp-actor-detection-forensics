"""
2-GPU Resumable Stage-1 Paired-Temporal Feature & Degradation Twin Extractor.

Extracts fixed-length [T, D] penultimate embeddings, base probabilities, normalized
face bboxes, timestamps, SCRFD quality weights, and valid-frame masks from frozen
GenD (PE-L) and GenD (CLIP-L) backbones using paired temporal sampling (`T = 16`).

When `--with-degraded-view` is passed (for Training/Val), simultaneously applies one
video-consistent social-media degradation transform per video to extract the twin view
for compression-invariant consistency training.

Automatically spawns 2 parallel worker subprocesses pinned to CUDA_VISIBLE_DEVICES=0/1
when `--workers 2` and 2+ GPUs are detected, then merges all shards into `<output_dir>/features.pt`.
"""

import os
import sys
import gc
import json
import time
import zlib
import argparse
import threading
import subprocess
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

src_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src"))
if src_dir not in sys.path:
    sys.path.insert(0, src_dir)

from pipeline.utils.logging import get_logger
from pipeline.forensics.social_degradation import (
    sample_degradation_params,
    apply_social_media_degradation,
)

logger = get_logger("extract_stage1_features")


def _stream_pipe(pipe, prefix: str) -> None:
    for line in iter(pipe.readline, ""):
        txt = line.rstrip()
        if txt:
            print(f"{prefix} {txt}", flush=True)
    pipe.close()


def _stable_video_seed(sample_id: str, base_seed: int) -> int:
    return (int(base_seed) + int(zlib.crc32(sample_id.encode("utf-8")))) & 0xFFFFFFFF


def _save_atomic_torch(obj: Any, path: str) -> None:
    import torch

    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _merge_shard_records(
    samples: List[Dict[str, Any]],
    records_by_id: Dict[str, Dict[str, Any]],
    seq_len: int,
    d_pe: int,
    d_clip: int,
    with_degraded: bool,
) -> Dict[str, Any]:
    """Stack per-sample feature dicts into compact batched tensors for fast training/eval."""
    import torch

    n = len(samples)
    out: Dict[str, Any] = {
        "seq_len": int(seq_len),
        "d_pe": int(d_pe),
        "d_clip": int(d_clip),
        "with_degraded_view": bool(with_degraded),
        "sample_id": [],
        "tier": [],
        "source_dataset": [],
        "method": [],
        "super_category": [],
        "split": [],
        "is_fake": torch.zeros((n,), dtype=torch.bool),
        "has_face": torch.zeros((n,), dtype=torch.bool),
        "pe_embs": torch.zeros((n, seq_len, d_pe), dtype=torch.float16),
        "clip_embs": torch.zeros((n, seq_len, d_clip), dtype=torch.float16),
        "pe_probs": torch.zeros((n, seq_len), dtype=torch.float32),
        "clip_probs": torch.zeros((n, seq_len), dtype=torch.float32),
        "bboxes": torch.zeros((n, seq_len, 4), dtype=torch.float32),
        "timestamps": torch.zeros((n, seq_len), dtype=torch.float32),
        "quality_weights": torch.zeros((n, seq_len), dtype=torch.float32),
        "valid_mask": torch.zeros((n, seq_len), dtype=torch.bool),
    }
    if with_degraded:
        out["deg_pe_embs"] = torch.zeros((n, seq_len, d_pe), dtype=torch.float16)
        out["deg_clip_embs"] = torch.zeros((n, seq_len, d_clip), dtype=torch.float16)
        out["deg_pe_probs"] = torch.zeros((n, seq_len), dtype=torch.float32)
        out["deg_clip_probs"] = torch.zeros((n, seq_len), dtype=torch.float32)

    missing = 0
    for idx, s in enumerate(samples):
        sid = s["sample_id"]
        rec = records_by_id.get(sid)
        out["sample_id"].append(sid)
        out["tier"].append(s.get("tier", "Unknown"))
        out["source_dataset"].append(s.get("source_dataset", "Unknown"))
        out["method"].append(s.get("method", "Unknown"))
        out["super_category"].append(s.get("super_category", "Unknown"))
        out["split"].append(s.get("split", "test"))
        out["is_fake"][idx] = bool(s.get("is_fake", False))

        if rec is None:
            missing += 1
            continue

        out["has_face"][idx] = bool(rec["has_face"])
        out["pe_embs"][idx] = rec["pe_embs"]
        out["clip_embs"][idx] = rec["clip_embs"]
        out["pe_probs"][idx] = rec["pe_probs"]
        out["clip_probs"][idx] = rec["clip_probs"]
        out["bboxes"][idx] = rec["bboxes"]
        out["timestamps"][idx] = rec["timestamps"]
        out["quality_weights"][idx] = rec["quality_weights"]
        out["valid_mask"][idx] = rec["valid_mask"]
        if with_degraded and "deg_pe_embs" in rec:
            out["deg_pe_embs"][idx] = rec["deg_pe_embs"]
            out["deg_clip_embs"][idx] = rec["deg_clip_embs"]
            out["deg_pe_probs"][idx] = rec["deg_pe_probs"]
            out["deg_clip_probs"][idx] = rec["deg_clip_probs"]

    if missing > 0:
        logger.warning(f"Merged dataset has {missing}/{n} missing sample feature records.")
    return out


def run_worker(
    samples: List[Dict[str, Any]],
    shard_path: str,
    max_anchors: int,
    pair_stride: int,
    with_degraded: bool,
    pe_only: bool,
    batch_videos: int,
    worker_id: int,
    num_workers: int,
    seed: int,
) -> Tuple[int, int]:
    """Run paired-temporal face detection + embedding extraction on assigned shard."""
    import cv2
    import torch
    from pipeline.data.video_reader import VideoReader, SampledFrame
    from pipeline.detection.scrfd_detector import SCRFDDetector
    from pipeline.detection.detection_utils import FaceDetection
    from pipeline.preprocessing.face_alignment import align_face_gend
    from pipeline.preprocessing.face_cropping import crop_context_face
    from pipeline.evaluation.detection_metrics import compute_frame_quality_weight
    from pipeline.forensics.pe_detector import GenDPEDetector
    from pipeline.forensics.clip_detector import GenDCLIPDetector

    seq_len = max(1, int(max_anchors) * 2)
    my_samples = [s for i, s in enumerate(samples) if (i % num_workers) == worker_id]

    cached: Dict[str, Dict[str, Any]] = {}
    shard_d_pe: int = 1024
    shard_d_clip: int = 0 if pe_only else 1024
    if os.path.exists(shard_path):
        try:
            payload = torch.load(shard_path, map_location="cpu", weights_only=False)
            cached = payload.get("records", {})
            shard_d_pe = int(payload.get("d_pe", shard_d_pe))
            shard_d_clip = int(payload.get("d_clip", shard_d_clip))
        except Exception as e:
            logger.warning(f"[Worker {worker_id}] Could not reload shard '{shard_path}': {e}")

    pending = [s for s in my_samples if s["sample_id"] not in cached]
    prefix = f"[Extract w{worker_id}]"
    print(f"{prefix} Assigned={len(my_samples)} | Cached={len(my_samples) - len(pending)} | Pending={len(pending)}", flush=True)

    if not pending:
        return shard_d_pe, shard_d_clip

    detector = SCRFDDetector(conf_threshold=0.50)
    pe_model = GenDPEDetector()
    clip_model = None if pe_only else GenDCLIPDetector()

    if detector._app is None:
        raise RuntimeError(f"{prefix} SCRFD detector failed to initialize (refusing silent all-zero fallback).")
    if pe_model.model is None or ((not pe_only) and clip_model.model is None):
        raise RuntimeError(f"{prefix} GenD backbone failed to load cleanly.")

    d_pe = int(pe_model.model.feature_extractor.get_features_dim())
    d_clip = 0 if pe_only else int(clip_model.model.feature_extractor.get_features_dim())
    pe_size = pe_model.get_target_size()
    clip_size = None if pe_only else clip_model.get_target_size()

    def _detect_face(img_bgr: np.ndarray, f_idx: int, ts_sec: float) -> Optional[FaceDetection]:
        dets = detector.detect_frame(img_bgr, f_idx, ts_sec)
        if dets:
            return max(dets, key=lambda d: (d.bbox[2] - d.bbox[0]) * (d.bbox[3] - d.bbox[1]))
        h, w = img_bgr.shape[:2]
        if min(h, w) <= 640:
            pad_x, pad_y = int(w * 0.25), int(h * 0.25)
            padded = cv2.copyMakeBorder(img_bgr, pad_y, pad_y, pad_x, pad_x, borderType=cv2.BORDER_REPLICATE)
            dets_pad = detector.detect_frame(padded, f_idx, ts_sec)
            if dets_pad:
                best = max(dets_pad, key=lambda d: (d.bbox[2] - d.bbox[0]) * (d.bbox[3] - d.bbox[1]))
                bbox = best.bbox.copy()
                bbox[0] = max(0.0, bbox[0] - pad_x)
                bbox[1] = max(0.0, bbox[1] - pad_y)
                bbox[2] = min(float(w), bbox[2] - pad_x)
                bbox[3] = min(float(h), bbox[3] - pad_y)
                kps = best.landmarks_5.copy() if best.landmarks_5 is not None else None
                if kps is not None:
                    kps[:, 0] -= pad_x
                    kps[:, 1] -= pad_y
                return FaceDetection(f_idx, ts_sec, bbox, best.confidence, kps)
        return None

    t0 = time.time()
    processed = 0
    faces_found = 0
    flush_interval = max(1, batch_videos) * 4

    for b_start in range(0, len(pending), max(1, batch_videos)):
        batch = pending[b_start:b_start + max(1, batch_videos)]
        pe_crops_clean: List[np.ndarray] = []
        clip_crops_clean: List[np.ndarray] = []
        pe_crops_deg: List[np.ndarray] = []
        clip_crops_deg: List[np.ndarray] = []
        batch_slot_info: List[Dict[str, Any]] = []

        for sample in batch:
            sid = sample["sample_id"]
            media_type = sample.get("media_type", "video")
            frames: List[SampledFrame] = []
            try:
                if media_type == "image":
                    img = cv2.imread(sample["path"])
                    if img is not None:
                        frames = [SampledFrame(frame_index=0, timestamp_sec=0.0, image_bgr=img)]
                else:
                    reader = VideoReader(sample["path"])
                    frames = reader.sample_paired_temporal(num_anchors=max_anchors, pair_stride=pair_stride)
            except Exception as e:
                logger.warning(f"{prefix} Failed reading '{sample['path']}': {e}")
                frames = []

            deg_params = None
            if with_degraded:
                rng = np.random.default_rng(_stable_video_seed(sid, seed))
                deg_params = sample_degradation_params(rng, strength="medium")

            slot_indices: List[int] = []
            bboxes = torch.zeros((seq_len, 4), dtype=torch.float32)
            timestamps = torch.zeros((seq_len,), dtype=torch.float32)
            q_weights = torch.zeros((seq_len,), dtype=torch.float32)
            valid_mask = torch.zeros((seq_len,), dtype=torch.bool)

            for t_idx, frame in enumerate(frames[:seq_len]):
                timestamps[t_idx] = float(frame.timestamp_sec)
                primary = _detect_face(frame.image_bgr, frame.frame_index, frame.timestamp_sec)
                if primary is None:
                    continue

                fh, fw = frame.image_bgr.shape[:2]
                c_pe = align_face_gend(frame.image_bgr, primary.landmarks_5, target_size=pe_size, scale=1.30)
                if c_pe is None:
                    c_pe = crop_context_face(frame.image_bgr, primary.bbox, expansion_factor=1.30, target_size=pe_size)
                if c_pe is None:
                    continue

                if not pe_only and clip_size is not None:
                    c_clip = align_face_gend(frame.image_bgr, primary.landmarks_5, target_size=clip_size, scale=1.30)
                    if c_clip is None:
                        c_clip = crop_context_face(frame.image_bgr, primary.bbox, expansion_factor=1.30, target_size=clip_size)
                    if c_clip is None:
                        continue
                else:
                    c_clip = None

                q_wt = compute_frame_quality_weight(
                    frame.image_bgr, primary.bbox, primary.confidence, primary.landmarks_5
                )
                x1, y1, x2, y2 = [float(v) for v in primary.bbox[:4]]
                cx = 0.5 * (x1 + x2) / max(1.0, float(fw))
                cy = 0.5 * (y1 + y2) / max(1.0, float(fh))
                bw = max(0.0, x2 - x1) / max(1.0, float(fw))
                bh = max(0.0, y2 - y1) / max(1.0, float(fh))
                bboxes[t_idx] = torch.tensor([cx, cy, bw, bh], dtype=torch.float32)
                q_weights[t_idx] = float(q_wt)
                valid_mask[t_idx] = True

                pe_crops_clean.append(c_pe)
                if c_clip is not None:
                    clip_crops_clean.append(c_clip)
                if with_degraded and deg_params is not None:
                    pe_crops_deg.append(apply_social_media_degradation(c_pe, params=deg_params))
                    if c_clip is not None:
                        clip_crops_deg.append(apply_social_media_degradation(c_clip, params=deg_params))
                slot_indices.append(t_idx)

            batch_slot_info.append({
                "sample_id": sid,
                "slot_indices": slot_indices,
                "bboxes": bboxes,
                "timestamps": timestamps,
                "quality_weights": q_weights,
                "valid_mask": valid_mask,
            })

        pe_embs_c, pe_probs_c = pe_model.extract_embeddings_and_probs(pe_crops_clean, batch_size=64) if pe_crops_clean else (np.zeros((0, d_pe), np.float32), [])
        if (not pe_only) and clip_model is not None and clip_crops_clean:
            clip_embs_c, clip_probs_c = clip_model.extract_embeddings_and_probs(clip_crops_clean, batch_size=64)
        else:
            clip_embs_c, clip_probs_c = np.zeros((0, d_clip), np.float32), []

        if with_degraded:
            pe_embs_d, pe_probs_d = pe_model.extract_embeddings_and_probs(pe_crops_deg, batch_size=64) if pe_crops_deg else (np.zeros((0, d_pe), np.float32), [])
            if (not pe_only) and clip_model is not None and clip_crops_deg:
                clip_embs_d, clip_probs_d = clip_model.extract_embeddings_and_probs(clip_crops_deg, batch_size=64)
            else:
                clip_embs_d, clip_probs_d = np.zeros((0, d_clip), np.float32), []

        cursor = 0
        for info in batch_slot_info:
            k = len(info["slot_indices"])
            sid = info["sample_id"]
            t_pe_e = torch.zeros((seq_len, d_pe), dtype=torch.float16)
            t_cl_e = torch.zeros((seq_len, d_clip), dtype=torch.float16)
            t_pe_p = torch.zeros((seq_len,), dtype=torch.float32)
            t_cl_p = torch.zeros((seq_len,), dtype=torch.float32)

            if with_degraded:
                t_dpe_e = torch.zeros((seq_len, d_pe), dtype=torch.float16)
                t_dcl_e = torch.zeros((seq_len, d_clip), dtype=torch.float16)
                t_dpe_p = torch.zeros((seq_len,), dtype=torch.float32)
                t_dcl_p = torch.zeros((seq_len,), dtype=torch.float32)

            for offset, t_slot in enumerate(info["slot_indices"]):
                pos = cursor + offset
                t_pe_e[t_slot] = torch.from_numpy(pe_embs_c[pos]).half()
                t_pe_p[t_slot] = float(pe_probs_c[pos])
                if not pe_only:
                    t_cl_e[t_slot] = torch.from_numpy(clip_embs_c[pos]).half()
                    t_cl_p[t_slot] = float(clip_probs_c[pos])
                if with_degraded:
                    t_dpe_e[t_slot] = torch.from_numpy(pe_embs_d[pos]).half()
                    t_dpe_p[t_slot] = float(pe_probs_d[pos])
                    if not pe_only:
                        t_dcl_e[t_slot] = torch.from_numpy(clip_embs_d[pos]).half()
                        t_dcl_p[t_slot] = float(clip_probs_d[pos])

            cursor += k
            if k > 0:
                faces_found += 1
            rec_out: Dict[str, Any] = {
                "has_face": k > 0,
                "pe_embs": t_pe_e,
                "clip_embs": t_cl_e,
                "pe_probs": t_pe_p,
                "clip_probs": t_cl_p,
                "bboxes": info["bboxes"],
                "timestamps": info["timestamps"],
                "quality_weights": info["quality_weights"],
                "valid_mask": info["valid_mask"],
            }
            if with_degraded:
                rec_out["deg_pe_embs"] = t_dpe_e
                rec_out["deg_clip_embs"] = t_dcl_e
                rec_out["deg_pe_probs"] = t_dpe_p
                rec_out["deg_clip_probs"] = t_dcl_p

            cached[sid] = rec_out
        processed += len(batch)

        if processed % flush_interval == 0 or processed == len(pending):
            _save_atomic_torch({"d_pe": d_pe, "d_clip": d_clip, "records": cached}, shard_path)
            elapsed = time.time() - t0
            rate = processed / max(1e-3, elapsed)
            eta_m = ((len(pending) - processed) / max(1e-3, rate)) / 60.0
            cov = 100.0 * faces_found / max(1, processed)
            print(f"{prefix} {processed:5d}/{len(pending):5d} ({rate:.2f} vid/s | Face Cov: {cov:.1f}% | ETA: {eta_m:.1f} min)", flush=True)

    del pe_model, clip_model, detector
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return d_pe, d_clip


def _prewarm_models(pe_only: bool = False) -> None:
    """Download/unzip InsightFace and GenD model caches once in parent before multi-GPU spawn."""
    from pipeline.detection.scrfd_detector import SCRFDDetector
    from pipeline.forensics.pe_detector import GenDPEDetector
    from pipeline.forensics.clip_detector import GenDCLIPDetector

    print("[Feature Extractor] Pre-warming InsightFace + GenD caches cleanly before spawning GPUs...", flush=True)
    det = SCRFDDetector(conf_threshold=0.50)
    pe = GenDPEDetector(device="cpu")
    cl = None if pe_only else GenDCLIPDetector(device="cpu")
    if det._app is None:
        raise RuntimeError("Pre-warm failed: SCRFD detector could not initialize.")
    if pe.model is None or ((not pe_only) and cl.model is None):
        raise RuntimeError("Pre-warm failed: GenD backbone could not initialize.")
    del det, pe, cl
    gc.collect()


def seed_shards_from_features(
    seed_features_path: str,
    samples: List[Dict[str, Any]],
    output_dir: str,
    num_workers: int,
    seq_len: int,
    pe_only: bool,
    with_degraded: bool,
) -> int:
    """
    Populate `shard_{rank}.pt` files from an existing stacked `features.pt` cache so
    only newly added `sample_id`s need GPU feature extraction.
    """
    if not seed_features_path or not os.path.exists(seed_features_path):
        return 0

    import torch

    payload = torch.load(seed_features_path, map_location="cpu", weights_only=False)
    seed_seq = int(payload.get("seq_len", -1))
    seed_d_clip = int(payload.get("d_clip", 0))
    seed_deg = bool(payload.get("with_degraded_view", False))
    if seed_seq != int(seq_len) or (seed_d_clip == 0) != bool(pe_only) or seed_deg != bool(with_degraded):
        logger.warning(
            f"[Seed Features] Skipping cache '{seed_features_path}' due to incompatible shape/mode "
            f"(seq={seed_seq} vs {seq_len}, d_clip={seed_d_clip} vs pe_only={pe_only}, deg={seed_deg} vs {with_degraded})."
        )
        return 0

    seed_sids = payload.get("sample_id", [])
    sid_to_idx = {sid: idx for idx, sid in enumerate(seed_sids)}
    d_pe = int(payload.get("d_pe", 1024))
    d_clip = seed_d_clip

    total_seeded = 0
    nw = max(1, int(num_workers))
    for rank in range(nw):
        my_sids = [s["sample_id"] for i, s in enumerate(samples) if (i % nw) == rank]
        shard_p = os.path.join(output_dir, f"shard_{rank}.pt")
        records: Dict[str, Dict[str, Any]] = {}
        if os.path.exists(shard_p):
            try:
                existing = torch.load(shard_p, map_location="cpu", weights_only=False)
                records = existing.get("records", {})
            except Exception as e:
                logger.warning(f"[Seed Features] Could not reload '{shard_p}': {e}")

        added = 0
        for sid in my_sids:
            if sid in records:
                continue
            idx = sid_to_idx.get(sid)
            if idx is None:
                continue
            rec: Dict[str, Any] = {
                "has_face": bool(payload["has_face"][idx].item()),
                "pe_embs": payload["pe_embs"][idx].clone(),
                "clip_embs": payload["clip_embs"][idx].clone(),
                "pe_probs": payload["pe_probs"][idx].clone(),
                "clip_probs": payload["clip_probs"][idx].clone(),
                "bboxes": payload["bboxes"][idx].clone(),
                "timestamps": payload["timestamps"][idx].clone(),
                "quality_weights": payload["quality_weights"][idx].clone(),
                "valid_mask": payload["valid_mask"][idx].clone(),
            }
            if with_degraded:
                rec["deg_pe_embs"] = payload["deg_pe_embs"][idx].clone()
                rec["deg_clip_embs"] = payload["deg_clip_embs"][idx].clone()
                rec["deg_pe_probs"] = payload["deg_pe_probs"][idx].clone()
                rec["deg_clip_probs"] = payload["deg_clip_probs"][idx].clone()
            records[sid] = rec
            added += 1

        if added > 0:
            _save_atomic_torch({"d_pe": d_pe, "d_clip": d_clip, "records": records}, shard_p)
            total_seeded += added

    logger.info(
        f"[Seed Features] Seeded {total_seeded}/{len(samples)} sample records from '{seed_features_path}' "
        f"into {nw} shard(s); pending GPU extraction={len(samples) - total_seeded} (or existing shards)."
    )
    return total_seeded


def main():
    parser = argparse.ArgumentParser(description="Extract Stage-1 GenD paired-temporal features across GPUs.")
    parser.add_argument("--manifest", type=str, required=True, help="Path to train or master test manifest JSON.")
    parser.add_argument("--output-dir", type=str, required=True, help="Output directory for features.pt & shards.")
    parser.add_argument("--max-anchors", type=int, default=8, help="Temporal anchors (total frames = 2 * max_anchors = 16).")
    parser.add_argument("--pair-stride", type=int, default=2, help="Frame stride inside each temporal pair.")
    parser.add_argument("--with-degraded-view", action="store_true", help="Also extract video-consistent social-media degraded twin view.")
    parser.add_argument("--pe-only", action="store_true", help="Extract PE-L only (skip CLIP-L for ~40%% faster extraction).")
    parser.add_argument("--seed-features", type=str, default="", help="Optional existing features.pt cache to pre-populate shards.")
    parser.add_argument("--batch-videos", type=int, default=16)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--worker-id", type=int, default=-1)
    parser.add_argument("--num-workers", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    with open(args.manifest, "r", encoding="utf-8") as f:
        data = json.load(f)
    samples = data.get("samples", data) if isinstance(data, dict) else data
    seq_len = max(1, int(args.max_anchors) * 2)

    if args.worker_id >= 0:
        shard_p = os.path.join(args.output_dir, f"shard_{args.worker_id}.pt")
        run_worker(
            samples=samples,
            shard_path=shard_p,
            max_anchors=args.max_anchors,
            pair_stride=args.pair_stride,
            with_degraded=args.with_degraded_view,
            pe_only=args.pe_only,
            batch_videos=args.batch_videos,
            worker_id=args.worker_id,
            num_workers=max(1, args.num_workers),
            seed=args.seed,
        )
        return

    import torch

    n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    num_workers = max(1, min(args.workers, max(1, n_gpus)))

    if args.seed_features:
        seed_shards_from_features(
            seed_features_path=args.seed_features,
            samples=samples,
            output_dir=args.output_dir,
            num_workers=num_workers,
            seq_len=seq_len,
            pe_only=args.pe_only,
            with_degraded=args.with_degraded_view,
        )

    # Check if all samples are already present across shards (skip model prewarm/spawn cleanly)
    cached_sids = set()
    for rank in range(num_workers):
        sp = os.path.join(args.output_dir, f"shard_{rank}.pt")
        if os.path.exists(sp):
            try:
                pl = torch.load(sp, map_location="cpu", weights_only=False)
                cached_sids.update(pl.get("records", {}).keys())
            except Exception:
                pass
    pending_total = sum(1 for s in samples if s["sample_id"] not in cached_sids)

    if pending_total == 0:
        print(f"[Feature Extractor] All {len(samples)} samples already cached in shards -> skipping GPU workers.")
    elif num_workers > 1 and n_gpus >= 2:
        _prewarm_models(pe_only=args.pe_only)
        print(f"\n[Feature Extractor] Launching {num_workers} parallel GPU workers over {len(samples)} videos...")
        procs = []
        threads = []
        for rank in range(num_workers):
            env = dict(os.environ)
            env["CUDA_VISIBLE_DEVICES"] = str(rank)
            cmd = [
                sys.executable, "-u", __file__,
                "--manifest", args.manifest,
                "--output-dir", args.output_dir,
                "--max-anchors", str(args.max_anchors),
                "--pair-stride", str(args.pair_stride),
                "--batch-videos", str(args.batch_videos),
                "--worker-id", str(rank),
                "--num-workers", str(num_workers),
                "--seed", str(args.seed),
            ]
            if args.with_degraded_view:
                cmd.append("--with-degraded-view")
            if args.pe_only:
                cmd.append("--pe-only")
            p = subprocess.Popen(
                cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1
            )
            t = threading.Thread(target=_stream_pipe, args=(p.stdout, f"[GPU-{rank}]"), daemon=True)
            t.start()
            procs.append((rank, p))
            threads.append(t)

        for rank, p in procs:
            rc = p.wait()
            if rc != 0:
                raise RuntimeError(f"Feature extraction worker GPU-{rank} exited with code {rc}")
        for t in threads:
            t.join(timeout=5)
    else:
        shard_p = os.path.join(args.output_dir, "shard_0.pt")
        run_worker(
            samples=samples,
            shard_path=shard_p,
            max_anchors=args.max_anchors,
            pair_stride=args.pair_stride,
            with_degraded=args.with_degraded_view,
            pe_only=args.pe_only,
            batch_videos=args.batch_videos,
            worker_id=0,
            num_workers=1,
            seed=args.seed,
        )

    # Merge all shards into <output_dir>/features.pt
    merged_records: Dict[str, Dict[str, Any]] = {}
    d_pe, d_clip = 1024, (0 if args.pe_only else 1024)
    for rank in range(num_workers):
        shard_p = os.path.join(args.output_dir, f"shard_{rank}.pt")
        if os.path.exists(shard_p):
            payload = torch.load(shard_p, map_location="cpu", weights_only=False)
            d_pe = int(payload.get("d_pe", d_pe))
            d_clip = int(payload.get("d_clip", d_clip))
            merged_records.update(payload.get("records", {}))

    stacked = _merge_shard_records(
        samples=samples,
        records_by_id=merged_records,
        seq_len=seq_len,
        d_pe=d_pe,
        d_clip=d_clip,
        with_degraded=args.with_degraded_view,
    )
    out_path = os.path.join(args.output_dir, "features.pt")
    _save_atomic_torch(stacked, out_path)
    sz_mb = os.path.getsize(out_path) / (1024.0 * 1024.0)
    print(f"\n[+] Saved merged Stage-1 features ({len(samples)} videos, {sz_mb:.1f} MB) -> {out_path}")


if __name__ == "__main__":
    main()
