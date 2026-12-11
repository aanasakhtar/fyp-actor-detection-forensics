"""
2-Stage Hybrid Forensic Cascade Benchmark Runner.

Stage 1: Fast Facial Manipulation Screening (GenD PE-L + GenD CLIP-L with 4-TTA & Quality Gate)
Stage 2: Selective MLLM Full-Scene Reasoning (Skyra-RL / Skyra-SFT) on Stage-1 negatives/no-face

Features:
  - Resumable JSONL checkpointing per stage (`stage1_checkpoint.jsonl`, `stage2_checkpoint.jsonl`)
  - Optional `--resume-dir` import from prior Kaggle runs
  - Automatic 2-GPU data-parallel Stage-2 execution on dual-T4 (`CUDA_VISIBLE_DEVICES=0` & `1`)
  - Evaluation strictly reporting BalAcc, RawAcc, and AUROC (zero MCC) across Overall,
    Per-Tier, Per-Super-Category, Per-Real-Subset, and Per-Method breakdowns.
"""

import os
import sys
import gc
import csv
import json
import time
import argparse
import threading
import subprocess
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

src_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src"))
if src_dir not in sys.path:
    sys.path.insert(0, src_dir)

from pipeline.forensics.hybrid_cascade import (
    HybridCascadeConfig,
    VALID_ROUTING_MODES,
    compute_stage1_score,
    should_escalate_to_stage2,
    evaluate_cascade_variants,
)
from pipeline.utils.logging import get_logger

logger = get_logger("benchmark_hybrid_cascade")


def load_jsonl_checkpoint(path: str) -> Dict[str, Dict[str, Any]]:
    """Load checkpoint records keyed by sample_id."""
    records: Dict[str, Dict[str, Any]] = {}
    if not path or not os.path.exists(path):
        return records
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                sid = rec.get("sample_id")
                if sid:
                    records[sid] = rec
            except Exception:
                continue
    return records


def _import_resume_checkpoints(output_dir: str, resume_dir: str) -> None:
    """Copy/merge checkpoint records (including worker shards) from --resume-dir into output_dir."""
    if not resume_dir or not os.path.exists(resume_dir):
        return

    # 1. Stage-1 checkpoint
    s1_src = os.path.join(resume_dir, "stage1_checkpoint.jsonl")
    s1_dst = os.path.join(output_dir, "stage1_checkpoint.jsonl")
    if os.path.exists(s1_src):
        existing = load_jsonl_checkpoint(s1_dst)
        imported = load_jsonl_checkpoint(s1_src)
        added = 0
        with open(s1_dst, "a", encoding="utf-8") as out_f:
            for sid, rec in imported.items():
                if sid not in existing:
                    out_f.write(json.dumps(rec) + "\n")
                    added += 1
        if added > 0:
            logger.info(f"Imported {added} cached records from '{s1_src}' -> '{s1_dst}'.")

    # 2. Stage-2 checkpoint + any worker shards (preferring non-Error verdicts)
    s2_dst = os.path.join(output_dir, "stage2_checkpoint.jsonl")
    s2_existing = load_jsonl_checkpoint(s2_dst)
    s2_sources = [os.path.join(resume_dir, "stage2_checkpoint.jsonl")] + sorted(
        os.path.join(resume_dir, fn)
        for fn in os.listdir(resume_dir)
        if fn.startswith("stage2_worker_") and fn.endswith(".jsonl")
    )
    s2_added = 0
    for src in s2_sources:
        if not os.path.exists(src):
            continue
        for sid, rec in load_jsonl_checkpoint(src).items():
            cur = s2_existing.get(sid)
            if cur is None or (cur.get("skyra_verdict") == "Error" and rec.get("skyra_verdict") != "Error"):
                s2_existing[sid] = rec
                s2_added += 1
    if s2_added > 0:
        with open(s2_dst, "w", encoding="utf-8") as out_f:
            for sid in sorted(s2_existing.keys()):
                out_f.write(json.dumps(s2_existing[sid]) + "\n")
        logger.info(f"Imported/updated {s2_added} Stage-2 records from '{resume_dir}' -> '{s2_dst}'.")

    # 3. Reasoning logs + any worker reasoning shards
    r_dst = os.path.join(output_dir, "skyra_stage2_reasoning.jsonl")
    r_existing = load_jsonl_checkpoint(r_dst)
    r_sources = [os.path.join(resume_dir, "skyra_stage2_reasoning.jsonl")] + sorted(
        os.path.join(resume_dir, fn)
        for fn in os.listdir(resume_dir)
        if fn.startswith("skyra_stage2_reasoning_") and fn.endswith(".jsonl")
    )
    r_added = 0
    for src in r_sources:
        if not os.path.exists(src):
            continue
        for sid, rec in load_jsonl_checkpoint(src).items():
            cur = r_existing.get(sid)
            if cur is None or (cur.get("verdict") == "Error" and rec.get("verdict") != "Error"):
                r_existing[sid] = rec
                r_added += 1
    if r_added > 0:
        with open(r_dst, "w", encoding="utf-8") as out_f:
            for sid in sorted(r_existing.keys()):
                out_f.write(json.dumps(r_existing[sid]) + "\n")
        logger.info(f"Imported/updated {r_added} Skyra reasoning records from '{resume_dir}' -> '{r_dst}'.")


def _load_all_stage2_records(output_dir: str) -> Dict[str, Dict[str, Any]]:
    """Merge main stage2_checkpoint.jsonl and any worker shard JSONLs."""
    merged = load_jsonl_checkpoint(os.path.join(output_dir, "stage2_checkpoint.jsonl"))
    for fn in sorted(os.listdir(output_dir)):
        if fn.startswith("stage2_worker_") and fn.endswith(".jsonl"):
            shard = load_jsonl_checkpoint(os.path.join(output_dir, fn))
            merged.update(shard)
    return merged


def _merge_worker_shards(output_dir: str) -> None:
    """Consolidate stage2_worker_*.jsonl and skyra_stage2_reasoning_*.jsonl into canonical files."""
    merged_ckpt = _load_all_stage2_records(output_dir)
    if merged_ckpt:
        dst_ckpt = os.path.join(output_dir, "stage2_checkpoint.jsonl")
        with open(dst_ckpt, "w", encoding="utf-8") as f:
            for sid in sorted(merged_ckpt.keys()):
                f.write(json.dumps(merged_ckpt[sid]) + "\n")

    reason_merged: Dict[str, Dict[str, Any]] = load_jsonl_checkpoint(
        os.path.join(output_dir, "skyra_stage2_reasoning.jsonl")
    )
    for fn in sorted(os.listdir(output_dir)):
        if fn.startswith("skyra_stage2_reasoning_") and fn.endswith(".jsonl"):
            reason_merged.update(load_jsonl_checkpoint(os.path.join(output_dir, fn)))
    if reason_merged:
        dst_reason = os.path.join(output_dir, "skyra_stage2_reasoning.jsonl")
        with open(dst_reason, "w", encoding="utf-8") as f:
            for sid in sorted(reason_merged.keys()):
                f.write(json.dumps(reason_merged[sid]) + "\n")


def load_manifest_samples(manifest_path: str, tiers_filter: Optional[List[str]] = None) -> List[Dict[str, Any]]:
    with open(manifest_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    samples = data.get("samples", data) if isinstance(data, dict) else data
    if tiers_filter:
        allowed = {t.lower() for t in tiers_filter}
        samples = [s for s in samples if s.get("tier", "").lower() in allowed]
    return list(samples)


def run_stage1(
    samples: List[Dict[str, Any]],
    output_dir: str,
    max_frames: int = 8,
    batch_videos: int = 16,
    use_tta: bool = True,
) -> Dict[str, Dict[str, Any]]:
    """Run SCRFD + GenD (PE-L & CLIP-L) Enhanced 4-TTA screening across all videos."""
    ckpt_path = os.path.join(output_dir, "stage1_checkpoint.jsonl")
    completed = load_jsonl_checkpoint(ckpt_path)

    required_keys = {"GenD (PE-L)", "GenD (CLIP-L)"}
    pending = [
        s for s in samples
        if s["sample_id"] not in completed
        or not required_keys.issubset(set(completed[s["sample_id"]].get("scores", {}).keys()))
    ]
    print(f"\n[STAGE 1: GenD Facial Screening] Cached: {len(samples) - len(pending)}/{len(samples)} | Remaining: {len(pending)}")
    if not pending:
        return completed

    import cv2
    import torch
    from pipeline.data.video_reader import VideoReader, SampledFrame
    from pipeline.detection.scrfd_detector import SCRFDDetector
    from pipeline.detection.detection_utils import FaceDetection
    from pipeline.preprocessing.face_alignment import align_face_gend
    from pipeline.preprocessing.face_cropping import crop_context_face, extract_tta_face_views
    from pipeline.evaluation.detection_metrics import (
        compute_frame_quality_weight,
        aggregate_quality_weighted_scores,
    )
    from pipeline.forensics.pe_detector import GenDPEDetector
    from pipeline.forensics.clip_detector import GenDCLIPDetector

    detector = SCRFDDetector(conf_threshold=0.50)
    face_models = {
        "GenD (PE-L)": GenDPEDetector(),
        "GenD (CLIP-L)": GenDCLIPDetector(),
    }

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

    t_start = time.time()
    faces_found_videos = 0
    processed = 0

    with open(ckpt_path, "a", encoding="utf-8") as ckpt_f:
        for b_start in range(0, len(pending), max(1, batch_videos)):
            batch = pending[b_start:b_start + max(1, batch_videos)]
            batch_crops: Dict[str, List[np.ndarray]] = {m: [] for m in face_models}
            batch_meta: List[Tuple[Dict[str, Any], int, Dict[str, int], Dict[str, List[Tuple[int, float]]]]] = []

            for sample in batch:
                crop_counts = {m: 0 for m in face_models}
                frame_specs: Dict[str, List[Tuple[int, float]]] = {m: [] for m in face_models}
                vid_faces = 0

                try:
                    reader = VideoReader(sample["path"])
                    frames: List[SampledFrame] = reader.sample_uniform(max_frames=max_frames)
                except Exception as e:
                    logger.warning(f"[Stage 1] Failed reading '{sample['path']}': {e}")
                    frames = []

                for f in frames:
                    primary = _detect_face(f.image_bgr, f.frame_index, f.timestamp_sec)
                    if primary is None:
                        continue
                    vid_faces += 1
                    q_wt = (
                        compute_frame_quality_weight(f.image_bgr, primary.bbox, primary.confidence, primary.landmarks_5)
                        if use_tta else 1.0
                    )
                    for m_name, model in face_models.items():
                        t_sz = model.get_target_size() if hasattr(model, "get_target_size") else (224, 224)
                        if use_tta:
                            views = extract_tta_face_views(
                                f.image_bgr, primary.bbox, primary.landmarks_5,
                                target_size=t_sz, base_scale=1.30, use_alignment=True,
                            )
                        else:
                            c = align_face_gend(f.image_bgr, primary.landmarks_5, target_size=t_sz, scale=1.30)
                            if c is None:
                                c = crop_context_face(f.image_bgr, primary.bbox, expansion_factor=1.30, target_size=t_sz)
                            views = [c] if c is not None else []
                        if views:
                            batch_crops[m_name].extend(views)
                            crop_counts[m_name] += len(views)
                            frame_specs[m_name].append((len(views), q_wt))

                if vid_faces > 0:
                    faces_found_videos += 1
                processed += 1
                batch_meta.append((sample, vid_faces, crop_counts, frame_specs))

            batch_preds: Dict[str, List[float]] = {}
            for m_name, model in face_models.items():
                crops = batch_crops[m_name]
                batch_preds[m_name] = model.predict_crops(crops, batch_size=64) if crops else []

            cursors = {m: 0 for m in face_models}
            for sample, vid_faces, crop_counts, frame_specs in batch_meta:
                vid_scores: Dict[str, float] = {}
                for m_name, model in face_models.items():
                    cnt = crop_counts[m_name]
                    raw = batch_preds[m_name][cursors[m_name]:cursors[m_name] + cnt]
                    cursors[m_name] += cnt
                    if not raw:
                        vid_scores[m_name] = 0.0
                    elif use_tta:
                        f_scores, f_weights = [], []
                        p_cur = 0
                        for n_v, q_wt in frame_specs[m_name]:
                            sub = raw[p_cur:p_cur + n_v]
                            p_cur += n_v
                            if sub:
                                f_scores.append(float(np.mean(sub)))
                                f_weights.append(q_wt)
                        vid_scores[m_name] = round(
                            float(aggregate_quality_weighted_scores(f_scores, f_weights, trim_ratio=0.15)),
                            5,
                        )
                    else:
                        vid_scores[m_name] = round(float(model.aggregate_scores(raw)), 5)

                vid_scores["GenD (Ensemble)"] = round(
                    compute_stage1_score(vid_scores.get("GenD (PE-L)"), vid_scores.get("GenD (CLIP-L)"), mode="ensemble"),
                    5,
                )
                rec = {
                    "sample_id": sample["sample_id"],
                    "tier": sample["tier"],
                    "source_dataset": sample.get("source_dataset", "Unknown"),
                    "method": sample["method"],
                    "super_category": sample["super_category"],
                    "is_fake": bool(sample["is_fake"]),
                    "has_face": vid_faces > 0,
                    "faces_detected": int(vid_faces),
                    "scores": vid_scores,
                }
                completed[sample["sample_id"]] = rec
                ckpt_f.write(json.dumps(rec) + "\n")
            ckpt_f.flush()

            done = min(b_start + max(1, batch_videos), len(pending))
            if done == len(pending) or done % (max(1, batch_videos) * 4) == 0:
                elapsed = time.time() - t_start
                rate = done / max(1e-3, elapsed)
                eta_m = ((len(pending) - done) / max(1e-3, rate)) / 60.0
                cov = 100.0 * faces_found_videos / max(1, processed)
                print(f"  [Stage 1] {done:5d}/{len(pending):5d} ({rate:.2f} vid/s | Face Cov: {cov:.1f}% | ETA: {eta_m:.1f} min)")

    # Release Stage-1 GPU VRAM cleanly before Stage-2 loads Skyra-RL
    del face_models, detector
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return completed


def _stream_pipe(pipe, prefix: str) -> None:
    for line in iter(pipe.readline, ""):
        txt = line.rstrip()
        if txt:
            print(f"{prefix} {txt}", flush=True)
    pipe.close()


def run_stage2(
    samples: List[Dict[str, Any]],
    stage1_map: Dict[str, Dict[str, Any]],
    output_dir: str,
    config: HybridCascadeConfig,
    skyra_model: str = "skyra-rl",
    skyra_backend: str = "transformers",
    skyra_frames: int = 8,
    skyra_max_tokens: int = 256,
    skyra_4bit: bool = False,
    skyra_workers: int = 0,
    skyra_enhanced: bool = False,
    run_skyra_on_all: bool = False,
    retry_errors: bool = False,
    worker_rank: int = -1,
    worker_total: int = 1,
    manifest_path: str = "",
    tiers_filter: Optional[List[str]] = None,
) -> Dict[str, Dict[str, Any]]:
    """Run selective Stage-2 Skyra-RL inspection on Stage-1 negatives & no-face videos."""
    # Determine escalation queue deterministically from Stage 1 outputs
    escalated_queue: List[Dict[str, Any]] = []
    no_face_esc = 0
    for s in samples:
        sid = s["sample_id"]
        s1 = stage1_map.get(sid, {})
        sc = s1.get("scores", {})
        has_face = bool(s1.get("has_face", False))
        if run_skyra_on_all:
            esc = True
        else:
            esc, reason = should_escalate_to_stage2(
                sc.get("GenD (PE-L)"), sc.get("GenD (CLIP-L)"), has_face, config
            )
            if esc and reason == "no_face_detected":
                no_face_esc += 1
        if esc:
            escalated_queue.append(s)

    completed_s2 = _load_all_stage2_records(output_dir)
    pending = [
        s for s in escalated_queue
        if s["sample_id"] not in completed_s2
        or (retry_errors and completed_s2[s["sample_id"]].get("skyra_verdict") == "Error")
    ]
    n_err_retry = sum(
        1 for s in pending
        if s["sample_id"] in completed_s2 and completed_s2[s["sample_id"]].get("skyra_verdict") == "Error"
    )

    if worker_rank < 0:
        exited = len(samples) - len(escalated_queue)
        saved_pct = 100.0 * exited / max(1, len(samples))
        err_msg = f" (incl. {n_err_retry} Error retries)" if n_err_retry > 0 else ""
        print(
            f"\n[STAGE 2 ROUTING] Total={len(samples)} | Stage-1 Exited Fake={exited} ({saved_pct:.1f}% GPU saved) | "
            f"Escalated to Skyra={len(escalated_queue)} (No-face={no_face_esc}) | "
            f"Cached={len(escalated_queue) - len(pending)} | Pending={len(pending)}{err_msg}"
        )

    if not pending:
        _merge_worker_shards(output_dir)
        return _load_all_stage2_records(output_dir)

    import torch

    # Coordinator: optionally spawn 2 data-parallel worker processes across dual T4s
    if worker_rank < 0:
        n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
        eff_workers = skyra_workers if skyra_workers > 0 else (2 if (n_gpus >= 2 and skyra_4bit) else 1)
        if eff_workers > 1 and len(pending) >= eff_workers and manifest_path:
            print(f"[STAGE 2] Launching {eff_workers} data-parallel GPU workers (4bit={skyra_4bit})...")
            procs: List[subprocess.Popen] = []
            threads: List[threading.Thread] = []
            for r in range(eff_workers):
                env = os.environ.copy()
                env["CUDA_VISIBLE_DEVICES"] = str(r)
                cmd = [
                    sys.executable, "-u", os.path.abspath(__file__),
                    "--manifest", manifest_path,
                    "--output-dir", output_dir,
                    "--stage", "stage2",
                    "--routing-mode", config.routing_mode,
                    "--t-pe", str(config.t_pe),
                    "--t-clip", str(config.t_clip),
                    "--t-ensemble", str(config.t_ensemble),
                    "--skyra-model", skyra_model,
                    "--skyra-backend", skyra_backend,
                    "--skyra-frames", str(skyra_frames),
                    "--skyra-max-tokens", str(skyra_max_tokens),
                    "--worker-rank", str(r),
                    "--worker-total", str(eff_workers),
                ]
                if skyra_4bit:
                    cmd.append("--skyra-4bit")
                if skyra_enhanced:
                    cmd.append("--skyra-enhanced")
                if run_skyra_on_all:
                    cmd.append("--run-skyra-on-all")
                if retry_errors:
                    cmd.append("--retry-errors")
                if tiers_filter:
                    cmd.extend(["--tiers", *tiers_filter])

                p = subprocess.Popen(
                    cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=env
                )
                procs.append(p)
                t = threading.Thread(target=_stream_pipe, args=(p.stdout, f"[GPU-{r}]"), daemon=True)
                t.start()
                threads.append(t)

            for p in procs:
                rc = p.wait()
                if rc != 0:
                    raise RuntimeError(f"Stage 2 GPU worker exited with code {rc}")
            for t in threads:
                t.join(timeout=5.0)

            _merge_worker_shards(output_dir)
            return _load_all_stage2_records(output_dir)

    # Single-worker execution loop (rank -1 defaults to rank 0 of 1)
    my_rank = max(0, worker_rank)
    my_total = max(1, worker_total)
    my_pending = [s for idx, s in enumerate(pending) if idx % my_total == my_rank]
    if not my_pending:
        return completed_s2

    from pipeline.forensics.skyra_detector import (
        SkyraVideoDetector,
        SKYRA_RL_MODEL_ID,
        SKYRA_SFT_MODEL_ID,
    )

    model_id = SKYRA_SFT_MODEL_ID if skyra_model == "skyra-sft" else SKYRA_RL_MODEL_ID
    skyra = SkyraVideoDetector(
        model_id=model_id,
        backend=skyra_backend,
        load_in_4bit=skyra_4bit,
        num_frames=skyra_frames,
        max_new_tokens=skyra_max_tokens,
        sharp_frame_selection=skyra_enhanced,
        enhanced_tta=skyra_enhanced,
    )

    ckpt_file = (
        os.path.join(output_dir, f"stage2_worker_{my_rank}.jsonl")
        if worker_rank >= 0
        else os.path.join(output_dir, "stage2_checkpoint.jsonl")
    )
    reason_file = (
        os.path.join(output_dir, f"skyra_stage2_reasoning_{my_rank}.jsonl")
        if worker_rank >= 0
        else os.path.join(output_dir, "skyra_stage2_reasoning.jsonl")
    )

    t_start = time.time()
    with open(ckpt_file, "a", encoding="utf-8") as ck_f, open(reason_file, "a", encoding="utf-8") as r_f:
        for i, sample in enumerate(my_pending, start=1):
            if not os.path.exists(sample["path"]):
                logger.warning(f"[Skyra w{my_rank}] Missing video file '{sample['path']}' for {sample['sample_id']}. Skipping.")
                continue
            res = skyra.predict_video(sample["path"])
            s2_rec = {
                "sample_id": sample["sample_id"],
                "p_skyra": round(float(res["score"]), 6),
                "skyra_verdict": res["verdict"],
                "artifacts": res.get("artifacts", []),
            }
            completed_s2[sample["sample_id"]] = s2_rec
            ck_f.write(json.dumps(s2_rec) + "\n")
            ck_f.flush()

            r_rec = {
                "sample_id": sample["sample_id"],
                "tier": sample["tier"],
                "method": sample["method"],
                "super_category": sample["super_category"],
                "is_fake": bool(sample["is_fake"]),
                "p_skyra": round(float(res["score"]), 6),
                "verdict": res["verdict"],
                "artifacts": res.get("artifacts", []),
                "reasoning": res.get("reasoning", ""),
            }
            r_f.write(json.dumps(r_rec) + "\n")
            r_f.flush()

            if i <= 3 or i % 5 == 0 or i == len(my_pending):
                elapsed = time.time() - t_start
                rate = i / max(1e-3, elapsed)
                eta_m = ((len(my_pending) - i) / max(1e-3, rate)) / 60.0
                print(
                    f"  [Skyra w{my_rank}] {i:4d}/{len(my_pending):4d} ({rate:.3f} vid/s | ETA: {eta_m:.1f} min) "
                    f"| {sample['method']} -> {res['verdict']} ({res['score']:.4f})",
                    flush=True,
                )

    del skyra
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    if worker_rank < 0:
        _merge_worker_shards(output_dir)
        return _load_all_stage2_records(output_dir)
    return completed_s2


def _print_cascade_tables(results: Dict[str, Any]) -> None:
    esc = results["escalation_stats"]
    print("\n" + "=" * 102)
    print(f"  TABLE 1: MASTER BENCHMARK OVERALL PERFORMANCE (N = {esc['total_videos']} VIDEOS)")
    print(
        f"  Routing: {esc['routing_mode'].upper()} | Stage-1 Exits: {esc['stage1_exited_count']} "
        f"({esc['gpu_compute_saved_pct']:.1f}% Skyra Compute Saved) | Escalated: {esc['stage2_escalated_count']} "
        f"(No-Face={esc['no_face_escalated_count']}, Skyra Rescued={esc['skyra_rescued_fakes_count']}, Added FP={esc['skyra_added_fps_count']})"
    )
    print("=" * 102)
    print(f"{'Model / Cascade Variant':38s} | {'Cutoff':7s} | {'BalAcc':8s} | {'RawAcc':8s} | {'AUROC':7s} | {'TPR':7s} | {'TNR':7s}")
    print("-" * 102)
    for label, m in results["overall"].items():
        print(
            f"{label[:38]:38s} | {m['threshold']:7.3f} | {m['bal_acc']*100:7.2f}% | "
            f"{m['raw_acc']*100:7.2f}% | {m['roc_auc']:7.4f} | {m['tpr']*100:6.2f}% | {m['tnr']*100:6.2f}%"
        )

    print("\n" + "=" * 108)
    print("  TABLE 2: PER-TIER BREAKDOWN (BALANCED ACC, RAW ACC & AUROC)")
    print("=" * 108)
    print(f"{'Tier':20s} | {'Fake/Real':10s} | {'GenD (Ensemble)':24s} | {'GenD (CLIP-L)':24s} | {'2-Stage Cascade (Ens)':24s}")
    print("-" * 108)
    for tier, info in results["per_tier"].items():
        ens = info["models"]["GenD (Ensemble)"]
        clp = info["models"]["GenD (CLIP-L)"]
        cas = info["models"]["2-Stage Cascade (Ensemble)"]
        cnt = f"{info['n_fake']}/{info['n_real_eval']}"
        print(
            f"{tier[:20]:20s} | {cnt:10s} | "
            f"B:{ens['bal_acc']*100:5.1f}% A:{ens['roc_auc']:.3f} R:{ens['raw_acc']*100:5.1f}% | "
            f"B:{clp['bal_acc']*100:5.1f}% A:{clp['roc_auc']:.3f} R:{clp['raw_acc']*100:5.1f}% | "
            f"B:{cas['bal_acc']*100:5.1f}% A:{cas['roc_auc']:.3f} R:{cas['raw_acc']*100:5.1f}%"
        )

    print("\n" + "=" * 108)
    print("  TABLE 3: PER-MANIPULATION SUPER-CATEGORY BREAKDOWN")
    print("=" * 108)
    print(f"{'Category':18s} | {'Fake/Real':10s} | {'GenD (Ensemble)':24s} | {'GenD (CLIP-L)':24s} | {'2-Stage Cascade (Ens)':24s}")
    print("-" * 108)
    for sc, info in results["per_super_category"].items():
        ens = info["models"]["GenD (Ensemble)"]
        clp = info["models"]["GenD (CLIP-L)"]
        cas = info["models"]["2-Stage Cascade (Ensemble)"]
        cnt = f"{info['n_fake']}/{info['n_real_eval']}"
        print(
            f"{sc[:18]:18s} | {cnt:10s} | "
            f"B:{ens['bal_acc']*100:5.1f}% A:{ens['roc_auc']:.3f} R:{ens['raw_acc']*100:5.1f}% | "
            f"B:{clp['bal_acc']*100:5.1f}% A:{clp['roc_auc']:.3f} R:{clp['raw_acc']*100:5.1f}% | "
            f"B:{cas['bal_acc']*100:5.1f}% A:{cas['roc_auc']:.3f} R:{cas['raw_acc']*100:5.1f}%"
        )

    print("\n" + "=" * 96)
    print("  TABLE 4: NEGATIVE CLASS SPECIFICITY BY REAL SUBSET (% CORRECTLY CLASSIFIED REAL)")
    print("=" * 96)
    print(f"{'Real Subset':22s} | {'N':5s} | {'PE-L':8s} | {'CLIP-L':8s} | {'Ensemble':8s} | {'Cascade(CLIP)':13s} | {'Cascade(Ens)':13s}")
    print("-" * 96)
    for rm, info in results["per_real_subset"].items():
        sp = info["specificity"]
        print(
            f"{rm[:22]:22s} | {info['n_real']:5d} | {sp['GenD (PE-L)']*100:7.2f}% | "
            f"{sp['GenD (CLIP-L)']*100:7.2f}% | {sp['GenD (Ensemble)']*100:7.2f}% | "
            f"{sp['2-Stage Cascade (CLIP)']*100:12.2f}% | {sp['2-Stage Cascade (Ensemble)']*100:12.2f}%"
        )

    print("\n" + "=" * 114)
    print(f"  TABLE 5: PER-METHOD BREAKDOWN ACROSS ALL {len(results['per_method'])} METHODS")
    print("=" * 114)
    print(
        f"{'Method':28s} | {'Cat':14s} | {'N':4s} | {'GenD Ens Bal/AUC':18s} | "
        f"{'Cascade Ens Bal/Raw/AUC':25s} | {'dBalAcc':8s} | {'dAUROC':8s}"
    )
    print("-" * 114)
    for meth, info in sorted(results["per_method"].items(), key=lambda kv: (kv[1]["tier"], kv[1]["super_category"], kv[0])):
        me = info["models"]["GenD (Ensemble)"]
        mc = info["models"]["2-Stage Cascade (Ensemble)"]
        print(
            f"{meth[:28]:28s} | {info['super_category'][:14]:14s} | {info['n_fake']:4d} | "
            f"{me['bal_acc']*100:6.2f}% / {me['roc_auc']:.4f} | "
            f"{mc['bal_acc']*100:6.2f}% / {mc['raw_acc']*100:6.2f}% / {mc['roc_auc']:.4f} | "
            f"{info['delta_bal_acc']*100:+7.2f}% | {info['delta_auroc']:+7.4f}"
        )
    print("=" * 114 + "\n")


def plot_cascade_dashboard(
    merged_records: List[Dict[str, Any]],
    results: Dict[str, Any],
    save_path: str,
) -> None:
    """Render 4-panel dashboard strictly showing BalAcc, RawAcc, and AUROC (zero MCC)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_curve

    from pipeline.forensics.hybrid_cascade import _extract_record_fields, _score_cascade_variant

    cfg = HybridCascadeConfig(**results["config"])
    norm = [_extract_record_fields(r) for r in merged_records]
    cas_ens = _score_cascade_variant(norm, "ensemble", cfg)
    cas_clip = _score_cascade_variant(norm, "clip", cfg)
    y_all = np.array([1 if r["is_fake"] else 0 for r in norm])

    fig, axes = plt.subplots(2, 2, figsize=(19, 13), dpi=150)

    # Panel 1: ROC Curves
    ax1 = axes[0, 0]
    if len(set(y_all.tolist())) >= 2:
        curves = [
            ("GenD (PE-L)", [r["p_pe"] for r in norm], "#1976D2"),
            ("GenD (CLIP-L)", [r["p_clip"] for r in norm], "#388E3C"),
            ("GenD (Ensemble)", [r["p_ensemble"] for r in norm], "#F57C00"),
            ("2-Stage Cascade (Ensemble -> Skyra)", [r["cascade_score"] for r in cas_ens], "#7B1FA2"),
            ("2-Stage Cascade (CLIP -> Skyra)", [r["cascade_score"] for r in cas_clip], "#D32F2F"),
        ]
        for label, vec, col in curves:
            fpr, tpr, _ = roc_curve(y_all, vec)
            auc_v = results["overall"].get(label, results["overall"].get(f"GenD (PE-L) @ {cfg.t_pe:.3f}", {})).get("roc_auc")
            if auc_v is None:
                from sklearn.metrics import roc_auc_score
                auc_v = float(roc_auc_score(y_all, vec))
            ax1.plot(fpr, tpr, color=col, lw=2.2, label=f"{label} (AUROC={auc_v:.4f})")
        ax1.plot([0, 1], [0, 1], "k--", lw=1.1, alpha=0.6)
        ax1.legend(loc="lower right", fontsize=8.5, framealpha=0.92)
    ax1.set_title("OVERALL MASTER BENCHMARK: ROC CURVES", fontsize=12, fontweight="bold")
    ax1.set_xlabel("FPR on Real (1 - Specificity)", fontweight="bold")
    ax1.set_ylabel("TPR (Deepfake Recall)", fontweight="bold")
    ax1.grid(True, linestyle="--", alpha=0.5)

    # Panel 2: Overall BalAcc, RawAcc & AUROC comparison
    ax2 = axes[0, 1]
    compare_keys = [
        f"GenD (PE-L) @ {cfg.t_pe:.3f}",
        f"GenD (CLIP-L) @ {cfg.t_clip:.3f}",
        f"GenD (Ensemble) @ {cfg.t_ensemble:.3f}",
        "2-Stage Cascade (CLIP -> Skyra)",
        "2-Stage Cascade (Ensemble -> Skyra)",
    ]
    short_lbls = ["GenD\nPE-L", "GenD\nCLIP-L", "GenD\nEns", "Cascade\n(CLIP)", "Cascade\n(Ens)"]
    x = np.arange(len(compare_keys))
    w = 0.25
    b_bal = [results["overall"][k]["bal_acc"] * 100.0 for k in compare_keys]
    b_raw = [results["overall"][k]["raw_acc"] * 100.0 for k in compare_keys]
    b_auc = [results["overall"][k]["roc_auc"] * 100.0 for k in compare_keys]
    for grp, col, lbl in [
        (ax2.bar(x - w, b_bal, w, label="BalAcc (%)", color="#1565C0"), "#1565C0", "BalAcc"),
        (ax2.bar(x, b_raw, w, label="RawAcc (%)", color="#388E3C"), "#388E3C", "RawAcc"),
        (ax2.bar(x + w, b_auc, w, label="AUROC (%)", color="#7B1FA2"), "#7B1FA2", "AUROC"),
    ]:
        for r in grp:
            h = r.get_height()
            ax2.annotate(f"{h:.1f}", xy=(r.get_x() + r.get_width() / 2, h),
                         xytext=(0, 2), textcoords="offset points", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(short_lbls, fontweight="bold", fontsize=9)
    ax2.set_ylim([0, 118])
    ax2.set_title("OVERALL BALANCED ACC, RAW ACC & AUROC", fontsize=12, fontweight="bold")
    ax2.legend(loc="upper right", fontsize=8.5)
    ax2.grid(axis="y", linestyle="--", alpha=0.5)

    # Panel 3: Per-Tier BalAcc comparison
    ax3 = axes[1, 0]
    tiers = list(results["per_tier"].keys())
    xt = np.arange(len(tiers))
    wt = 0.25
    t_clip = [results["per_tier"][t]["models"]["GenD (CLIP-L)"]["bal_acc"] * 100.0 for t in tiers]
    t_ens = [results["per_tier"][t]["models"]["GenD (Ensemble)"]["bal_acc"] * 100.0 for t in tiers]
    t_cas = [results["per_tier"][t]["models"]["2-Stage Cascade (Ensemble)"]["bal_acc"] * 100.0 for t in tiers]
    for grp in [
        ax3.bar(xt - wt, t_clip, wt, label="GenD CLIP-L", color="#66BB6A"),
        ax3.bar(xt, t_ens, wt, label="GenD Ensemble", color="#FFA726"),
        ax3.bar(xt + wt, t_cas, wt, label="2-Stage Cascade (Ens)", color="#7B1FA2"),
    ]:
        for r in grp:
            h = r.get_height()
            ax3.annotate(f"{h:.1f}%", xy=(r.get_x() + r.get_width() / 2, h),
                         xytext=(0, 2), textcoords="offset points", ha="center", va="bottom", fontsize=7)
    ax3.set_xticks(xt)
    ax3.set_xticklabels([t.replace("Tier", "T") for t in tiers], fontsize=8.5, fontweight="bold")
    ax3.set_ylim([0, 118])
    ax3.set_title("PER-TIER BALANCED ACCURACY: GEND VS 2-STAGE CASCADE", fontsize=12, fontweight="bold")
    ax3.legend(loc="lower right", fontsize=8.5)
    ax3.grid(axis="y", linestyle="--", alpha=0.5)

    # Panel 4: Per-Method BalAcc (2-Stage Cascade)
    ax4 = axes[1, 1]
    meths = sorted(results["per_method"].keys(), key=lambda m: results["per_method"][m]["models"]["2-Stage Cascade (Ensemble)"]["bal_acc"])
    if meths:
        ym = np.arange(len(meths))
        vals_cas = [results["per_method"][m]["models"]["2-Stage Cascade (Ensemble)"]["bal_acc"] * 100.0 for m in meths]
        vals_ens = [results["per_method"][m]["models"]["GenD (Ensemble)"]["bal_acc"] * 100.0 for m in meths]
        cols = ["#D32F2F" if v < 70.0 else ("#F57C00" if v < 85.0 else "#2E7D32") for v in vals_cas]
        ax4.barh(ym, vals_cas, height=0.72, color=cols, alpha=0.88, label="Cascade BalAcc (%)")
        ax4.scatter(vals_ens, ym, color="#0D47A1", s=20, zorder=5, label="Stage-1 GenD Ens (%)")
        ax4.axvline(50.0, color="gray", linestyle=":", lw=1.1)
        ax4.set_yticks(ym)
        fsz = 7.0 if len(meths) <= 25 else 5.5
        ax4.set_yticklabels([f"{m} [{results['per_method'][m]['super_category']}]" for m in meths], fontsize=fsz, fontweight="bold")
        ax4.set_xlim([0, 108])
        ax4.set_title(f"PER-METHOD BALANCED ACCURACY ({len(meths)} METHODS)", fontsize=12, fontweight="bold")
        ax4.legend(loc="lower right", fontsize=8.5)
        ax4.grid(axis="x", linestyle="--", alpha=0.5)

    plt.suptitle("2-STAGE HYBRID FORENSIC CASCADE (GEND + SKYRA-RL) MASTER BENCHMARK", fontsize=14, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0.02, 1, 0.96])
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def run_evaluation(
    samples: List[Dict[str, Any]],
    stage1_map: Dict[str, Dict[str, Any]],
    stage2_map: Dict[str, Dict[str, Any]],
    output_dir: str,
    config: HybridCascadeConfig,
) -> Dict[str, Any]:
    """Merge Stage-1 & Stage-2 outputs, evaluate metrics (BalAcc/RawAcc/AUROC), save JSON/CSV/PNG."""
    merged: List[Dict[str, Any]] = []
    for s in samples:
        sid = s["sample_id"]
        s1 = stage1_map.get(sid, {})
        s2 = stage2_map.get(sid, {})
        merged.append({
            "sample_id": sid,
            "tier": s.get("tier", "Unknown"),
            "source_dataset": s.get("source_dataset", "Unknown"),
            "method": s.get("method", "Unknown"),
            "super_category": s.get("super_category", "Fake" if s.get("is_fake") else "Real"),
            "is_fake": bool(s.get("is_fake", False)),
            "has_face": bool(s1.get("has_face", False)),
            "faces_detected": int(s1.get("faces_detected", 0)),
            "scores": s1.get("scores", {}),
            "p_skyra": s2.get("p_skyra"),
            "skyra_verdict": s2.get("skyra_verdict"),
            "skyra_artifacts": s2.get("artifacts", []),
        })

    results = evaluate_cascade_variants(merged, config=config)
    _print_cascade_tables(results)

    json_path = os.path.join(output_dir, "cascade_results.json")
    with open(json_path, "w", encoding="utf-8") as jf:
        json.dump(results, jf, indent=2)

    csv_path = os.path.join(output_dir, "per_method_cascade_metrics.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as cf:
        writer = csv.writer(cf)
        writer.writerow([
            "method", "tier", "super_category", "n_fake", "n_real_eval",
            "gend_ens_bal_acc", "gend_ens_raw_acc", "gend_ens_auroc",
            "gend_clip_bal_acc", "gend_clip_raw_acc", "gend_clip_auroc",
            "cascade_ens_bal_acc", "cascade_ens_raw_acc", "cascade_ens_auroc",
            "cascade_clip_bal_acc", "cascade_clip_raw_acc", "cascade_clip_auroc",
            "delta_bal_acc", "delta_auroc",
        ])
        for meth, info in sorted(results["per_method"].items()):
            me = info["models"]["GenD (Ensemble)"]
            mcl = info["models"]["GenD (CLIP-L)"]
            mce = info["models"]["2-Stage Cascade (Ensemble)"]
            mcc_v = info["models"]["2-Stage Cascade (CLIP)"]
            writer.writerow([
                meth, info["tier"], info["super_category"], info["n_fake"], info["n_real_eval"],
                me["bal_acc"], me["raw_acc"], me["roc_auc"],
                mcl["bal_acc"], mcl["raw_acc"], mcl["roc_auc"],
                mce["bal_acc"], mce["raw_acc"], mce["roc_auc"],
                mcc_v["bal_acc"], mcc_v["raw_acc"], mcc_v["roc_auc"],
                info["delta_bal_acc"], info["delta_auroc"],
            ])

    dash_path = os.path.join(output_dir, "cascade_dashboard.png")
    try:
        plot_cascade_dashboard(merged, results, dash_path)
    except Exception as e:
        logger.warning(f"Failed rendering dashboard figure: {e}")

    print(f"[+] Saved Cascade JSON:      {json_path}")
    print(f"[+] Saved Per-Method CSV:    {csv_path}")
    print(f"[+] Saved Dashboard PNG:     {dash_path}")
    return results


def main():
    parser = argparse.ArgumentParser(description="2-Stage Hybrid Forensic Cascade Benchmark (GenD -> Skyra-RL).")
    parser.add_argument("--manifest", type=str, required=True, help="Path to master_manifest.json.")
    parser.add_argument("--output-dir", type=str, required=True, help="Directory for checkpoints and final results.")
    parser.add_argument("--resume-dir", type=str, default="", help="Optional directory containing prior checkpoints to import.")
    parser.add_argument("--stage", type=str, default="all", choices=["all", "stage1", "stage2", "eval"])
    parser.add_argument("--tiers", nargs="*", default=None, help="Optional subset of tier names to run/eval.")

    # Stage 1 parameters (Frozen Celeb-DF v2 Train thresholds)
    parser.add_argument("--max-frames", type=int, default=8)
    parser.add_argument("--batch-videos", type=int, default=16)
    parser.add_argument("--no-tta", action="store_true", help="Disable 4-view TTA + Quality Gate in Stage 1.")
    parser.add_argument("--t-pe", type=float, default=0.903)
    parser.add_argument("--t-clip", type=float, default=0.866)
    parser.add_argument("--t-ensemble", type=float, default=0.885)
    parser.add_argument("--routing-mode", type=str, default="ensemble", choices=list(VALID_ROUTING_MODES))

    # Stage 2 parameters (Skyra-RL / Skyra-SFT)
    parser.add_argument("--skyra-model", type=str, default="skyra-rl", choices=["skyra-rl", "skyra-sft"])
    parser.add_argument("--skyra-backend", type=str, default="transformers", choices=["transformers", "vllm"])
    parser.add_argument("--skyra-frames", type=int, default=8)
    parser.add_argument("--skyra-max-tokens", type=int, default=256)
    parser.add_argument("--skyra-4bit", action="store_true")
    parser.add_argument("--skyra-workers", type=int, default=0, help="0=auto (2 workers when >=2 GPUs and --skyra-4bit).")
    parser.add_argument("--skyra-enhanced", action="store_true")
    parser.add_argument("--run-skyra-on-all", action="store_true", help="Run Skyra on all samples (ablation mode).")
    parser.add_argument("--retry-errors", action="store_true",
                        help="Re-evaluate Stage-2 videos whose cached skyra_verdict is 'Error'.")
    parser.add_argument("--worker-rank", type=int, default=-1, help=argparse.SUPPRESS)
    parser.add_argument("--worker-total", type=int, default=1, help=argparse.SUPPRESS)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    if args.resume_dir and args.worker_rank < 0:
        _import_resume_checkpoints(args.output_dir, args.resume_dir)

    samples = load_manifest_samples(args.manifest, tiers_filter=args.tiers)
    if not samples:
        logger.error(f"No samples loaded from manifest '{args.manifest}'. Exiting.")
        return

    config = HybridCascadeConfig(
        t_pe=args.t_pe,
        t_clip=args.t_clip,
        t_ensemble=args.t_ensemble,
        routing_mode=args.routing_mode,
    )

    stage1_map = load_jsonl_checkpoint(os.path.join(args.output_dir, "stage1_checkpoint.jsonl"))
    if args.stage in {"all", "stage1"}:
        stage1_map = run_stage1(
            samples=samples,
            output_dir=args.output_dir,
            max_frames=args.max_frames,
            batch_videos=args.batch_videos,
            use_tta=not args.no_tta,
        )

    stage2_map = _load_all_stage2_records(args.output_dir)
    if args.stage in {"all", "stage2"}:
        stage2_map = run_stage2(
            samples=samples,
            stage1_map=stage1_map,
            output_dir=args.output_dir,
            config=config,
            skyra_model=args.skyra_model,
            skyra_backend=args.skyra_backend,
            skyra_frames=args.skyra_frames,
            skyra_max_tokens=args.skyra_max_tokens,
            skyra_4bit=args.skyra_4bit,
            skyra_workers=args.skyra_workers,
            skyra_enhanced=args.skyra_enhanced,
            run_skyra_on_all=args.run_skyra_on_all,
            retry_errors=args.retry_errors,
            worker_rank=args.worker_rank,
            worker_total=args.worker_total,
            manifest_path=args.manifest,
            tiers_filter=args.tiers,
        )

    # Worker subprocesses exit after finishing their shard; parent runs evaluation
    if args.worker_rank >= 0:
        return

    if args.stage in {"all", "eval"}:
        run_evaluation(
            samples=samples,
            stage1_map=stage1_map,
            stage2_map=stage2_map,
            output_dir=args.output_dir,
            config=config,
        )


if __name__ == "__main__":
    main()
