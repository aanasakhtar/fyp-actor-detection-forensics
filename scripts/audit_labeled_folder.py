"""
Audit & Label-Verification Script for Custom Curated Folders (e.g. OneDrive samplevids_fyp).

Given a folder containing `real/` and `ai/` (or `fake/`) subfolders and optional `metadata.csv`:
  1. Cross-checks folder labels against `metadata.csv` columns (title/label/url).
  2. Runs SCRFD + GenD (PE-L) + GenD (CLIP-L) (with optional 4-view TTA + quality gating).
  3. Flags videos where folder labels conflict with model consensus or metadata keywords,
     so mixed/mislabeled videos can be quickly verified visually.
  4. Exports `audit_results.csv`, `audit_summary.json`, and `label_review_sheet.png`
     (visual thumbnail strip of flagged label-disagreement clips).
"""

import os
import sys
import csv
import glob
import json
import argparse
from typing import Dict, List, Any, Optional, Tuple
import numpy as np
import cv2
import matplotlib.pyplot as plt

# Ensure local 'src' directory takes priority in sys.path
src_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src"))
if src_dir not in sys.path:
    sys.path.insert(0, src_dir)

from pipeline.data.multi_method_loader import MultiMethodDatasetLoader
from pipeline.data.video_reader import VideoReader
from pipeline.detection.scrfd_detector import SCRFDDetector
from pipeline.evaluation.detection_metrics import (
    compute_frame_quality_weight,
    aggregate_quality_weighted_scores,
)
from pipeline.evaluation.forensic_metrics import (
    compute_dual_view_metrics,
    find_threshold_by_strategy,
)
from pipeline.preprocessing.face_alignment import align_face_gend
from pipeline.preprocessing.face_cropping import crop_context_face, extract_tta_face_views
from pipeline.forensics.clip_detector import GenDCLIPDetector
from pipeline.forensics.pe_detector import GenDPEDetector
from pipeline.forensics.vit_detector import ViTDeepfakeDetector
from pipeline.utils.logging import get_logger

logger = get_logger("audit_labeled_folder")

AI_TITLE_KEYWORDS = (
    "deepfake", "ai ", "ai-", "ai_", "#ai", "aigc", "sora", "kling", "veo",
    "runway", "luma", "liveportrait", "sadtalker", "echomimic", "faceswap",
    "face swap", "synthetic", "fake", "heygen", "midjourney"
)


def load_metadata_csv(data_dir: str) -> Dict[str, Dict[str, str]]:
    """Load optional metadata.csv indexed by filename and stem."""
    candidates = glob.glob(os.path.join(data_dir, "**", "*.csv"), recursive=True)
    index: Dict[str, Dict[str, str]] = {}
    if not candidates:
        return index

    csv_path = candidates[0]
    logger.info(f"Loading metadata CSV: {csv_path}")
    with open(csv_path, "r", encoding="utf-8-sig", errors="replace") as f:
        reader = csv.DictReader(f)
        for row in reader:
            clean = {str(k).strip().lower(): (str(v).strip() if v is not None else "") for k, v in row.items() if k}
            for key_col in ("filename", "file", "video", "video_name", "name", "video_id", "id", "path", "local_path"):
                val = clean.get(key_col, "")
                if val:
                    base = os.path.basename(val)
                    stem = os.path.splitext(base)[0]
                    index[base.lower()] = clean
                    index[stem.lower()] = clean
    return index


def infer_csv_label(row: Dict[str, str]) -> Optional[str]:
    """Extract explicit label from metadata.csv row if a label column exists."""
    for col in ("label", "class", "category", "type", "is_fake", "ground_truth", "target"):
        val = row.get(col, "").strip().lower()
        if not val:
            continue
        if val in {"1", "fake", "ai", "deepfake", "synthetic", "manipulated", "true"}:
            return "ai"
        if val in {"0", "real", "authentic", "original", "false"}:
            return "real"
    return None


def has_ai_title_cue(row: Dict[str, str]) -> bool:
    blob = " ".join(str(row.get(c, "")) for c in ("title", "caption", "query", "discovered_via", "description")).lower()
    return any(kw in blob for kw in AI_TITLE_KEYWORDS)


def save_review_sheet(flagged_items: List[Dict[str, Any]], save_path: str, max_rows: int = 16) -> None:
    """Save visual contact sheet of top label-disagreement videos for human confirmation."""
    items = flagged_items[:max_rows]
    if not items:
        return

    n = len(items)
    fig, axes = plt.subplots(n, 3, figsize=(11, 2.6 * n), dpi=130)
    if n == 1:
        axes = np.expand_dims(axes, axis=0)

    for i, item in enumerate(items):
        thumbs = item.get("thumbs_rgb", [])
        for j in range(3):
            ax = axes[i, j]
            if j < len(thumbs) and thumbs[j] is not None:
                ax.imshow(thumbs[j])
            ax.axis("off")
            if j == 1:
                title = (
                    f"{item['filename'][:34]} | Folder: {item['folder_label'].upper()} | "
                    f"PE={item['pe_score']:.3f} CLIP={item['clip_score']:.3f}\n"
                    f"Reason: {item['flag_reason']}"
                )
                ax.set_title(title, fontsize=8.5, fontweight="bold", color="#B71C1C")

    plt.suptitle("LABEL AUDIT REVIEW SHEET (POTENTIAL MISLABELED VIDEOS)", fontsize=12, fontweight="bold", y=0.995)
    plt.tight_layout(rect=[0, 0.01, 1, 0.985])
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def _discover_dir(data_dir: str) -> str:
    if data_dir and os.path.exists(data_dir):
        return data_dir
    if os.path.exists("/kaggle/input"):
        hits = glob.glob("/kaggle/input/**/samplevids*", recursive=True) + glob.glob("/kaggle/input/*/samplevids*")
        if hits:
            logger.info(f"Auto-discovered directory: {hits[0]}")
            return hits[0]
    return data_dir


def _reconstruct_url(stem: str, csv_row: Dict[str, str]) -> str:
    url = csv_row.get("url", "")
    if url:
        return url
    if stem.startswith("YouTube_") and len(stem) > 8:
        vid_id = stem.split("YouTube_", 1)[1]
        return f"https://www.youtube.com/watch?v={vid_id}"
    return ""


def main():
    parser = argparse.ArgumentParser(description="Audit custom Real/AI folder + metadata.csv and flag possible mixed labels.")
    parser.add_argument("--data-dir", type=str, required=True, help="Root folder containing real/ and ai/ (e.g. /tmp/samplevids_fyp).")
    parser.add_argument("--calib-checkpoint", type=str, default="", help="Optional Celeb-DF v2 checkpoint JSONL to lock PE/CLIP thresholds.")
    parser.add_argument("--pe-thresh", type=float, default=0.903, help="Decision threshold for GenD (PE-L) (default: 0.903 Youden).")
    parser.add_argument("--clip-thresh", type=float, default=0.866, help="Decision threshold for GenD (CLIP-L) (default: 0.866 Youden).")
    parser.add_argument("--vit-thresh", type=float, default=0.638, help="Decision threshold for ViT (default: 0.638).")
    parser.add_argument("--with-vit", action="store_true", help="Also run ViT detector.")
    parser.add_argument("--tta-quality-gate", action="store_true", help="Use 4-view TTA + quality-weighted aggregation.")
    parser.add_argument("--max-frames", type=int, default=8, help="Frames per video (default: 8).")
    parser.add_argument("--output-dir", type=str, default="/kaggle/working/results/samplevids_audit", help="Output directory.")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    pe_thresh, clip_thresh, vit_thresh = args.pe_thresh, args.clip_thresh, args.vit_thresh
    if args.calib_checkpoint and os.path.exists(args.calib_checkpoint):
        tr_recs = []
        with open(args.calib_checkpoint, "r", encoding="utf-8") as cf:
            for line in cf:
                if line.strip():
                    r = json.loads(line)
                    if r.get("split") == "train":
                        tr_recs.append(r)
        if tr_recs:
            y_tr = [1 if r["is_fake"] else 0 for r in tr_recs]
            if "GenD (PE-L)" in tr_recs[0]["scores"]:
                pe_thresh, _ = find_threshold_by_strategy(y_tr, [r["scores"]["GenD (PE-L)"] for r in tr_recs], "youden")
            if "GenD (CLIP-L)" in tr_recs[0]["scores"]:
                clip_thresh, _ = find_threshold_by_strategy(y_tr, [r["scores"]["GenD (CLIP-L)"] for r in tr_recs], "youden")
            logger.info(f"Locked thresholds from {args.calib_checkpoint}: PE-L={pe_thresh:.3f}, CLIP-L={clip_thresh:.3f}")

    args.data_dir = _discover_dir(args.data_dir)
    loader = MultiMethodDatasetLoader(data_root=args.data_dir, dataset_type="auto")
    if not loader.samples:
        logger.error(f"No media found under '{args.data_dir}'.")
        return

    meta_idx = load_metadata_csv(args.data_dir)
    detector = SCRFDDetector(conf_threshold=0.50)
    models = {
        "GenD (PE-L)": GenDPEDetector(),
        "GenD (CLIP-L)": GenDCLIPDetector(),
    }
    if args.with_vit:
        models["ViT"] = ViTDeepfakeDetector()
    models = {k: v for k, v in models.items() if getattr(v, "model", None) is not None}

    rows: List[Dict[str, Any]] = []
    flagged: List[Dict[str, Any]] = []

    print(f"\nAuditing {len(loader.samples)} videos from '{args.data_dir}' "
          f"(PE_T={pe_thresh:.3f}, CLIP_T={clip_thresh:.3f}, TTA={args.tta_quality_gate})...\n")

    for s in sorted(loader.samples, key=lambda x: (x.is_fake, x.path)):
        base = os.path.basename(s.path)
        stem = os.path.splitext(base)[0]
        csv_row = meta_idx.get(base.lower()) or meta_idx.get(stem.lower()) or {}
        csv_lbl = infer_csv_label(csv_row)
        folder_lbl = "ai" if s.is_fake else "real"

        frames = VideoReader(s.path).sample_uniform(max_frames=args.max_frames) if s.media_type == "video" else []
        model_crops: Dict[str, List[np.ndarray]] = {m: [] for m in models}
        frame_specs: Dict[str, List[Tuple[int, float]]] = {m: [] for m in models}
        thumbs_rgb: List[np.ndarray] = []
        detected_frames = 0

        for f in frames:
            dets = detector.detect_frame(f.image_bgr, f.frame_index, f.timestamp_sec)
            if not dets:
                continue
            detected_frames += 1
            primary = max(dets, key=lambda d: (d.bbox[2] - d.bbox[0]) * (d.bbox[3] - d.bbox[1]))
            if len(thumbs_rgb) < 3:
                crop_vis = crop_context_face(f.image_bgr, primary.bbox, expansion_factor=1.35, target_size=(224, 224))
                if crop_vis is not None:
                    thumbs_rgb.append(cv2.cvtColor(crop_vis, cv2.COLOR_BGR2RGB))

            q_wt = compute_frame_quality_weight(f.image_bgr, primary.bbox, primary.confidence, primary.landmarks_5) if args.tta_quality_gate else 1.0
            for m_name, model in models.items():
                t_sz = model.get_target_size() if hasattr(model, "get_target_size") else (224, 224)
                use_align = "vit" not in m_name.lower()
                scale = 1.20 if not use_align else 1.30
                if args.tta_quality_gate:
                    views = extract_tta_face_views(f.image_bgr, primary.bbox, primary.landmarks_5, t_sz, scale, use_align)
                else:
                    c = align_face_gend(f.image_bgr, primary.landmarks_5, t_sz, scale) if use_align else crop_context_face(f.image_bgr, primary.bbox, scale, t_sz)
                    if c is None:
                        c = crop_context_face(f.image_bgr, primary.bbox, scale, t_sz)
                    views = [c] if c is not None else []
                if views:
                    model_crops[m_name].extend(views)
                    frame_specs[m_name].append((len(views), q_wt))

        scores: Dict[str, float] = {}
        for m_name, model in models.items():
            preds = model.predict_crops(model_crops[m_name], batch_size=64) if model_crops[m_name] else []
            if not preds:
                scores[m_name] = 0.0
            elif args.tta_quality_gate:
                f_sc, f_wt, cur = [], [], 0
                for nv, qw in frame_specs[m_name]:
                    f_sc.append(float(np.mean(preds[cur:cur + nv])))
                    f_wt.append(qw)
                    cur += nv
                scores[m_name] = round(aggregate_quality_weighted_scores(f_sc, f_wt, trim_ratio=0.15), 4)
            else:
                scores[m_name] = round(float(model.aggregate_scores(preds)), 4)

        pe_sc = scores.get("GenD (PE-L)", 0.0)
        clip_sc = scores.get("GenD (CLIP-L)", 0.0)
        pe_fake = pe_sc >= pe_thresh
        clip_fake = clip_sc >= clip_thresh
        n_votes = int(pe_fake) + int(clip_fake)

        reasons = []
        if csv_lbl is not None and csv_lbl != folder_lbl:
            reasons.append(f"CSV({csv_lbl})!=Folder({folder_lbl})")
        if detected_frames == 0:
            reasons.append(f"NO FACE DETECTED (0/{len(frames)} frames)")
        elif not s.is_fake and n_votes == 2:
            reasons.append("Folder=REAL but BOTH models say AI")
        elif not s.is_fake and n_votes == 1:
            reasons.append("Folder=REAL, 1 model suspects AI")
        elif not s.is_fake and has_ai_title_cue(csv_row):
            reasons.append("Folder=REAL but title has AI keyword")
        elif s.is_fake and n_votes == 0:
            reasons.append("Folder=AI but BOTH models say REAL")

        rec = {
            "filename": base,
            "folder_label": folder_lbl,
            "is_fake_folder": int(s.is_fake),
            "csv_label": csv_lbl or "",
            "detected_frames": detected_frames,
            "sampled_frames": len(frames),
            "pe_score": pe_sc,
            "clip_score": clip_sc,
            "vit_score": scores.get("ViT", None),
            "model_votes_ai": n_votes,
            "needs_review": bool(reasons),
            "flag_reason": "; ".join(reasons),
            "title": csv_row.get("title", "")[:80],
            "url": _reconstruct_url(stem, csv_row),
            "thumbs_rgb": thumbs_rgb,
        }
        rows.append(rec)
        if reasons:
            flagged.append(rec)

    # Compute overall metrics against current folder labels
    y_true = [r["is_fake_folder"] for r in rows]
    print("=" * 118)
    print(f"   CURRENT FOLDER-LABEL METRICS (N = {len(rows)}: {sum(y_true)} ai/, {len(y_true) - sum(y_true)} real/)")
    print("=" * 118)
    for m_name, col, thr in [("GenD (PE-L)", "pe_score", pe_thresh), ("GenD (CLIP-L)", "clip_score", clip_thresh)]:
        if m_name in models:
            dv = compute_dual_view_metrics(y_true, [r[col] for r in rows], threshold=thr, rw_pos_prior=0.10)
            print(f"{m_name:16s} @ T={thr:.3f} | AUC={dv['roc_auc']:.4f} | BalAcc={dv['balanced_accuracy']*100:5.2f}% | "
                  f"TPR(ai)={dv['recall']*100:5.2f}% | TNR(real)={dv['specificity']*100:5.2f}% | MCC={dv['mcc']:+.4f}")
    print("=" * 118 + "\n")

    # Print flagged potential label mismatches sorted by strongest disagreement
    flagged.sort(key=lambda r: (0 if "BOTH" in r["flag_reason"] or "CSV" in r["flag_reason"] else 1, -abs(r["pe_score"] - 0.5)))
    print(f"FLAGGED FOR LABEL VERIFICATION: {len(flagged)} / {len(rows)} videos")
    print("-" * 124)
    print(f"{'Filename':30s} | {'Folder':6s} | {'CSV':5s} | {'PE-L':6s} | {'CLIP-L':6s} | {'Flag Reason':36s} | {'Title'}")
    print("-" * 124)
    for r in flagged:
        print(f"{r['filename'][:30]:30s} | {r['folder_label']:6s} | {(r['csv_label'] or '-'):5s} | "
              f"{r['pe_score']:6.4f} | {r['clip_score']:6.4f} | {r['flag_reason'][:36]:36s} | {r['title'][:25]}")
    print("-" * 124 + "\n")

    csv_out = os.path.join(args.output_dir, "audit_results.csv")
    with open(csv_out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["filename", "folder_label", "csv_label", "detected_frames", "sampled_frames", "pe_score", "clip_score", "vit_score", "model_votes_ai", "needs_review", "flag_reason", "title", "url"])
        for r in rows:
            w.writerow([r["filename"], r["folder_label"], r["csv_label"], r["detected_frames"], r["sampled_frames"], r["pe_score"], r["clip_score"], r["vit_score"], r["model_votes_ai"], r["needs_review"], r["flag_reason"], r["title"], r["url"]])

    sheet_out = os.path.join(args.output_dir, "label_review_sheet.png")
    save_review_sheet(flagged, sheet_out)

    json_out = os.path.join(args.output_dir, "audit_summary.json")
    clean_rows = [{k: v for k, v in r.items() if k != "thumbs_rgb"} for r in rows]
    with open(json_out, "w", encoding="utf-8") as jf:
        json.dump({"total": len(rows), "flagged_count": len(flagged), "pe_thresh": pe_thresh, "clip_thresh": clip_thresh, "videos": clean_rows}, jf, indent=2)

    print(f"[+] Saved Audit CSV:          {csv_out}")
    print(f"[+] Saved Audit JSON:         {json_out}")
    if flagged:
        print(f"[+] Saved Review Contact Img: {sheet_out}")


if __name__ == "__main__":
    main()
