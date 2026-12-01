"""
Multi-Method Deepfake Benchmark & Balanced Accuracy Evaluation (Celeb-DF++ & DF40).

Supports:
  1. Celeb-DF++ (21 new methods after skipping legacy Celeb-DF v2 face-swaps, 300 fakes/method
     + all Real videos kept in pipeline).
  2. DF40 (40 categories/methods, 150 fakes/category + Real videos from dataset or --real-dir).
  3. Unified handling of raw videos (.mp4/.avi/etc.), DeepfakeBench frame folders, and AIGC images.
  4. Strict leakage-free Train/Calib (70%) -> Held-Out Test (30%) evaluation optimizing
     Balanced Accuracy (Youden's J, treating Negative/Real class equally with Positive/Fake class).
  5. Batched GPU inference with incremental JSONL checkpointing & --recalibrate-only mode.
"""

import os
import sys
import csv
import time
import glob
import json
import argparse
from typing import Dict, List, Any, Optional, Tuple
import numpy as np
import cv2
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, roc_auc_score, matthews_corrcoef

# Ensure local 'src' directory takes priority in sys.path
src_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src"))
if src_dir not in sys.path:
    sys.path.insert(0, src_dir)

from pipeline.data.multi_method_loader import MultiMethodDatasetLoader, MultiMethodSample
from pipeline.data.video_reader import VideoReader, SampledFrame
from pipeline.detection.scrfd_detector import SCRFDDetector
from pipeline.detection.detection_utils import FaceDetection
from pipeline.preprocessing.face_alignment import align_face_gend
from pipeline.preprocessing.face_cropping import crop_context_face
from pipeline.forensics.vit_detector import ViTDeepfakeDetector
from pipeline.forensics.sbi_detector import SBIEfficientNetDetector
from pipeline.forensics.clip_detector import GenDCLIPDetector
from pipeline.forensics.pe_detector import GenDPEDetector
from pipeline.forensics.dinov3_detector import GenDDINOv3Detector
from pipeline.evaluation.forensic_metrics import compute_forensic_metrics
from pipeline.utils.logging import get_logger

logger = get_logger("benchmark_multi_method")


def init_forensic_models(model_names: List[str]) -> Dict[str, Any]:
    """Instantiate requested forensic detection models."""
    models = {}
    for name in model_names:
        key = name.lower().strip()
        try:
            if key in ["vit", "vit-base"]:
                models["ViT"] = ViTDeepfakeDetector()
            elif key in ["efficientnet-b4", "sbi", "efficientnet"]:
                models["EfficientNet-B4 (SBI)"] = SBIEfficientNetDetector()
            elif key in ["gend-pe", "pe"]:
                models["GenD (PE-L)"] = GenDPEDetector()
            elif key in ["gend-clip", "clip"]:
                models["GenD (CLIP-L)"] = GenDCLIPDetector()
            elif key in ["gend-dinov3", "dinov3"]:
                models["GenD (DINOv3-L)"] = GenDDINOv3Detector()
            else:
                logger.warning(f"Unknown forensic model '{name}'. Skipping.")
        except Exception as e:
            logger.error(f"Failed to load model '{name}': {e}")

    return {k: v for k, v in models.items() if getattr(v, "model", None) is not None}


def discover_dataset_root(data_dir: str, dataset_type: str) -> str:
    """Resolve dataset directory if provided path is missing (searches /kaggle/input)."""
    if data_dir and os.path.exists(data_dir):
        return data_dir

    if not os.path.exists("/kaggle/input"):
        return data_dir

    logger.warning(f"Directory '{data_dir}' not found. Auto-searching /kaggle/input for '{dataset_type}'...")
    candidates = sorted(glob.glob("/kaggle/input/*"))
    keywords = (
        ["celeb-df-pp", "celebdf-pp", "celebdf++", "celeb-df++", "celeb-df-v3", "celebdfpp"]
        if dataset_type == "celebdf_pp"
        else ["df40", "df-40", "deepfake40"]
    )
    for c in candidates:
        base = os.path.basename(c).lower()
        if any(k in base for k in keywords):
            logger.info(f"Auto-discovered dataset directory: {c}")
            return c
    return data_dir


def extract_sample_frames(sample: MultiMethodSample, max_frames: int = 8) -> List[SampledFrame]:
    """Load up to max_frames BGR images from a video, frame directory, or single image."""
    if sample.media_type == "video":
        try:
            reader = VideoReader(sample.path)
            return reader.sample_uniform(max_frames=max_frames)
        except Exception as e:
            logger.warning(f"Failed to read video '{sample.path}': {e}")
            return []

    paths = sample.frame_paths or ([sample.path] if sample.media_type == "image" else [])
    if not paths:
        return []

    if len(paths) > max_frames:
        indices = np.linspace(0, len(paths) - 1, max_frames, dtype=int).tolist()
        selected = [(idx, paths[idx]) for idx in indices]
    else:
        selected = list(enumerate(paths))

    frames: List[SampledFrame] = []
    for idx, p in selected:
        img = cv2.imread(p)
        if img is not None:
            frames.append(SampledFrame(frame_index=idx, timestamp_sec=float(idx), image_bgr=img))
    return frames


def detect_face_robust(
    detector: SCRFDDetector,
    image_bgr: np.ndarray,
    frame_idx: int,
    ts_sec: float,
    allow_raw_fallback: bool = False
) -> Optional[FaceDetection]:
    """
    Run SCRFD detection with replicate-border padding fallback for tight pre-cropped faces
    (common in DF40 DeepfakeBench images) and optional full-crop fallback.
    """
    dets = detector.detect_frame(image_bgr, frame_idx, ts_sec)
    if dets:
        return max(dets, key=lambda d: (d.bbox[2] - d.bbox[0]) * (d.bbox[3] - d.bbox[1]))

    h, w = image_bgr.shape[:2]
    # Tight pre-cropped faces often miss SCRFD unless padded with background context
    if min(h, w) <= 640:
        pad_x = int(w * 0.25)
        pad_y = int(h * 0.25)
        padded = cv2.copyMakeBorder(image_bgr, pad_y, pad_y, pad_x, pad_x, borderType=cv2.BORDER_REPLICATE)
        dets_pad = detector.detect_frame(padded, frame_idx, ts_sec)
        if dets_pad:
            best = max(dets_pad, key=lambda d: (d.bbox[2] - d.bbox[0]) * (d.bbox[3] - d.bbox[1]))
            bbox = best.bbox.copy()
            bbox[0] = max(0.0, bbox[0] - pad_x)
            bbox[1] = max(0.0, bbox[1] - pad_y)
            bbox[2] = min(float(w), bbox[2] - pad_x)
            bbox[3] = min(float(h), bbox[3] - pad_y)
            kps = None
            if best.landmarks_5 is not None:
                kps = best.landmarks_5.copy()
                kps[:, 0] -= pad_x
                kps[:, 1] -= pad_y
            return FaceDetection(
                frame_index=frame_idx,
                timestamp_sec=ts_sec,
                bbox=bbox,
                confidence=best.confidence,
                landmarks_5=kps,
            )

    if allow_raw_fallback:
        return FaceDetection(
            frame_index=frame_idx,
            timestamp_sec=ts_sec,
            bbox=np.array([0.0, 0.0, float(w), float(h)], dtype=np.float32),
            confidence=0.0,
            landmarks_5=None,
        )
    return None


def find_optimal_threshold(
    y_true: List[int],
    scores: List[float],
    strategy: str = "youden",
    target_recall: float = 0.90
) -> float:
    """
    Optimize threshold strictly on Training/Calibration split:
      - 'youden': Maximizes TPR - FPR == 2 * BalancedAccuracy - 1 (equal importance to Real & Fake).
      - 'youden_w60': Weighted Youden favoring Recall slightly (w=0.60).
      - 'target_90_75': Bi-criterion (Recall >= 90%, Specificity >= 75%).
      - 'recall_90' / 'recall_95': Maximum threshold satisfying Recall >= target.
      - 'f2': Maximizes F2 score.
    """
    if len(set(y_true)) < 2:
        return 0.50

    fpr, tpr, thresholds = roc_curve(y_true, scores)
    y_arr = np.array(y_true)
    sc_arr = np.array(scores)

    if strategy == "youden":
        j_scores = tpr - fpr
        best_idx = int(np.argmax(j_scores))
        opt_t = float(thresholds[best_idx])

    elif strategy in ["youden_w60", "weighted_youden"]:
        w = 0.60
        best_idx = int(np.argmax(w * tpr - (1.0 - w) * fpr))
        opt_t = float(thresholds[best_idx])

    elif strategy in ["target_90_75", "bi_criterion"]:
        valid = np.where((tpr >= 0.90) & (fpr <= 0.25))[0]
        if len(valid) > 0:
            best_idx = valid[int(np.argmax(tpr[valid] - fpr[valid]))]
            opt_t = float(thresholds[best_idx])
        else:
            dists = np.sqrt((fpr - 0.15) ** 2 + (tpr - 0.92) ** 2)
            opt_t = float(thresholds[int(np.argmin(dists))])

    elif strategy.startswith("recall_"):
        t_tgt = 0.90 if strategy == "recall_90" else (0.95 if strategy == "recall_95" else target_recall)
        valid = np.where(tpr >= t_tgt)[0]
        opt_t = float(thresholds[valid[0]]) if len(valid) > 0 else float(thresholds[int(np.argmax(tpr - fpr))])

    elif strategy == "f2":
        b2 = 4.0
        best_f, best_t = -1.0, 0.50
        for t in [x for x in thresholds if 0.05 <= x <= 0.98] or [0.50]:
            preds = (sc_arr >= t).astype(int)
            tp = np.sum((preds == 1) & (y_arr == 1))
            fp = np.sum((preds == 1) & (y_arr == 0))
            fn = np.sum((preds == 0) & (y_arr == 1))
            prec = tp / max(1, tp + fp)
            rec = tp / max(1, tp + fn)
            denom = b2 * prec + rec
            f_val = (1.0 + b2) * (prec * rec) / denom if denom > 0 else 0.0
            if f_val > best_f:
                best_f, best_t = f_val, t
        opt_t = float(best_t)
    else:
        best_idx = int(np.argmax(tpr - fpr))
        opt_t = float(thresholds[best_idx])

    return round(max(0.05, min(0.96, opt_t)), 4)


def evaluate_at_threshold(y_true: List[int], scores: List[float], threshold: float) -> Dict[str, Any]:
    """Compute Balanced Accuracy, Specificity, Recall, FPR, ROC-AUC, PR-AUC, F1."""
    m_dict = compute_forensic_metrics(y_true, scores, threshold=threshold)
    cm = m_dict.get("confusion_matrix", [[0, 0], [0, 0]])
    tn, fp = cm[0][0], cm[0][1]
    fn, tp = cm[1][0], cm[1][1]
    fpr = fp / max(1, (fp + tn))
    tpr = tp / max(1, (tp + fn))
    tnr = tn / max(1, (tn + fp))
    bal_acc = 0.5 * (tpr + tnr)
    m_dict["fpr_on_real"] = round(float(fpr), 4)
    m_dict["specificity"] = round(float(tnr), 4)
    m_dict["balanced_accuracy"] = round(float(bal_acc), 4)
    m_dict["threshold"] = round(float(threshold), 4)
    return m_dict


def compute_pairwise_method_metrics(
    records: List[Dict[str, Any]],
    model_keys: List[str],
    thresholds_bal: Dict[str, float],
    group_field: str = "method"
) -> Dict[str, Dict[str, Dict[str, Any]]]:
    """
    For each detector and each fake method/super_category, evaluate:
      - Recall (Detection Rate) @ 0.50 and @ T*_bal
      - Balanced Accuracy vs Shared Real Pool @ 0.50 and @ T*_bal
      - Pairwise ROC-AUC vs Shared Real Pool
    """
    real_recs = [r for r in records if not r["is_fake"]]
    fake_recs = [r for r in records if r["is_fake"]]
    groups = sorted({r[group_field] for r in fake_recs})

    results: Dict[str, Dict[str, Dict[str, Any]]] = {m: {} for m in model_keys}

    for m in model_keys:
        t_bal = thresholds_bal.get(m, 0.50)
        real_sc = np.array([r["scores"].get(m, 0.0) for r in real_recs], dtype=np.float32)
        spec_05 = float(np.mean(real_sc < 0.50)) if len(real_sc) > 0 else 0.0
        spec_bal = float(np.mean(real_sc < t_bal)) if len(real_sc) > 0 else 0.0

        for g in groups:
            g_recs = [r for r in fake_recs if r[group_field] == g]
            g_sc = np.array([r["scores"].get(m, 0.0) for r in g_recs], dtype=np.float32)
            rec_05 = float(np.mean(g_sc >= 0.50)) if len(g_sc) > 0 else 0.0
            rec_bal = float(np.mean(g_sc >= t_bal)) if len(g_sc) > 0 else 0.0

            if len(real_sc) > 0 and len(g_sc) > 0:
                bal_05 = 0.5 * (rec_05 + spec_05)
                bal_bal = 0.5 * (rec_bal + spec_bal)
                y_pair = np.concatenate([np.zeros(len(real_sc)), np.ones(len(g_sc))])
                s_pair = np.concatenate([real_sc, g_sc])
                pair_auc = float(roc_auc_score(y_pair, s_pair))
                mcc_05 = float(matthews_corrcoef(y_pair, (s_pair >= 0.50).astype(int)))
                mcc_bal = float(matthews_corrcoef(y_pair, (s_pair >= t_bal).astype(int)))
            else:
                bal_05, bal_bal, pair_auc, mcc_05, mcc_bal = rec_05, rec_bal, 0.0, 0.0, 0.0

            results[m][g] = {
                "count": len(g_recs),
                "super_category": g_recs[0]["super_category"] if g_recs else "Fake",
                "recall_05": round(rec_05, 4),
                "recall_bal": round(rec_bal, 4),
                "bal_acc_05": round(bal_05, 4),
                "bal_acc_bal": round(bal_bal, 4),
                "mcc_05": round(mcc_05, 4),
                "mcc_bal": round(mcc_bal, 4),
                "roc_auc_vs_real": round(pair_auc, 4),
                "real_spec_05": round(spec_05, 4),
                "real_spec_bal": round(spec_bal, 4),
            }
    return results


def load_checkpoint(checkpoint_path: str) -> Dict[str, Dict[str, Any]]:
    """Load evaluated sample records from incremental JSONL checkpoint."""
    completed: Dict[str, Dict[str, Any]] = {}
    if not os.path.exists(checkpoint_path):
        return completed
    with open(checkpoint_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                completed[rec["sample_id"]] = rec
            except Exception:
                continue
    return completed


def plot_multi_method_dashboard(
    dataset_label: str,
    test_y: List[int],
    test_scores: Dict[str, List[float]],
    metrics_05: Dict[str, Dict[str, Any]],
    metrics_bal: Dict[str, Dict[str, Any]],
    sc_metrics: Dict[str, Dict[str, Dict[str, Any]]],
    method_metrics: Dict[str, Dict[str, Dict[str, Any]]],
    save_path: str
):
    """Render 4-panel executive benchmark dashboard focusing on Balanced Accuracy."""
    models = list(metrics_bal.keys())
    colors = ["#1976D2", "#388E3C", "#D32F2F", "#7B1FA2", "#F57C00"][:len(models)]
    has_reals = len(set(test_y)) >= 2

    fig, axes = plt.subplots(2, 2, figsize=(19, 13), dpi=150)

    # Panel 1: ROC Curves
    ax1 = axes[0, 0]
    if has_reals:
        y_arr = np.array(test_y)
        for i, m in enumerate(models):
            fpr, tpr, _ = roc_curve(y_arr, test_scores[m])
            auc_v = metrics_bal[m]["roc_auc"]
            ax1.plot(fpr, tpr, color=colors[i], lw=2.3, label=f"{m} (AUC = {auc_v:.4f})")
        ax1.plot([0, 1], [0, 1], "k--", lw=1.2, alpha=0.6)
        ax1.set_title(f"{dataset_label}: HELD-OUT TEST ROC CURVES", fontsize=12, fontweight="bold", pad=10)
        ax1.legend(loc="lower right", framealpha=0.9)
    else:
        ax1.text(0.5, 0.5, "No Real samples present in split\n(ROC requires Real + Fake)", ha="center", va="center", fontsize=11)
        ax1.set_title("ROC CURVES (UNAVAILABLE WITHOUT REAL CLASS)", fontsize=12, fontweight="bold")
    ax1.set_xlabel("False Positive Rate on Real (1 - Specificity)", fontweight="bold")
    ax1.set_ylabel("True Positive Rate (Deepfake Recall)", fontweight="bold")
    ax1.grid(True, linestyle="--", alpha=0.5)

    # Panel 2: Balanced Accuracy, Recall & Specificity (@0.50 vs @T*_bal)
    ax2 = axes[0, 1]
    x = np.arange(len(models))
    w = 0.18
    b_bal05 = [metrics_05[m]["balanced_accuracy"] * 100.0 for m in models]
    b_balcal = [metrics_bal[m]["balanced_accuracy"] * 100.0 for m in models]
    b_rec = [metrics_bal[m]["recall"] * 100.0 for m in models]
    b_spec = [metrics_bal[m]["specificity"] * 100.0 for m in models]

    bars = [
        ax2.bar(x - 1.5 * w, b_bal05, w, label="Bal Acc @ 0.50", color="#90CAF9"),
        ax2.bar(x - 0.5 * w, b_balcal, w, label="Bal Acc @ T*_bal", color="#1565C0"),
        ax2.bar(x + 0.5 * w, b_rec, w, label="Fake Recall @ T*_bal", color="#D32F2F"),
        ax2.bar(x + 1.5 * w, b_spec, w, label="Real Specificity @ T*_bal", color="#388E3C"),
    ]
    for grp in bars:
        for r in grp:
            h = r.get_height()
            ax2.annotate(f"{h:.1f}%", xy=(r.get_x() + r.get_width() / 2, h),
                         xytext=(0, 2), textcoords="offset points", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(models, fontweight="bold", fontsize=9.5)
    ax2.set_ylim([0, 118])
    ax2.set_ylabel("Percentage (%)", fontweight="bold")
    ax2.set_title("BALANCED ACCURACY, RECALL & REAL SPECIFICITY", fontsize=12, fontweight="bold", pad=10)
    ax2.legend(loc="upper right", ncol=2, fontsize=8, framealpha=0.9)
    ax2.grid(axis="y", linestyle="--", alpha=0.5)

    # Panel 3: Balanced Accuracy vs Real by Super-Category (FS / FR / TF / EFS / FE)
    ax3 = axes[1, 0]
    first_m = models[0]
    super_cats = sorted(list(sc_metrics[first_m].keys()))
    if super_cats:
        xs = np.arange(len(super_cats))
        ws = 0.8 / max(1, len(models))
        for i, m in enumerate(models):
            vals = [sc_metrics[m][sc]["bal_acc_bal"] * 100.0 for sc in super_cats]
            rects = ax3.bar(xs + (i - len(models) / 2 + 0.5) * ws, vals, ws, label=m, color=colors[i], alpha=0.88)
            for r in rects:
                h = r.get_height()
                ax3.annotate(f"{h:.1f}%", xy=(r.get_x() + r.get_width() / 2, h),
                             xytext=(0, 2), textcoords="offset points", ha="center", va="bottom", fontsize=7.5)
        ax3.set_xticks(xs)
        ax3.set_xticklabels(super_cats, fontweight="bold", fontsize=10)
        ax3.set_ylim([0, 115])
        ax3.set_ylabel("Balanced Accuracy vs Real (%)", fontweight="bold")
        ax3.set_title("BALANCED ACCURACY BY MANIPULATION SCENARIO (@ T*_bal)", fontsize=12, fontweight="bold", pad=10)
        ax3.legend(loc="lower right", framealpha=0.9)
        ax3.grid(axis="y", linestyle="--", alpha=0.5)

    # Panel 4: Per-Method Balanced Accuracy vs Real (Champion Model)
    ax4 = axes[1, 1]
    champ_model = max(models, key=lambda m: metrics_bal[m]["balanced_accuracy"] if has_reals else metrics_bal[m]["roc_auc"])
    meth_dict = method_metrics[champ_model]
    if meth_dict:
        sorted_meths = sorted(meth_dict.keys(), key=lambda k: meth_dict[k]["bal_acc_bal"])
        vals = [meth_dict[k]["bal_acc_bal"] * 100.0 for k in sorted_meths]
        recs = [meth_dict[k]["recall_bal"] * 100.0 for k in sorted_meths]
        ym = np.arange(len(sorted_meths))
        bar_cols = ["#D32F2F" if v < 70.0 else ("#F57C00" if v < 85.0 else "#2E7D32") for v in vals]
        ax4.barh(ym, vals, height=0.72, color=bar_cols, alpha=0.88, label="Bal Acc vs Real (%)")
        ax4.scatter(recs, ym, color="#0D47A1", s=24, zorder=5, label="Fake Recall (%)")
        ax4.axvline(50.0, color="gray", linestyle=":", lw=1.2)
        ax4.set_yticks(ym)
        font_sz = 7.5 if len(sorted_meths) <= 25 else 6.0
        ax4.set_yticklabels([f"{k} [{meth_dict[k]['super_category']}]" for k in sorted_meths], fontsize=font_sz, fontweight="bold")
        ax4.set_xlim([0, 108])
        ax4.set_xlabel("Score (%)", fontweight="bold")
        ax4.set_title(f"PER-METHOD PERFORMANCE: {champ_model} ({len(sorted_meths)} Methods)", fontsize=12, fontweight="bold", pad=10)
        ax4.legend(loc="lower right", fontsize=8.5, framealpha=0.9)
        ax4.grid(axis="x", linestyle="--", alpha=0.5)

    plt.suptitle(
        f"{dataset_label.upper()} MULTI-METHOD FORENSIC BENCHMARK (BALANCED ACCURACY EVALUATION)",
        fontsize=15, fontweight="bold", y=0.99
    )
    plt.tight_layout(rect=[0, 0.02, 1, 0.96])
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Multi-method Deepfake Benchmark (Celeb-DF++ & DF40).")
    parser.add_argument("--dataset", type=str, default="celebdf_pp", choices=["celebdf_pp", "df40", "auto"],
                        help="Dataset preset: 'celebdf_pp' (skips Celeb-DFv2 swaps, default 300/method) or 'df40' (default 150/method).")
    parser.add_argument("--data-dir", type=str, default="", help="Root directory of Celeb-DF++ or DF40.")
    parser.add_argument("--real-dir", nargs="*", default=[], help="Optional extra directories from which ONLY Real samples are imported.")
    parser.add_argument("--skip-methods", nargs="*", default=[], help="Extra fake method names to skip.")
    parser.add_argument("--fakes-per-method", type=int, default=-1,
                        help="Fakes to sample per method/category (-1 = preset: 300 for celebdf_pp, 150 for df40; 0 = all).")
    parser.add_argument("--sample-by", type=str, default="method", choices=["method", "super_category"],
                        help="Sampling unit: 'method' (each generator folder) or 'super_category' (FS/FR/TF/EFS/FE).")
    parser.add_argument("--max-reals", type=int, default=0, help="Max real videos to keep (0 = keep ALL reals in pipeline, default).")
    parser.add_argument("--models", nargs="+", default=["pe", "clip", "vit"], help="Models to evaluate (pe, clip, vit, efficientnet-b4, dinov3).")
    parser.add_argument("--strategy", type=str, default="youden",
                        choices=["youden", "youden_w60", "target_90_75", "recall_90", "recall_95", "f2"],
                        help="Threshold optimization strategy on Train split (default: 'youden' = max Balanced Accuracy).")
    parser.add_argument("--train-ratio", type=float, default=0.70, help="Calibration/Train split proportion (default: 0.70).")
    parser.add_argument("--max-frames", type=int, default=8, help="Uniform sampled frames per video/frame-seq (default: 8).")
    parser.add_argument("--batch-videos", type=int, default=16, help="Mini-batch size before Stage 3 GPU forward pass.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for deterministic sampling & splitting.")
    parser.add_argument("--output-dir", type=str, default="", help="Output directory for results, checkpoints & dashboard.")
    parser.add_argument("--dry-run-inventory", action="store_true", help="Print discovered & sampled method inventory and exit without GPU inference.")
    parser.add_argument("--recalibrate-only", action="store_true", help="Skip GPU inference and recompute tables/charts from existing checkpoint.jsonl.")
    parser.add_argument("--hf-token", type=str, default=None, help="Optional Hugging Face token.")
    args = parser.parse_args()

    if args.hf_token:
        os.environ["HF_TOKEN"] = args.hf_token

    if args.fakes_per_method < 0:
        args.fakes_per_method = 300 if args.dataset == "celebdf_pp" else (150 if args.dataset == "df40" else 200)

    if not args.output_dir:
        args.output_dir = f"/kaggle/working/results/{args.dataset}_benchmark"
    os.makedirs(args.output_dir, exist_ok=True)

    dataset_label = "Celeb-DF++" if args.dataset == "celebdf_pp" else ("DF40" if args.dataset == "df40" else "Multi-Method Benchmark")
    checkpoint_path = os.path.join(args.output_dir, "checkpoint.jsonl")

    # Discovery & deterministic sampling (can skip filesystem scan if recalibrate-only)
    if args.recalibrate_only and (not args.data_dir or not os.path.exists(args.data_dir)):
        loader = MultiMethodDatasetLoader(data_root="", dataset_type=args.dataset)
        sampled, train_samples, test_samples = [], [], []
        inv, sampled_by_m = {}, {}
        data_dir = args.data_dir or "<cached_checkpoint>"
    else:
        if not args.data_dir:
            parser.error("--data-dir is required unless --recalibrate-only is used with an existing checkpoint.")
        data_dir = discover_dataset_root(args.data_dir, args.dataset)
        loader = MultiMethodDatasetLoader(
            data_root=data_dir,
            dataset_type=args.dataset,
            real_dirs=args.real_dir,
            skip_methods=args.skip_methods,
        )

        if len(loader.samples) == 0 and not args.recalibrate_only:
            logger.error(f"No media samples found in '{data_dir}'. Check path and directory structure.")
            return

        inv = loader.get_method_counts()
        sampled = loader.sample_dataset(
            fakes_per_method=args.fakes_per_method,
            max_reals=args.max_reals,
            sample_by=args.sample_by,
            seed=args.seed,
        )
        train_samples, test_samples = MultiMethodDatasetLoader.get_train_test_splits(
            sampled, train_ratio=args.train_ratio, seed=args.seed
        )

        # Print Inventory Table
        print("\n" + "=" * 106)
        print(f"   {dataset_label.upper()} SAMPLING & DATASET INVENTORY (Seed={args.seed})")
        print("=" * 106)
        print(f"Dataset Root:       {data_dir}")
        if args.real_dir:
            print(f"Extra Real Dirs:    {args.real_dir}")
        if loader.skipped_counts:
            print(f"Skipped Legacy CDF: {loader.skipped_counts}")

        sampled_by_m = {}
        for s in sampled:
            d = sampled_by_m.setdefault(s.method, {"total_avail": inv.get(s.method, {}).get("count", 0), "sampled": 0, "is_fake": int(s.is_fake), "sc": s.super_category})
            d["sampled"] += 1

        print(f"\n{'Method / Subset':30s} | {'Scenario':10s} | {'Class':6s} | {'Available':9s} | {'Sampled':9s}")
        print("-" * 80)
        for m in sorted(sampled_by_m.keys(), key=lambda k: (sampled_by_m[k]["is_fake"], sampled_by_m[k]["sc"], k)):
            info = sampled_by_m[m]
            cls_lbl = "FAKE" if info["is_fake"] else "REAL"
            print(f"{m[:30]:30s} | {info['sc']:10s} | {cls_lbl:6s} | {info['total_avail']:9d} | {info['sampled']:9d}")

        n_real_tot = sum(1 for s in sampled if not s.is_fake)
        n_fake_tot = sum(1 for s in sampled if s.is_fake)
        n_fake_methods = len({s.method for s in sampled if s.is_fake})
        print("-" * 80)
        print(f"TOTAL SAMPLED: {len(sampled)} ({n_real_tot} Real, {n_fake_tot} Fake across {n_fake_methods} Fake methods)")
        print(f"Splits:        Train/Calib={len(train_samples)} ({sum(1 for s in train_samples if not s.is_fake)} Real, {sum(1 for s in train_samples if s.is_fake)} Fake) | "
              f"Held-Out Test={len(test_samples)} ({sum(1 for s in test_samples if not s.is_fake)} Real, {sum(1 for s in test_samples if s.is_fake)} Fake)")
        print("=" * 106 + "\n")

        if n_real_tot == 0:
            logger.warning("ZERO Real samples discovered! Balanced Accuracy & ROC-AUC require Real samples. Pass --real-dir <path-to-reals> if reals live outside --data-dir.")

        if args.dry_run_inventory:
            print("[+] Dry-run inventory complete. Exiting without GPU inference.")
            return

        # Save deterministic sample manifest
        manifest_path = os.path.join(args.output_dir, "sampled_manifest.json")
        with open(manifest_path, "w", encoding="utf-8") as mf:
            json.dump(
                {
                    "dataset": args.dataset,
                    "fakes_per_method": args.fakes_per_method,
                    "sample_by": args.sample_by,
                    "real_count": n_real_tot,
                    "fake_count": n_fake_tot,
                    "fake_methods_count": n_fake_methods,
                    "skipped_methods": loader.skipped_counts,
                    "sampled_methods": sampled_by_m,
                },
                mf, indent=2
            )

    completed_map = load_checkpoint(checkpoint_path)

    if args.recalibrate_only:
        if not completed_map:
            logger.error(f"No records found in '{checkpoint_path}'. Cannot recalibrate.")
            return
        model_keys = list(next(iter(completed_map.values()))["scores"].keys())
        logger.info(f"Recalibrate-only mode: loaded {len(completed_map)} cached records for models {model_keys}.")
    else:
        detector = SCRFDDetector(conf_threshold=0.50)
        forensic_models = init_forensic_models(args.models)
        if not forensic_models:
            logger.error("No forensic models could be loaded. Exiting.")
            return
        model_keys = list(forensic_models.keys())

        eval_items = [("train", s) for s in train_samples] + [("test", s) for s in test_samples]
        pending = [
            (sp, s) for (sp, s) in eval_items
            if s.sample_id not in completed_map
            or not all(m in completed_map[s.sample_id]["scores"] for m in model_keys)
        ]
        print(f"Checkpoint Status: {len(eval_items) - len(pending)}/{len(eval_items)} cached; {len(pending)} remaining.\n")

        t_start = time.time()
        batch_size = max(1, args.batch_videos)
        faces_detected = 0
        samples_processed = 0

        with open(checkpoint_path, "a", encoding="utf-8") as ckpt_f:
            for b_start in range(0, len(pending), batch_size):
                batch_items = pending[b_start:b_start + batch_size]
                batch_crops: Dict[str, List[np.ndarray]] = {m: [] for m in model_keys}
                batch_meta: List[Tuple[str, MultiMethodSample, Dict[str, int]]] = []

                for split_name, sample in batch_items:
                    frames = extract_sample_frames(sample, max_frames=args.max_frames)
                    crop_counts = {m: 0 for m in model_keys}
                    allow_raw = sample.media_type in {"frames", "image"}

                    sample_got_face = False
                    for f in frames:
                        primary = detect_face_robust(
                            detector, f.image_bgr, f.frame_index, f.timestamp_sec, allow_raw_fallback=allow_raw
                        )
                        if primary is None:
                            continue
                        sample_got_face = True

                        for m_name, model in forensic_models.items():
                            t_sz = model.get_target_size() if hasattr(model, "get_target_size") else (224, 224)
                            if "vit" in m_name.lower():
                                c = crop_context_face(f.image_bgr, primary.bbox, expansion_factor=1.20, target_size=t_sz)
                            elif "efficientnet" in m_name.lower() or "sbi" in m_name.lower():
                                c = crop_context_face(f.image_bgr, primary.bbox, expansion_factor=1.15, target_size=t_sz)
                            else:
                                c = align_face_gend(f.image_bgr, primary.landmarks_5, target_size=t_sz, scale=1.30)
                                if c is None:
                                    c = crop_context_face(f.image_bgr, primary.bbox, expansion_factor=1.30, target_size=t_sz)
                            if c is not None:
                                batch_crops[m_name].append(c)
                                crop_counts[m_name] += 1

                    samples_processed += 1
                    if sample_got_face:
                        faces_detected += 1
                    batch_meta.append((split_name, sample, crop_counts))

                # Batched GPU Stage 3 forward pass
                batch_preds: Dict[str, List[float]] = {}
                for m_name, model in forensic_models.items():
                    crops = batch_crops[m_name]
                    batch_preds[m_name] = model.predict_crops(crops, batch_size=64) if crops else []

                cursors = {m: 0 for m in model_keys}
                for split_name, sample, crop_counts in batch_meta:
                    existing_scores = completed_map.get(sample.sample_id, {}).get("scores", {})
                    vid_scores = dict(existing_scores)

                    for m_name, model in forensic_models.items():
                        cnt = crop_counts[m_name]
                        f_scores = batch_preds[m_name][cursors[m_name]:cursors[m_name] + cnt]
                        cursors[m_name] += cnt
                        vid_scores[m_name] = round(float(model.aggregate_scores(f_scores)), 5) if f_scores else 0.0

                    record = {
                        "split": split_name,
                        "sample_id": sample.sample_id,
                        "method": sample.method,
                        "super_category": sample.super_category,
                        "source_domain": sample.source_domain,
                        "is_fake": bool(sample.is_fake),
                        "media_type": sample.media_type,
                        "scores": vid_scores,
                    }
                    completed_map[sample.sample_id] = record
                    ckpt_f.write(json.dumps(record) + "\n")
                ckpt_f.flush()

                done_cnt = min(b_start + batch_size, len(pending))
                if done_cnt % (batch_size * 5) == 0 or done_cnt == len(pending):
                    elapsed = time.time() - t_start
                    rate = done_cnt / max(1e-3, elapsed)
                    eta_min = ((len(pending) - done_cnt) / max(1e-3, rate)) / 60.0
                    cov = 100.0 * faces_detected / max(1, samples_processed)
                    print(f"  Progress: {done_cnt:5d}/{len(pending):5d} ({rate:.2f} samples/s | Face Cov: {cov:.1f}% | ETA: {eta_min:.1f} min)")

    # Assemble Train & Held-Out Test arrays matching the sampled manifest
    train_records = [completed_map[s.sample_id] for s in train_samples if s.sample_id in completed_map]
    test_records = [completed_map[s.sample_id] for s in test_samples if s.sample_id in completed_map]
    if not train_records and not test_records:
        all_recs = list(completed_map.values())
        train_records = [r for r in all_recs if r.get("split") == "train"]
        test_records = [r for r in all_recs if r.get("split") == "test"]

    train_y = [1 if r["is_fake"] else 0 for r in train_records]
    test_y = [1 if r["is_fake"] else 0 for r in test_records]
    train_scores = {m: [r["scores"].get(m, 0.0) for r in train_records] for m in model_keys}
    test_scores = {m: [r["scores"].get(m, 0.0) for r in test_records] for m in model_keys}

    train_thresholds: Dict[str, float] = {}
    metrics_05: Dict[str, Dict[str, Any]] = {}
    metrics_bal: Dict[str, Dict[str, Any]] = {}

    for m in model_keys:
        t_opt = find_optimal_threshold(train_y, train_scores[m], strategy=args.strategy)
        train_thresholds[m] = t_opt
        metrics_05[m] = evaluate_at_threshold(test_y, test_scores[m], 0.50)
        metrics_bal[m] = evaluate_at_threshold(test_y, test_scores[m], t_opt)

    # Print Table 2: Held-Out Test @ Default 0.50
    print("\n" + "=" * 140)
    print(f"   TABLE 2: HELD-OUT TEST PERFORMANCE @ DEFAULT THRESHOLD = 0.50 (N = {len(test_y)} SAMPLES)")
    print("=" * 140)
    print(f"{'Forensic Detector':24s} | {'Cutoff':8s} | {'Bal Acc':8s} | {'MCC':7s} | {'ROC-AUC':7s} | {'PR-AUC':7s} | {'Recall(Fake)':12s} | {'Spec(Real)':10s} | {'FPR(Real)':9s} | {'Acc':7s} | {'F1':6s}")
    print("-" * 140)
    for m, d in metrics_05.items():
        print(f"{m:24s} | {0.500:8.3f} | {d['balanced_accuracy']*100:6.2f}% | {d['mcc']:+7.4f} | {d['roc_auc']:7.4f} | {d['pr_auc']:7.4f} | "
              f"{d['recall']*100:10.2f}% | {d['specificity']*100:8.2f}% | {d['fpr_on_real']*100:7.2f}% | {d['accuracy']*100:5.2f}% | {d['f1']:6.4f}")

    # Print Table 3: Held-Out Test @ Frozen T*_bal
    print("\n" + "=" * 140)
    print(f"   TABLE 3: HELD-OUT TEST PERFORMANCE @ FROZEN TRAIN-OPTIMIZED T* [{args.strategy.upper()}] (N = {len(test_y)} SAMPLES)")
    print("=" * 140)
    print(f"{'Forensic Detector':24s} | {'Frozen T*':9s} | {'Bal Acc':8s} | {'MCC':7s} | {'ROC-AUC':7s} | {'PR-AUC':7s} | {'Recall(Fake)':12s} | {'Spec(Real)':10s} | {'FPR(Real)':9s} | {'Acc':7s} | {'F1':6s}")
    print("-" * 140)
    for m, d in metrics_bal.items():
        print(f"{m:24s} | {d['threshold']:9.3f} | {d['balanced_accuracy']*100:6.2f}% | {d['mcc']:+7.4f} | {d['roc_auc']:7.4f} | {d['pr_auc']:7.4f} | "
              f"{d['recall']*100:10.2f}% | {d['specificity']*100:8.2f}% | {d['fpr_on_real']*100:7.2f}% | {d['accuracy']*100:5.2f}% | {d['f1']:6.4f}")
    print("=" * 140 + "\n")

    # Print Real Subset Specificity Breakdown (if any reals exist)
    real_subsets = sorted({r["method"] for r in test_records if not r["is_fake"]})
    if real_subsets:
        print("=" * 116)
        print("   NEGATIVE CLASS BREAKDOWN: HELD-OUT REAL SUBSET SPECIFICITY (% CORRECTLY CLASSIFIED REAL)")
        print("=" * 116)
        rhdr = f"{'Real Subset':20s} | {'N_Test':6s} | " + " | ".join([f"{m[:18]:26s}" for m in model_keys])
        print(rhdr)
        print("-" * len(rhdr))
        for rs in real_subsets:
            rs_recs = [r for r in test_records if not r["is_fake"] and r["method"] == rs]
            cells = []
            for m in model_keys:
                sc_arr = np.array([r["scores"].get(m, 0.0) for r in rs_recs], dtype=np.float32)
                sp05 = float(np.mean(sc_arr < 0.50)) * 100.0
                spbal = float(np.mean(sc_arr < train_thresholds[m])) * 100.0
                cells.append(f"@0.50:{sp05:5.1f}%  @T*:{spbal:5.1f}%")
            print(f"{rs[:20]:20s} | {len(rs_recs):6d} | " + " | ".join(cells))
        print("=" * 116 + "\n")

    # Compute & Print Table 4: Scenario / Super-Category Breakdown
    sc_metrics = compute_pairwise_method_metrics(test_records, model_keys, train_thresholds, group_field="super_category")
    method_metrics = compute_pairwise_method_metrics(test_records, model_keys, train_thresholds, group_field="method")

    super_cats = sorted(list(sc_metrics[model_keys[0]].keys()))
    if super_cats:
        print("=" * 132)
        print("   TABLE 4: HELD-OUT TEST BREAKDOWN BY SCENARIO (BALANCED ACCURACY, MCC & ROC-AUC VS REAL @ FROZEN T*)")
        print("=" * 132)
        hdr = f"{'Scenario':12s} | {'N_Test':6s} | " + " | ".join([f"{m[:20]:34s}" for m in model_keys])
        print(hdr)
        print("-" * len(hdr))
        for sc in super_cats:
            n_sc = sc_metrics[model_keys[0]][sc]["count"]
            cells = []
            for m in model_keys:
                sm = sc_metrics[m][sc]
                cells.append(f"Bal:{sm['bal_acc_bal']*100:5.1f}% MCC:{sm['mcc_bal']:+5.2f} AUC:{sm['roc_auc_vs_real']:.3f}")
            print(f"{sc:12s} | {n_sc:6d} | " + " | ".join(cells))
        print("=" * 132 + "\n")

    # Table 5: Per-Method Breakdown for Champion Detector (sorted worst-to-best Bal Acc)
    has_reals = len(set(test_y)) >= 2
    champ = max(model_keys, key=lambda m: metrics_bal[m]["balanced_accuracy"] if has_reals else metrics_bal[m]["roc_auc"])
    print("=" * 136)
    print(f"   TABLE 5: PER-METHOD BREAKDOWN FOR TOP DETECTOR [{champ}] (ALL {len(method_metrics[champ])} TEST METHODS)")
    print("=" * 136)
    print(f"{'Method':28s} | {'Cat':6s} | {'N_Test':6s} | {'Rec@0.50':8s} | {'Rec@T*':8s} | {'BalAcc@0.50':11s} | {'BalAcc@T*':10s} | {'MCC@T*':8s} | {'AUC vs Real':11s}")
    print("-" * 136)
    for meth in sorted(method_metrics[champ].keys(), key=lambda k: method_metrics[champ][k]["bal_acc_bal"]):
        mm = method_metrics[champ][meth]
        print(f"{meth[:28]:28s} | {mm['super_category']:6s} | {mm['count']:6d} | {mm['recall_05']*100:6.2f}% | "
              f"{mm['recall_bal']*100:6.2f}% | {mm['bal_acc_05']*100:9.2f}% | {mm['bal_acc_bal']*100:8.2f}% | {mm['mcc_bal']:+8.4f} | {mm['roc_auc_vs_real']:11.4f}")
    print("=" * 136 + "\n")

    # Export CSV per-method summary across ALL models
    csv_path = os.path.join(args.output_dir, "per_method_metrics.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as cf:
        writer = csv.writer(cf)
        writer.writerow([
            "model", "method", "super_category", "test_count", "frozen_threshold",
            "recall_at_0.50", "recall_at_t_star", "real_specificity_at_0.50", "real_specificity_at_t_star",
            "bal_acc_at_0.50", "bal_acc_at_t_star", "mcc_at_0.50", "mcc_at_t_star", "roc_auc_vs_real"
        ])
        for m in model_keys:
            for meth, mm in sorted(method_metrics[m].items()):
                writer.writerow([
                    m, meth, mm["super_category"], mm["count"], train_thresholds[m],
                    mm["recall_05"], mm["recall_bal"], mm["real_spec_05"], mm["real_spec_bal"],
                    mm["bal_acc_05"], mm["bal_acc_bal"], mm["mcc_05"], mm["mcc_bal"], mm["roc_auc_vs_real"]
                ])

    # Export Dashboard & Full JSON Summary
    chart_path = os.path.join(args.output_dir, "multi_method_dashboard.png")
    plot_multi_method_dashboard(
        dataset_label=dataset_label,
        test_y=test_y,
        test_scores=test_scores,
        metrics_05=metrics_05,
        metrics_bal=metrics_bal,
        sc_metrics=sc_metrics,
        method_metrics=method_metrics,
        save_path=chart_path,
    )

    json_path = os.path.join(args.output_dir, "benchmark_results.json")
    with open(json_path, "w", encoding="utf-8") as jf:
        json.dump(
            {
                "dataset": args.dataset,
                "data_dir": data_dir,
                "strategy": args.strategy,
                "fakes_per_method": args.fakes_per_method,
                "sample_by": args.sample_by,
                "train_samples": len(train_records),
                "test_samples": len(test_records),
                "learned_train_thresholds": train_thresholds,
                "test_metrics_default_0_50": metrics_05,
                "test_metrics_train_calibrated": metrics_bal,
                "test_scenario_breakdown": sc_metrics,
                "test_per_method_breakdown": method_metrics,
            },
            jf, indent=2
        )

    print(f"[+] Saved Benchmark JSON Results:   {json_path}")
    print(f"[+] Saved Per-Method CSV Breakdown: {csv_path}")
    print(f"[+] Saved 4-Panel Dashboard Figure: {chart_path}\n")


if __name__ == "__main__":
    main()
