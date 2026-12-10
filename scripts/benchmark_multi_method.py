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
from sklearn.metrics import roc_curve, roc_auc_score

# Ensure local 'src' directory takes priority in sys.path
src_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src"))
if src_dir not in sys.path:
    sys.path.insert(0, src_dir)

from pipeline.data.multi_method_loader import MultiMethodDatasetLoader, MultiMethodSample
from pipeline.data.video_reader import VideoReader, SampledFrame
from pipeline.detection.scrfd_detector import SCRFDDetector
from pipeline.detection.detection_utils import FaceDetection
from pipeline.preprocessing.face_alignment import align_face_gend
from pipeline.preprocessing.face_cropping import crop_context_face, extract_tta_face_views
from pipeline.evaluation.detection_metrics import (
    compute_frame_quality_weight,
    aggregate_quality_weighted_scores,
)
from pipeline.forensics.vit_detector import ViTDeepfakeDetector
from pipeline.forensics.sbi_detector import SBIEfficientNetDetector
from pipeline.forensics.clip_detector import GenDCLIPDetector
from pipeline.forensics.pe_detector import GenDPEDetector
from pipeline.forensics.dinov3_detector import GenDDINOv3Detector
from pipeline.forensics.skyra_detector import (
    SkyraVideoDetector,
    SKYRA_RL_MODEL_ID,
    SKYRA_SFT_MODEL_ID,
)
from pipeline.evaluation.forensic_metrics import (
    CALIBRATION_STRATEGIES,
    find_threshold_by_strategy,
    compute_dual_view_metrics,
    evaluate_locked_strategies,
    print_dual_view_tables,
)
from pipeline.utils.logging import get_logger

logger = get_logger("benchmark_multi_method")


def init_forensic_models(
    model_names: List[str],
    skyra_backend: str = "transformers",
    skyra_4bit: bool = False,
    skyra_frames: int = 16,
    skyra_max_tokens: int = 1024,
    skyra_enhanced: bool = False,
    skyra_sharp_only: bool = False,
) -> Dict[str, Any]:
    """Instantiate requested forensic detection models."""
    models = {}
    skyra_suffix = " (Enhanced)" if skyra_enhanced else (" (Sharp)" if skyra_sharp_only else "")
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
            elif key in ["skyra", "skyra-rl"]:
                models[f"Skyra-RL{skyra_suffix}"] = SkyraVideoDetector(
                    model_id=SKYRA_RL_MODEL_ID,
                    backend=skyra_backend,
                    load_in_4bit=skyra_4bit,
                    num_frames=skyra_frames,
                    max_new_tokens=skyra_max_tokens,
                    sharp_frame_selection=skyra_sharp_only or skyra_enhanced,
                    enhanced_tta=skyra_enhanced,
                )
            elif key == "skyra-sft":
                models[f"Skyra-SFT{skyra_suffix}"] = SkyraVideoDetector(
                    model_id=SKYRA_SFT_MODEL_ID,
                    backend=skyra_backend,
                    load_in_4bit=skyra_4bit,
                    num_frames=skyra_frames,
                    max_new_tokens=skyra_max_tokens,
                    sharp_frame_selection=skyra_sharp_only or skyra_enhanced,
                    enhanced_tta=skyra_enhanced,
                )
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
    target_recall: float = 0.90,
    rw_pos_prior: float = 0.10,
) -> float:
    """Delegate threshold optimization to shared forensic_metrics calibrator."""
    t_opt, _ = find_threshold_by_strategy(
        y_true, scores, strategy=strategy, target_recall=target_recall, rw_pos_prior=rw_pos_prior
    )
    return t_opt


def evaluate_at_threshold(
    y_true: List[int],
    scores: List[float],
    threshold: float,
    rw_pos_prior: float = 0.10,
) -> Dict[str, Any]:
    """Compute both Raw Benchmark metrics and Real-World Prior-Adjusted metrics."""
    return compute_dual_view_metrics(y_true, scores, threshold=threshold, rw_pos_prior=rw_pos_prior)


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
                raw_acc_05 = float(np.mean((s_pair >= 0.50).astype(int) == y_pair))
                raw_acc_bal = float(np.mean((s_pair >= t_bal).astype(int) == y_pair))
            else:
                bal_05, bal_bal, raw_acc_05, raw_acc_bal, pair_auc = rec_05, rec_bal, rec_05, rec_bal, 0.0

            results[m][g] = {
                "count": len(g_recs),
                "super_category": g_recs[0]["super_category"] if g_recs else "Fake",
                "recall_05": round(rec_05, 4),
                "recall_bal": round(rec_bal, 4),
                "bal_acc_05": round(bal_05, 4),
                "bal_acc_bal": round(bal_bal, 4),
                "raw_acc_05": round(raw_acc_05, 4),
                "raw_acc_bal": round(raw_acc_bal, 4),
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

    # Panel 2: BalAcc, RawAcc & AUROC (@0.50 vs @T*)
    ax2 = axes[0, 1]
    x = np.arange(len(models))
    w = 0.18
    b_bal05 = [metrics_05[m]["balanced_accuracy"] * 100.0 for m in models]
    b_balcal = [metrics_bal[m]["balanced_accuracy"] * 100.0 for m in models]
    b_rawcal = [metrics_bal[m]["accuracy"] * 100.0 for m in models]
    b_auroc = [metrics_bal[m]["roc_auc"] * 100.0 for m in models]

    bars = [
        ax2.bar(x - 1.5 * w, b_bal05, w, label="BalAcc @ 0.50", color="#90CAF9"),
        ax2.bar(x - 0.5 * w, b_balcal, w, label="BalAcc @ T*", color="#1565C0"),
        ax2.bar(x + 0.5 * w, b_rawcal, w, label="RawAcc @ T*", color="#388E3C"),
        ax2.bar(x + 1.5 * w, b_auroc, w, label="AUROC (%)", color="#7B1FA2"),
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
    ax2.set_title("BALANCED ACC, RAW ACC & AUROC", fontsize=12, fontweight="bold", pad=10)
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
    parser.add_argument("--models", nargs="+", default=["pe", "clip", "vit"],
                        help="Models to evaluate (pe, clip, vit, efficientnet-b4, dinov3, skyra, skyra-rl, skyra-sft).")
    parser.add_argument("--strategy", type=str, default="youden",
                        choices=["youden", "youden_w60", "prior_10_90", "target_90_75", "recall_90", "recall_92", "recall_95", "recall_98", "f2"],
                        help="Primary threshold optimization strategy (default: 'youden' = max Balanced Accuracy).")
    parser.add_argument("--calib-checkpoint", type=str, default="",
                        help="Optional external calibration checkpoint (e.g. Celeb-DF v2 celebdf_full_checkpoint.jsonl) to lock T* strictly from its 'train' split without re-tuning.")
    parser.add_argument("--test-only", action="store_true",
                        help="Evaluate ONLY the held-out test split (useful for heavy MLLM classifiers like Skyra on exact benchmark splits).")
    parser.add_argument("--eval-all", action="store_true",
                        help="Evaluate ALL sampled videos as the test split (zero-shot T=0.50, ideal for small curated sets like 83 wild YouTube videos).")
    parser.add_argument("--skyra-backend", type=str, default="transformers", choices=["transformers", "vllm"],
                        help="Inference backend for Skyra MLLM models (default: transformers).")
    parser.add_argument("--skyra-4bit", action="store_true",
                        help="Load Skyra in 4-bit NF4 quantization for single 15-16 GB GPU (T4/P100).")
    parser.add_argument("--skyra-frames", type=int, default=16,
                        help="Uniform frames extracted per video for Skyra (official default: 16).")
    parser.add_argument("--skyra-max-tokens", type=int, default=1024,
                        help="Max generated tokens per video for Skyra CoT reasoning + verdict (default: 1024).")
    parser.add_argument("--skyra-enhanced", action="store_true",
                        help="Enable Enhanced Skyra: quality-gated sharp-frame selection + dual-scale TTA (256p global + 320p portrait/hflip) fused in log-odds space.")
    parser.add_argument("--skyra-sharp-only", action="store_true",
                        help="Enable 1-pass quality-gated sharp-frame selection for Skyra (no 2nd TTA pass).")
    parser.add_argument("--rw-pos-prior", type=float, default=0.10,
                        help="Real-world Fake prior for importance-weighted metrics (default: 0.10 = 10%% Fake / 90%% Real).")
    parser.add_argument("--train-ratio", type=float, default=0.70, help="Calibration/Train split proportion (default: 0.70).")
    parser.add_argument("--max-frames", type=int, default=8, help="Uniform sampled frames per video/frame-seq (default: 8).")
    parser.add_argument("--batch-videos", type=int, default=16, help="Mini-batch size before Stage 3 GPU forward pass.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for deterministic sampling & splitting.")
    parser.add_argument("--output-dir", type=str, default="", help="Output directory for results, checkpoints & dashboard.")
    parser.add_argument("--dry-run-inventory", action="store_true", help="Print discovered & sampled method inventory and exit without GPU inference.")
    parser.add_argument("--tta-quality-gate", action="store_true",
                        help="Enable 4-view Test-Time Augmentation (TTA) + quality-weighted aggregation (down-weights blurry/low-res frames).")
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
        if args.eval_all:
            train_samples, test_samples = [], list(sampled)
        else:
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
        forensic_models = init_forensic_models(
            args.models,
            skyra_backend=args.skyra_backend,
            skyra_4bit=args.skyra_4bit,
            skyra_frames=args.skyra_frames,
            skyra_max_tokens=args.skyra_max_tokens,
            skyra_enhanced=args.skyra_enhanced,
            skyra_sharp_only=args.skyra_sharp_only,
        )
        if not forensic_models:
            logger.error("No forensic models could be loaded. Exiting.")
            return
        model_keys = list(forensic_models.keys())
        face_models = {k: v for k, v in forensic_models.items() if not getattr(v, "is_video_model", False)}
        video_models = {k: v for k, v in forensic_models.items() if getattr(v, "is_video_model", False)}
        detector = SCRFDDetector(conf_threshold=0.50) if face_models else None

        if args.eval_all:
            eval_items = [("test", s) for s in test_samples]
            print(f"[--eval-all] Evaluating ALL {len(eval_items)} sampled videos (zero-shot mode, no train split).")
        elif args.test_only:
            eval_items = [("test", s) for s in test_samples]
            print(f"[--test-only] Evaluating held-out test split only: {len(eval_items)} samples (skipping {len(train_samples)} train samples).")
        else:
            eval_items = [("train", s) for s in train_samples] + [("test", s) for s in test_samples]
        pending = [
            (sp, s) for (sp, s) in eval_items
            if s.sample_id not in completed_map
            or not all(m in completed_map[s.sample_id]["scores"] for m in model_keys)
        ]
        print(f"Checkpoint Status: {len(eval_items) - len(pending)}/{len(eval_items)} cached; {len(pending)} remaining.\n")

        t_start = time.time()
        batch_size = 1 if (video_models and not face_models) else max(1, args.batch_videos)
        progress_every = 5 if (video_models and not face_models) else batch_size * 5
        faces_detected = 0
        samples_processed = 0
        reasoning_path = os.path.join(args.output_dir, "skyra_reasoning.jsonl")

        with open(checkpoint_path, "a", encoding="utf-8") as ckpt_f, \
             open(reasoning_path, "a", encoding="utf-8") as reason_f:
            for b_start in range(0, len(pending), batch_size):
                batch_items = pending[b_start:b_start + batch_size]
                batch_crops: Dict[str, List[np.ndarray]] = {m: [] for m in face_models}
                # Per-sample metadata: (split_name, sample, crop_counts, frame_specs, video_model_results)
                batch_meta: List[Tuple[str, MultiMethodSample, Dict[str, int], Dict[str, List[Tuple[int, float]]], Dict[str, Dict[str, Any]]]] = []

                for split_name, sample in batch_items:
                    crop_counts = {m: 0 for m in face_models}
                    frame_specs: Dict[str, List[Tuple[int, float]]] = {m: [] for m in face_models}
                    video_results: Dict[str, Dict[str, Any]] = {}

                    if face_models and detector is not None:
                        frames = extract_sample_frames(sample, max_frames=args.max_frames)
                        allow_raw = sample.media_type in {"frames", "image"}

                        sample_got_face = False
                        for f in frames:
                            primary = detect_face_robust(
                                detector, f.image_bgr, f.frame_index, f.timestamp_sec, allow_raw_fallback=allow_raw
                            )
                            if primary is None:
                                continue
                            sample_got_face = True

                            q_wt = (
                                compute_frame_quality_weight(
                                    f.image_bgr, primary.bbox, primary.confidence, primary.landmarks_5
                                )
                                if args.tta_quality_gate else 1.0
                            )

                            for m_name, model in face_models.items():
                                t_sz = model.get_target_size() if hasattr(model, "get_target_size") else (224, 224)
                                is_vit = "vit" in m_name.lower()
                                is_sbi = "efficientnet" in m_name.lower() or "sbi" in m_name.lower()
                                base_scale = 1.20 if is_vit else (1.15 if is_sbi else 1.30)
                                use_align = not (is_vit or is_sbi)

                                if args.tta_quality_gate:
                                    views = extract_tta_face_views(
                                        f.image_bgr,
                                        primary.bbox,
                                        primary.landmarks_5,
                                        target_size=t_sz,
                                        base_scale=base_scale,
                                        use_alignment=use_align,
                                    )
                                else:
                                    if use_align:
                                        c = align_face_gend(f.image_bgr, primary.landmarks_5, target_size=t_sz, scale=base_scale)
                                        if c is None:
                                            c = crop_context_face(f.image_bgr, primary.bbox, expansion_factor=base_scale, target_size=t_sz)
                                    else:
                                        c = crop_context_face(f.image_bgr, primary.bbox, expansion_factor=base_scale, target_size=t_sz)
                                    views = [c] if c is not None else []

                                if views:
                                    batch_crops[m_name].extend(views)
                                    crop_counts[m_name] += len(views)
                                    frame_specs[m_name].append((len(views), q_wt))

                        if sample_got_face:
                            faces_detected += 1

                    for m_name, v_model in video_models.items():
                        res = v_model.predict_video(sample.path, frame_paths=sample.frame_paths)
                        video_results[m_name] = res
                        r_entry = {
                            "sample_id": sample.sample_id,
                            "split": split_name,
                            "method": sample.method,
                            "super_category": sample.super_category,
                            "is_fake": bool(sample.is_fake),
                            "model": m_name,
                            "score": res["score"],
                            "verdict": res["verdict"],
                            "artifacts": res["artifacts"],
                            "reasoning": res["reasoning"],
                        }
                        if res.get("view_scores"):
                            r_entry["view_scores"] = res["view_scores"]
                        reason_f.write(json.dumps(r_entry) + "\n")
                        reason_f.flush()

                    samples_processed += 1
                    batch_meta.append((split_name, sample, crop_counts, frame_specs, video_results))

                # Batched GPU Stage 3 forward pass for face-crop models
                batch_preds: Dict[str, List[float]] = {}
                for m_name, model in face_models.items():
                    crops = batch_crops[m_name]
                    batch_preds[m_name] = model.predict_crops(crops, batch_size=64) if crops else []

                cursors = {m: 0 for m in face_models}
                for split_name, sample, crop_counts, frame_specs, video_results in batch_meta:
                    existing_scores = completed_map.get(sample.sample_id, {}).get("scores", {})
                    vid_scores = dict(existing_scores)

                    for m_name, model in face_models.items():
                        cnt = crop_counts[m_name]
                        raw_preds = batch_preds[m_name][cursors[m_name]:cursors[m_name] + cnt]
                        cursors[m_name] += cnt
                        if not raw_preds:
                            vid_scores[m_name] = 0.0
                        elif args.tta_quality_gate:
                            f_scores, f_weights = [], []
                            p_cur = 0
                            for n_views, q_wt in frame_specs[m_name]:
                                v_sc = raw_preds[p_cur:p_cur + n_views]
                                p_cur += n_views
                                if v_sc:
                                    f_scores.append(float(np.mean(v_sc)))
                                    f_weights.append(q_wt)
                            vid_scores[m_name] = round(
                                float(aggregate_quality_weighted_scores(f_scores, f_weights, trim_ratio=0.15)),
                                5,
                            )
                        else:
                            vid_scores[m_name] = round(float(model.aggregate_scores(raw_preds)), 5)

                    for m_name, res in video_results.items():
                        vid_scores[m_name] = round(float(res["score"]), 6)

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
                if (video_models and done_cnt <= 3) or done_cnt % progress_every == 0 or done_cnt == len(pending):
                    elapsed = time.time() - t_start
                    rate = done_cnt / max(1e-3, elapsed)
                    eta_min = ((len(pending) - done_cnt) / max(1e-3, rate)) / 60.0
                    if face_models:
                        cov = 100.0 * faces_detected / max(1, samples_processed)
                        extra = f"Face Cov: {cov:.1f}%"
                    else:
                        extra = f"Video Mode: {args.skyra_frames}f/vid"
                    print(f"  Progress: {done_cnt:5d}/{len(pending):5d} ({rate:.2f} samples/s | {extra} | ETA: {eta_min:.1f} min)")

    # Assemble Train & Held-Out Test arrays matching the sampled manifest
    train_records = [completed_map[s.sample_id] for s in train_samples if s.sample_id in completed_map]
    test_records = [completed_map[s.sample_id] for s in test_samples if s.sample_id in completed_map]
    if not train_records and not test_records:
        all_recs = list(completed_map.values())
        train_records = [r for r in all_recs if r.get("split") == "train"]
        test_records = [r for r in all_recs if r.get("split") == "test"]

    # Determine calibration source: strictly external Celeb-DF v2 Train split if --calib-checkpoint is given
    calib_source_desc = "Local Train Split"
    if args.calib_checkpoint and os.path.exists(args.calib_checkpoint):
        ext_map = load_checkpoint(args.calib_checkpoint)
        ext_train = [r for r in ext_map.values() if r.get("split") == "train"]
        if ext_train:
            calib_y = [1 if r["is_fake"] else 0 for r in ext_train]
            calib_scores = {m: [r["scores"].get(m, 0.0) for r in ext_train] for m in model_keys}
            calib_source_desc = f"FROZEN External Train ({args.calib_checkpoint}, N={len(ext_train)})"
            # Cross-dataset evaluation uses held-out test split (or all records if evaluating external frozen T*)
            logger.info(f"Locked calibration strictly to {calib_source_desc} (zero re-tuning on target dataset).")
        else:
            calib_y = [1 if r["is_fake"] else 0 for r in train_records]
            calib_scores = {m: [r["scores"].get(m, 0.0) for r in train_records] for m in model_keys}
    else:
        calib_y = [1 if r["is_fake"] else 0 for r in train_records]
        calib_scores = {m: [r["scores"].get(m, 0.0) for r in train_records] for m in model_keys}

    if not calib_y:
        calib_source_desc = "Zero-Shot Test-Only (T = 0.50)"
        active_strategies = [("Zero-Shot Verdict (T = 0.50)", "default", 0.50)]
    else:
        active_strategies = CALIBRATION_STRATEGIES

    test_y = [1 if r["is_fake"] else 0 for r in test_records]
    test_scores = {m: [r["scores"].get(m, 0.0) for r in test_records] for m in model_keys}

    # Evaluate strategies (Raw & Dual-View)
    dual_view_results, _ = evaluate_locked_strategies(
        calib_y=calib_y,
        calib_scores_by_model=calib_scores,
        eval_y=test_y,
        eval_scores_by_model=test_scores,
        rw_pos_prior=args.rw_pos_prior,
        strategies=active_strategies,
    )
    print_dual_view_tables(
        f"{dataset_label.upper()} EVALUATION ({calib_source_desc})",
        dual_view_results,
        rw_pos_prior=args.rw_pos_prior,
    )

    train_thresholds: Dict[str, float] = {}
    metrics_05: Dict[str, Dict[str, Any]] = {}
    metrics_bal: Dict[str, Dict[str, Any]] = {}

    for m in model_keys:
        t_opt = find_optimal_threshold(calib_y, calib_scores[m], strategy=args.strategy, rw_pos_prior=args.rw_pos_prior) if calib_y else 0.50
        train_thresholds[m] = t_opt
        metrics_05[m] = evaluate_at_threshold(test_y, test_scores[m], 0.50, rw_pos_prior=args.rw_pos_prior)
        metrics_bal[m] = evaluate_at_threshold(test_y, test_scores[m], t_opt, rw_pos_prior=args.rw_pos_prior)

    # Print Table 2: Held-Out Test @ Default 0.50
    print("\n" + "=" * 76)
    print(f"   TABLE 2: HELD-OUT TEST PERFORMANCE @ DEFAULT THRESHOLD = 0.50 (N = {len(test_y)} SAMPLES)")
    print("=" * 76)
    print(f"{'Forensic Detector':24s} | {'Cutoff':8s} | {'BalAcc':8s} | {'RawAcc':8s} | {'AUROC':7s}")
    print("-" * 76)
    for m, d in metrics_05.items():
        print(f"{m:24s} | {0.500:8.3f} | {d['balanced_accuracy']*100:7.2f}% | {d['accuracy']*100:7.2f}% | {d['roc_auc']:7.4f}")

    # Print Table 3: Held-Out Test @ Frozen T*_bal
    print("\n" + "=" * 76)
    print(f"   TABLE 3: HELD-OUT TEST PERFORMANCE @ FROZEN TRAIN-OPTIMIZED T* [{args.strategy.upper()}] (N = {len(test_y)} SAMPLES)")
    print("=" * 76)
    print(f"{'Forensic Detector':24s} | {'Frozen T*':9s} | {'BalAcc':8s} | {'RawAcc':8s} | {'AUROC':7s}")
    print("-" * 76)
    for m, d in metrics_bal.items():
        print(f"{m:24s} | {d['threshold']:9.3f} | {d['balanced_accuracy']*100:7.2f}% | {d['accuracy']*100:7.2f}% | {d['roc_auc']:7.4f}")
    print("=" * 76 + "\n")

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
        print("   TABLE 4: HELD-OUT TEST BREAKDOWN BY SCENARIO (BALACC, RAWACC & AUROC VS REAL @ FROZEN T*)")
        print("=" * 132)
        hdr = f"{'Scenario':12s} | {'N_Test':6s} | " + " | ".join([f"{m[:20]:34s}" for m in model_keys])
        print(hdr)
        print("-" * len(hdr))
        for sc in super_cats:
            n_sc = sc_metrics[model_keys[0]][sc]["count"]
            cells = []
            for m in model_keys:
                sm = sc_metrics[m][sc]
                cells.append(f"Bal:{sm['bal_acc_bal']*100:5.1f}% Raw:{sm['raw_acc_bal']*100:5.1f}% AUC:{sm['roc_auc_vs_real']:.3f}")
            print(f"{sc:12s} | {n_sc:6d} | " + " | ".join(cells))
        print("=" * 132 + "\n")

    # Table 5: Per-Method Breakdown for Champion Detector (sorted worst-to-best Bal Acc)
    has_reals = len(set(test_y)) >= 2
    champ = max(model_keys, key=lambda m: metrics_bal[m]["balanced_accuracy"] if has_reals else metrics_bal[m]["roc_auc"])
    print("=" * 98)
    print(f"   TABLE 5: PER-METHOD BREAKDOWN FOR TOP DETECTOR [{champ}] (ALL {len(method_metrics[champ])} TEST METHODS)")
    print("=" * 98)
    print(f"{'Method':28s} | {'Cat':6s} | {'N_Test':6s} | {'BalAcc@0.50':11s} | {'BalAcc@T*':10s} | {'RawAcc@T*':10s} | {'AUROC':7s}")
    print("-" * 98)
    for meth in sorted(method_metrics[champ].keys(), key=lambda k: method_metrics[champ][k]["bal_acc_bal"]):
        mm = method_metrics[champ][meth]
        print(f"{meth[:28]:28s} | {mm['super_category']:6s} | {mm['count']:6d} | {mm['bal_acc_05']*100:9.2f}% | "
              f"{mm['bal_acc_bal']*100:8.2f}% | {mm['raw_acc_bal']*100:8.2f}% | {mm['roc_auc_vs_real']:7.4f}")
    print("=" * 98 + "\n")

    # Export CSV per-method summary across ALL models
    csv_path = os.path.join(args.output_dir, "per_method_metrics.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as cf:
        writer = csv.writer(cf)
        writer.writerow([
            "model", "method", "super_category", "test_count", "frozen_threshold",
            "bal_acc_at_0.50", "bal_acc_at_t_star", "raw_acc_at_0.50", "raw_acc_at_t_star", "roc_auc_vs_real"
        ])
        for m in model_keys:
            for meth, mm in sorted(method_metrics[m].items()):
                writer.writerow([
                    m, meth, mm["super_category"], mm["count"], train_thresholds[m],
                    mm["bal_acc_05"], mm["bal_acc_bal"], mm["raw_acc_05"], mm["raw_acc_bal"], mm["roc_auc_vs_real"]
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
                "calibration_source": calib_source_desc,
                "rw_pos_prior": args.rw_pos_prior,
                "strategy": args.strategy,
                "fakes_per_method": args.fakes_per_method,
                "sample_by": args.sample_by,
                "train_samples": len(train_records),
                "test_samples": len(test_records),
                "learned_train_thresholds": train_thresholds,
                "dual_view_strategy_comparison": dual_view_results,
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
