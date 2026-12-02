"""
Fast Offline Recalibration & Cross-Dataset Label-Shift Evaluation Script.

1. Learns all decision thresholds (T*) strictly on the Celeb-DF v2 Train/Calibration split.
2. Applies those exact frozen T* values (zero re-tuning) to:
     - Celeb-DF v2 Held-Out Test split
     - Optional Celeb-DF++ cross-dataset checkpoint (--cross-checkpoint)
3. Evaluates all 9 threshold strategies (including Prior-Weighted Youden 10:90)
   under both Prior-Invariant / Raw Benchmark metrics and 10:90 Real-World
   importance-weighted metrics (RW_Precision, RW_F1, RW_MCC, RW_PR-AUC).
"""

import os
import sys
import json
import argparse
import numpy as np
import matplotlib.pyplot as plt
from typing import Dict, List, Any

# Ensure local 'src' directory takes priority in sys.path
src_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src"))
if src_dir not in sys.path:
    sys.path.insert(0, src_dir)

from pipeline.evaluation.forensic_metrics import (
    CALIBRATION_STRATEGIES,
    evaluate_locked_strategies,
    print_dual_view_tables,
)
from pipeline.utils.logging import get_logger

logger = get_logger("recalibrate_celebdf")


def _load_records(jsonl_path: str) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except Exception:
                continue
    return records


def plot_strategy_comparison(
    comparison_results: List[Dict[str, Any]],
    model_name: str,
    save_path: str,
    rw_pos_prior: float = 0.10,
):
    """Plot Recall vs FPR and RW-F1 / RW-MCC trade-offs across threshold strategies."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(17, 6.5), dpi=150)
    strats = [r["strategy_label"] for r in comparison_results]
    recalls = [r["recall"] * 100.0 for r in comparison_results]
    fprs = [r["fpr_on_real"] * 100.0 for r in comparison_results]
    rw_f1s = [r["rw_f1"] * 100.0 for r in comparison_results]
    thresholds = [r["threshold"] for r in comparison_results]
    x = np.arange(len(strats))

    # Panel 1: Recall vs FPR vs RW-F1
    w = 0.27
    b1 = ax1.bar(x - w, recalls, w, label="TPR / Recall (%)", color="#D32F2F", alpha=0.88)
    b2 = ax1.bar(x, fprs, w, label="FPR on Real (%)", color="#1976D2", alpha=0.88)
    b3 = ax1.bar(x + w, rw_f1s, w, label=f"RW-F1 @ {int(rw_pos_prior*100)}:{int((1-rw_pos_prior)*100)} (%)", color="#388E3C", alpha=0.88)
    for grp in (b1, b2, b3):
        for r in grp:
            h = r.get_height()
            ax1.annotate(f"{h:.1f}", xy=(r.get_x() + r.get_width() / 2, h),
                         xytext=(0, 2), textcoords="offset points", ha="center", va="bottom", fontsize=7, fontweight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels(strats, rotation=25, ha="right", fontweight="bold", fontsize=8.5)
    ax1.set_ylim([0.0, 116.0])
    ax1.set_ylabel("Percentage (%)", fontweight="bold")
    ax1.set_title(f"HELD-OUT TEST: RECALL, FPR & REAL-WORLD F1 ({model_name})", fontweight="bold", pad=10)
    ax1.legend(loc="upper right", framealpha=0.9)
    ax1.grid(axis="y", linestyle="--", alpha=0.5)

    # Panel 2: Learned Thresholds across strategies
    bars_t = ax2.bar(x, thresholds, 0.48, color="#5E35B1", alpha=0.88)
    for r in bars_t:
        h = r.get_height()
        ax2.annotate(f"{h:.3f}", xy=(r.get_x() + r.get_width() / 2, h),
                     xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8, fontweight="bold")
    ax2.axhline(0.50, color="black", linestyle=":", lw=1.5, label="Default 0.50 Cutoff")
    ax2.set_xticks(x)
    ax2.set_xticklabels(strats, rotation=25, ha="right", fontweight="bold", fontsize=8.5)
    ax2.set_ylim([0.0, 1.12])
    ax2.set_ylabel("Frozen Train Threshold T*", fontweight="bold")
    ax2.set_title("FROZEN THRESHOLDS LEARNED ON CELEB-DF v2 TRAIN", fontweight="bold", pad=10)
    ax2.legend(loc="upper left")
    ax2.grid(axis="y", linestyle="--", alpha=0.5)

    plt.suptitle(f"LABEL-SHIFT CALIBRATION & STRATEGY TRADE-OFFS ({model_name})", fontsize=13, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def _resolve_checkpoint(path_arg: str, fallbacks: List[str]) -> str:
    if path_arg and os.path.exists(path_arg):
        return path_arg
    for cand in fallbacks:
        if cand and os.path.exists(cand):
            return cand
    return path_arg


def main():
    parser = argparse.ArgumentParser(
        description="Lock thresholds on Celeb-DF v2 Train split and evaluate raw + 10:90 real-world metrics."
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="/kaggle/working/results/celebdf_full_benchmark/celebdf_full_checkpoint.jsonl",
        help="Path to Celeb-DF v2 checkpoint JSONL (Train/Test splits).",
    )
    parser.add_argument(
        "--cross-checkpoint",
        type=str,
        default="",
        help="Optional Celeb-DF++ checkpoint JSONL for locked cross-dataset evaluation (zero re-tuning).",
    )
    parser.add_argument(
        "--cross-split",
        type=str,
        default="all",
        choices=["all", "test"],
        help="Subset of --cross-checkpoint to evaluate ('all' default, or 'test' only).",
    )
    parser.add_argument(
        "--rw-pos-prior",
        type=float,
        default=0.10,
        help="Target real-world positive (Fake) prior for importance reweighting (default: 0.10 = 10%% Fake / 90%% Real).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="/kaggle/working/results/celebdf_full_benchmark",
        help="Output directory to save comparison JSON and charts.",
    )
    args = parser.parse_args()

    ckpt_path = _resolve_checkpoint(
        args.checkpoint,
        [
            "./celebdf_full_checkpoint.jsonl",
            "results/celebdf_full_benchmark/celebdf_full_checkpoint.jsonl",
            "/kaggle/working/celebdf_full_checkpoint.jsonl",
        ],
    )
    if not os.path.exists(ckpt_path):
        logger.error(f"Calibration checkpoint '{args.checkpoint}' not found.")
        return

    all_v2 = _load_records(ckpt_path)
    train_records = [r for r in all_v2 if r.get("split") == "train"]
    test_records = [r for r in all_v2 if r.get("split") == "test"]
    if not train_records or not test_records:
        logger.error(f"Checkpoint '{ckpt_path}' must contain both 'train' and 'test' split records.")
        return

    models = list(train_records[0]["scores"].keys())
    train_y = [1 if r["is_fake"] else 0 for r in train_records]
    test_y = [1 if r["is_fake"] else 0 for r in test_records]
    train_scores = {m: [r["scores"].get(m, 0.0) for r in train_records] for m in models}
    test_scores = {m: [r["scores"].get(m, 0.0) for r in test_records] for m in models}

    print("\n" + "=" * 148)
    print("   STRICT CALIBRATION-TO-TEST LOCKED EVALUATION & LABEL-SHIFT REWEIGHTING (10% FAKE / 90% REAL)")
    print("=" * 148)
    print(f"Calibration Source (FROZEN T*): {ckpt_path} -> Train Split N = {len(train_records)} "
          f"({sum(train_y)} Fake / {len(train_y) - sum(train_y)} Real)")
    print(f"Held-Out Test Split:            N = {len(test_records)} ({sum(test_y)} Fake / {len(test_y) - sum(test_y)} Real)")

    # 1. Learn T* ONLY on Celeb-DF v2 Train split, evaluate on Celeb-DF v2 Held-Out Test
    v2_results, frozen_thresholds = evaluate_locked_strategies(
        calib_y=train_y,
        calib_scores_by_model=train_scores,
        eval_y=test_y,
        eval_scores_by_model=test_scores,
        rw_pos_prior=args.rw_pos_prior,
        strategies=CALIBRATION_STRATEGIES,
    )
    print_dual_view_tables("CELEB-DF v2 HELD-OUT TEST", v2_results, rw_pos_prior=args.rw_pos_prior)

    payload: Dict[str, Any] = {
        "calibration_source": ckpt_path,
        "calibration_train_count": len(train_records),
        "rw_pos_prior": args.rw_pos_prior,
        "frozen_train_thresholds": frozen_thresholds,
        "celebdf_v2_test_count": len(test_records),
        "celebdf_v2_test_results": v2_results,
    }

    # 2. Optional Cross-Dataset Evaluation (Celeb-DF++) using EXACT SAME frozen T* (ZERO re-tuning)
    cross_path = args.cross_checkpoint
    if cross_path:
        cross_path = _resolve_checkpoint(
            cross_path,
            [
                "/kaggle/working/results/celebdf_pp_benchmark/checkpoint.jsonl",
                "results/celebdf_pp_benchmark/checkpoint.jsonl",
            ],
        )
        if os.path.exists(cross_path):
            cross_all = _load_records(cross_path)
            cross_recs = [r for r in cross_all if r.get("split") == "test"] if args.cross_split == "test" else cross_all
            # Keep only models present in cross checkpoint
            cross_models = [m for m in models if cross_recs and m in cross_recs[0].get("scores", {})]
            if cross_recs and cross_models:
                cross_y = [1 if r["is_fake"] else 0 for r in cross_recs]
                cross_scores = {m: [r["scores"].get(m, 0.0) for r in cross_recs] for m in cross_models}
                cross_results, _ = evaluate_locked_strategies(
                    calib_y=train_y,
                    calib_scores_by_model=train_scores,
                    eval_y=cross_y,
                    eval_scores_by_model=cross_scores,
                    rw_pos_prior=args.rw_pos_prior,
                    strategies=CALIBRATION_STRATEGIES,
                    locked_thresholds=frozen_thresholds,
                )
                print_dual_view_tables(
                    f"CELEB-DF++ CROSS-DATASET ({args.cross_split.upper()} | FROZEN CELEB-DF v2 T*)",
                    cross_results,
                    rw_pos_prior=args.rw_pos_prior,
                )
                payload["cross_dataset_source"] = cross_path
                payload["cross_dataset_split"] = args.cross_split
                payload["cross_dataset_count"] = len(cross_recs)
                payload["celebdf_pp_cross_results"] = cross_results
        else:
            logger.warning(f"Cross-dataset checkpoint '{args.cross_checkpoint}' not found; skipping cross-dataset view.")

    os.makedirs(args.output_dir, exist_ok=True)
    top_model = "GenD (CLIP-L)" if "GenD (CLIP-L)" in v2_results else models[0]
    chart_path = os.path.join(args.output_dir, "recalibrated_strategies_comparison.png")
    plot_strategy_comparison(v2_results[top_model], top_model, chart_path, rw_pos_prior=args.rw_pos_prior)

    thresh_path = os.path.join(args.output_dir, "frozen_thresholds.json")
    with open(thresh_path, "w", encoding="utf-8") as tf:
        json.dump(frozen_thresholds, tf, indent=2)

    json_path = os.path.join(args.output_dir, "recalibrated_strategies_summary.json")
    with open(json_path, "w", encoding="utf-8") as jf:
        json.dump(payload, jf, indent=2)

    print(f"\n[+] Saved Frozen Thresholds JSON:     {thresh_path}")
    print(f"[+] Saved Dual-View Evaluation JSON:  {json_path}")
    print(f"[+] Saved Strategy Comparison Chart:  {chart_path}\n")


if __name__ == "__main__":
    main()
