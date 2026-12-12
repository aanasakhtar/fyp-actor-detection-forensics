"""
Phase B Selective Stage-2 (Skyra-RL) Runner & Source-of-Truth Evaluator (`100/tech` Scale).

Takes `stage1_predictions_p3_pe.jsonl` (from Phase A `P3_Temporal_PE`) + `master_manifest_100.json`,
imports all cached `stage2_checkpoint.jsonl` records from prior runs (`--resume-dirs`), runs
`Skyra-RL` (`2` parallel T4 GPUs) ONLY on uncached/Error videos escalated below `t_stage1` (or `has_face=False`),
and produces the final Source-of-Truth metrics report strictly on BalAcc, RawAcc, and AUROC (zero MCC).
"""

import os
import sys
import gc
import csv
import json
import math
import time
import argparse
import threading
import subprocess
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

src_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src"))
if src_dir not in sys.path:
    sys.path.insert(0, src_dir)

scripts_dir = os.path.dirname(__file__)
if scripts_dir not in sys.path:
    sys.path.insert(0, scripts_dir)

from pipeline.evaluation.forensic_metrics import compute_forensic_metrics
from pipeline.forensics.hybrid_cascade import combine_cascade_prediction
from pipeline.utils.logging import get_logger
from benchmark_hybrid_cascade import (
    _import_resume_checkpoints,
    _load_all_stage2_records,
    _merge_worker_shards,
    load_jsonl_checkpoint,
)

logger = get_logger("run_phase_b_skyra_cascade")


def load_stage1_predictions(path: str) -> Dict[str, Dict[str, Any]]:
    """Load Phase A Stage-1 predictions JSONL keyed by `sample_id`."""
    return load_jsonl_checkpoint(path)


def build_phase_b_escalation_queue(
    manifest_samples: List[Dict[str, Any]],
    stage1_preds: Dict[str, Dict[str, Any]],
    cached_stage2: Dict[str, Dict[str, Any]],
    retry_errors: bool = False,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, int]]:
    """
    Determine which manifest samples are escalated by Stage 1 (`P3_Temporal_PE`)
    and which of those still need Stage-2 `Skyra-RL` inference.
    """
    escalated_all: List[Dict[str, Any]] = []
    pending_to_run: List[Dict[str, Any]] = []
    exited_s1 = 0
    no_face_esc = 0
    reused_cache = 0
    error_retries = 0

    for sample in manifest_samples:
        sid = sample["sample_id"]
        s1 = stage1_preds.get(sid)
        if s1 is None:
            has_face = False
            esc = True
        else:
            has_face = bool(s1.get("has_face", False))
            p_s1 = float(s1.get("p_stage1", 0.0))
            t_s1 = float(s1.get("t_stage1", 0.50))
            esc = bool(s1.get("escalate_to_stage2", (not has_face) or (p_s1 < t_s1)))

        if not esc:
            exited_s1 += 1
            continue

        if not has_face:
            no_face_esc += 1
        escalated_all.append(sample)

        s2 = cached_stage2.get(sid)
        if s2 is None:
            pending_to_run.append(sample)
        elif retry_errors and s2.get("skyra_verdict") == "Error":
            error_retries += 1
            pending_to_run.append(sample)
        else:
            reused_cache += 1

    stats = {
        "total_videos": len(manifest_samples),
        "stage1_exited": exited_s1,
        "stage2_escalated": len(escalated_all),
        "no_face_escalated": no_face_esc,
        "cached_stage2_reused": reused_cache,
        "pending_skyra_inference": len(pending_to_run),
        "error_retries": error_retries,
    }
    return escalated_all, pending_to_run, stats


def _metrics_with_ci(y_true: List[int], y_scores: List[float], threshold: float) -> Dict[str, Any]:
    """Compute strictly BalAcc (with 95% CI), RawAcc, AUROC + TPR/TNR/counts (NO MCC)."""
    m = compute_forensic_metrics(y_true, y_scores, threshold=threshold)
    cm = m["confusion_matrix"]
    tn, fp = cm[0][0], cm[0][1]
    fn, tp = cm[1][0], cm[1][1]
    n = max(1, len(y_true))
    bal = float(m["balanced_accuracy"])
    ci95 = round(1.96 * math.sqrt(max(0.0, bal * (1.0 - bal) / n)), 4)
    return {
        "threshold": round(float(threshold), 4),
        "bal_acc": bal,
        "ci95_bal_acc": ci95,
        "raw_acc": m["accuracy"],
        "roc_auc": m["roc_auc"],
        "tpr": round(float(tp / max(1, tp + fn)), 4),
        "tnr": round(float(tn / max(1, tn + fp)), 4),
        "tp": int(tp),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "n_samples": len(y_true),
    }


def evaluate_source_of_truth_cascade(
    manifest_samples: List[Dict[str, Any]],
    stage1_preds: Dict[str, Dict[str, Any]],
    stage2_cache: Dict[str, Dict[str, Any]],
    output_dir: str = "",
) -> Dict[str, Any]:
    """
    Evaluate Stage-1 P3_Temporal_PE + Stage-2 Skyra-RL Cascade on the full manifest.
    Strictly reports BalAcc (+ 95% CI), RawAcc, and AUROC (zero MCC).
    """
    rows: List[Dict[str, Any]] = []
    for s in manifest_samples:
        sid = s["sample_id"]
        s1 = stage1_preds.get(sid, {})
        s2 = stage2_cache.get(sid, {})
        has_face = bool(s1.get("has_face", False))
        p_s1 = float(s1.get("p_stage1", 0.0)) if has_face else 0.0
        t_s1 = float(s1.get("t_stage1", 0.50))
        p_base = float(s1.get("p_base_pe", 0.0)) if has_face else 0.0
        esc = bool(s1.get("escalate_to_stage2", (not has_face) or (p_s1 < t_s1)))

        comb = combine_cascade_prediction(
            p_stage1=p_s1,
            t_stage1=t_s1,
            has_face=has_face,
            escalated=esc,
            p_skyra=s2.get("p_skyra"),
            skyra_verdict=s2.get("skyra_verdict"),
            t_skyra=0.50,
            skyra_artifacts=s2.get("skyra_artifacts", s2.get("artifacts", [])),
        )
        rows.append({
            "sample_id": sid,
            "tier": s.get("tier", "Unknown"),
            "method": s.get("method", "Unknown"),
            "super_category": s.get("super_category", "Fake" if s.get("is_fake") else "Real"),
            "is_fake": bool(s.get("is_fake", False)),
            "has_face": has_face,
            "p_base_pe": p_base,
            "p_stage1": p_s1,
            "t_stage1": t_s1,
            "escalated": esc,
            "cascade_score": comb["cascade_score"],
            "cascade_pred": comb["cascade_pred"],
            "decided_by": comb["decided_by"],
            "skyra_missing": bool(esc and s2.get("p_skyra") is None and s2.get("skyra_verdict") is None),
        })

    y_all = [1 if r["is_fake"] else 0 for r in rows]
    t_adapted = float(rows[0]["t_stage1"]) if rows else 0.50
    model_specs: Dict[str, Tuple[List[float], float]] = {
        "Stage1 :: Base GenD (PE-L)": ([r["p_base_pe"] for r in rows], 0.903),
        "Stage1 :: P3_Temporal_PE": ([r["p_stage1"] for r in rows], t_adapted),
        "Cascade :: P3_Temporal_PE -> Skyra": ([r["cascade_score"] for r in rows], 0.50),
    }

    overall = {name: _metrics_with_ci(y_all, sc, th) for name, (sc, th) in model_specs.items()}

    all_reals = [i for i, r in enumerate(rows) if not r["is_fake"]]
    celeb_reals = [i for i, r in enumerate(rows) if (not r["is_fake"]) and r["tier"] in {"Tier1_CelebDFv2", "Tier2_CelebDFpp"}]
    modern_reals = [i for i, r in enumerate(rows) if (not r["is_fake"]) and r["tier"] in {"Tier3A_CivicBench", "Tier4_WildYT"}]

    def _eval_idx(idxs: List[int]) -> Dict[str, Dict[str, Any]]:
        ys = [y_all[i] for i in idxs]
        return {name: _metrics_with_ci(ys, [sc[i] for i in idxs], th) for name, (sc, th) in model_specs.items()}

    per_tier: Dict[str, Any] = {}
    for tier in sorted({r["tier"] for r in rows}):
        fakes = [i for i, r in enumerate(rows) if r["tier"] == tier and r["is_fake"]]
        reals = [i for i, r in enumerate(rows) if r["tier"] == tier and not r["is_fake"]]
        if not reals:
            reals = modern_reals if tier in {"Tier3B_AIGVDBench", "Tier3A_CivicBench"} else (celeb_reals or all_reals)
        per_tier[tier] = {"n_fake": len(fakes), "n_real_eval": len(reals), "models": _eval_idx(fakes + reals)}

    per_super_category: Dict[str, Any] = {}
    for sc in sorted({r["super_category"] for r in rows if r["is_fake"]}):
        fakes = [i for i, r in enumerate(rows) if r["super_category"] == sc and r["is_fake"]]
        reals = modern_reals if sc in {"T2V_Open", "T2V_Commercial", "Wild_YT"} else celeb_reals
        if not reals:
            reals = all_reals
        per_super_category[sc] = {"n_fake": len(fakes), "n_real_eval": len(reals), "models": _eval_idx(fakes + reals)}

    per_real_subset: Dict[str, Any] = {}
    for sub in sorted({r["method"] for r in rows if not r["is_fake"]}):
        idxs = [i for i, r in enumerate(rows) if (not r["is_fake"]) and r["method"] == sub]
        spec = {name: round(sum(1 for j in idxs if sc_v[j] < th) / max(1, len(idxs)), 4) for name, (sc_v, th) in model_specs.items()}
        per_real_subset[sub] = {"n_real": len(idxs), "specificity": spec}

    per_method: List[Dict[str, Any]] = []
    for meth in sorted({r["method"] for r in rows if r["is_fake"]}):
        fakes = [i for i, r in enumerate(rows) if r["is_fake"] and r["method"] == meth]
        tier = rows[fakes[0]]["tier"]
        sc = rows[fakes[0]]["super_category"]
        reals = modern_reals if tier in {"Tier3A_CivicBench", "Tier3B_AIGVDBench", "Tier4_WildYT"} else celeb_reals
        if not reals:
            reals = all_reals
        rm = _eval_idx(fakes + reals)
        row_out = {"method": meth, "tier": tier, "super_category": sc, "n_fake": len(fakes), "n_real_eval": len(reals)}
        for key, tag in [
            ("Stage1 :: Base GenD (PE-L)", "base_pe"),
            ("Stage1 :: P3_Temporal_PE", "p3_pe_s1"),
            ("Cascade :: P3_Temporal_PE -> Skyra", "cascade"),
        ]:
            row_out[f"{tag}_bal_acc"] = rm[key]["bal_acc"]
            row_out[f"{tag}_ci95"] = rm[key]["ci95_bal_acc"]
            row_out[f"{tag}_raw_acc"] = rm[key]["raw_acc"]
            row_out[f"{tag}_auroc"] = rm[key]["roc_auc"]
            row_out[f"{tag}_tpr"] = rm[key]["tpr"]
        per_method.append(row_out)

    n_tot = len(rows)
    n_esc = sum(1 for r in rows if r["escalated"])
    n_exit = n_tot - n_esc
    esc_stats = {
        "total_videos": n_tot,
        "stage1_exited": n_exit,
        "stage2_escalated": n_esc,
        "gpu_compute_saved_pct": round(100.0 * n_exit / max(1, n_tot), 2),
        "skyra_rescued_fakes": sum(1 for r in rows if r["is_fake"] and r["decided_by"] == "Stage2_Skyra_Rescue"),
        "skyra_added_fps": sum(1 for r in rows if (not r["is_fake"]) and r["decided_by"] == "Stage2_Skyra_Rescue"),
        "missing_stage2_predictions": sum(1 for r in rows if r["skyra_missing"]),
    }

    results = {
        "overall": overall,
        "escalation_stats": esc_stats,
        "per_tier": per_tier,
        "per_super_category": per_super_category,
        "per_real_subset": per_real_subset,
        "per_method": per_method,
    }

    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        with open(os.path.join(output_dir, "source_of_truth_100_results.json"), "w", encoding="utf-8") as jf:
            json.dump(results, jf, indent=2)
        if per_method:
            keys = list(per_method[0].keys())
            with open(os.path.join(output_dir, "source_of_truth_100_per_method.csv"), "w", newline="", encoding="utf-8") as cf:
                w = csv.DictWriter(cf, fieldnames=keys)
                w.writeheader()
                w.writerows(per_method)
        _save_sot_dashboard(results, os.path.join(output_dir, "source_of_truth_100_dashboard.png"))

    return results


def _save_sot_dashboard(results: Dict[str, Any], out_png: str) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:
        logger.warning(f"Skipping dashboard PNG generation: {e}")
        return

    ov = results["overall"]
    pt = results["per_tier"]
    prs = results["per_real_subset"]
    pm = results["per_method"]

    fig, axes = plt.subplots(2, 2, figsize=(16, 11))
    fig.suptitle("Source-of-Truth Benchmark (100 Samples/Technique): P3_Temporal_PE -> Skyra-RL", fontsize=14, fontweight="bold")

    specs = [
        ("Stage1 :: Base GenD (PE-L)", "Base PE-L", "#64748b"),
        ("Stage1 :: P3_Temporal_PE", "Stage1 P3_Temp_PE", "#0284c7"),
        ("Cascade :: P3_Temporal_PE -> Skyra", "Cascade P3_PE->Skyra", "#059669"),
    ]

    # Panel 1: Overall
    ax = axes[0, 0]
    metrics = ["bal_acc", "raw_acc", "roc_auc"]
    x = np.arange(len(metrics))
    w = 0.25
    for i, (k, lbl, col) in enumerate(specs):
        ax.bar(x + (i - 1) * w, [ov[k][m] * 100.0 for m in metrics], w, label=lbl, color=col)
    ax.set_xticks(x)
    ax.set_xticklabels(["BalAcc (%)", "RawAcc (%)", "AUROC x100"])
    ax.set_ylim(45, 100)
    ax.set_title(f"Overall (N={results['escalation_stats']['total_videos']})")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)

    # Panel 2: Per-Tier BalAcc
    ax = axes[0, 1]
    tiers = sorted(pt.keys())
    xt = np.arange(len(tiers))
    for i, (k, lbl, col) in enumerate(specs):
        ax.bar(xt + (i - 1) * w, [pt[t]["models"][k]["bal_acc"] * 100.0 for t in tiers], w, label=lbl, color=col)
    ax.set_xticks(xt)
    ax.set_xticklabels([t.replace("Tier", "T").replace("_", "\n") for t in tiers], fontsize=8)
    ax.set_ylim(40, 102)
    ax.set_title("Per-Tier Balanced Accuracy (%)")
    ax.grid(axis="y", alpha=0.3)

    # Panel 3: Real Specificity
    ax = axes[1, 0]
    reals = sorted(prs.keys())
    xr = np.arange(len(reals))
    for i, (k, lbl, col) in enumerate(specs):
        ax.bar(xr + (i - 1) * w, [prs[r]["specificity"][k] * 100.0 for r in reals], w, label=lbl, color=col)
    ax.set_xticks(xr)
    ax.set_xticklabels(reals, fontsize=8)
    ax.set_ylim(50, 102)
    ax.set_title("Real-Video Specificity (% Correctly Real)")
    ax.grid(axis="y", alpha=0.3)

    # Panel 4: Cascade BalAcc across key & hard methods
    ax = axes[1, 1]
    focus = [
        "SadTalker", "EchoMimic", "LivePortrait", "DaGAN", "FSRT", "SimSwap",
        "CivicBench_Wan2.2-5B", "CivicBench_SANA-Video", "AIGVDBench_Sora", "AIGVDBench_Luma", "AIGVDBench_Vidu"
    ]
    pm_map = {r["method"]: r for r in pm}
    shown = [m for m in focus if m in pm_map] or [r["method"] for r in pm[:10]]
    xm = np.arange(len(shown))
    ax.bar(xm - 0.18, [pm_map[m]["base_pe_bal_acc"] * 100.0 for m in shown], 0.36, label="Base PE-L", color="#64748b")
    ax.bar(xm + 0.18, [pm_map[m]["cascade_bal_acc"] * 100.0 for m in shown], 0.36, label="Cascade P3_PE->Skyra", color="#059669")
    ax.set_xticks(xm)
    ax.set_xticklabels(shown, rotation=30, ha="right", fontsize=8)
    ax.set_ylim(40, 102)
    ax.set_title("Method BalAcc: Base PE-L vs Final Cascade")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_png, dpi=160)
    plt.close(fig)


def _stream_pipe(pipe, prefix: str) -> None:
    for line in iter(pipe.readline, ""):
        txt = line.rstrip()
        if txt:
            print(f"{prefix} {txt}", flush=True)
    pipe.close()


def run_selective_skyra_workers(
    manifest_path: str,
    stage1_preds_path: str,
    output_dir: str,
    pending_samples: List[Dict[str, Any]],
    skyra_model: str = "skyra-rl",
    skyra_backend: str = "transformers",
    skyra_frames: int = 16,
    skyra_max_tokens: int = 512,
    skyra_4bit: bool = False,
    skyra_workers: int = 2,
    retry_errors: bool = False,
    worker_rank: int = -1,
    worker_total: int = 1,
) -> Dict[str, Dict[str, Any]]:
    """Run Skyra-RL only on `pending_samples` across 1 or 2 pinned T4 GPUs with atomic JSONL shards."""
    completed_s2 = _load_all_stage2_records(output_dir)
    if not pending_samples:
        _merge_worker_shards(output_dir)
        return _load_all_stage2_records(output_dir)

    import torch

    if worker_rank < 0:
        n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
        eff_workers = max(1, min(skyra_workers if skyra_workers > 0 else 2, max(1, n_gpus)))
        if eff_workers > 1 and n_gpus >= 2 and len(pending_samples) >= eff_workers:
            print(f"[PHASE B] Launching {eff_workers} data-parallel GPU workers for {len(pending_samples)} videos...", flush=True)
            procs: List[subprocess.Popen] = []
            threads: List[threading.Thread] = []
            for r in range(eff_workers):
                env = os.environ.copy()
                env["CUDA_VISIBLE_DEVICES"] = str(r)
                cmd = [
                    sys.executable, "-u", os.path.abspath(__file__),
                    "--manifest", manifest_path,
                    "--stage1-predictions", stage1_preds_path,
                    "--output-dir", output_dir,
                    "--skyra-model", skyra_model,
                    "--skyra-backend", skyra_backend,
                    "--skyra-frames", str(skyra_frames),
                    "--skyra-max-tokens", str(skyra_max_tokens),
                    "--worker-rank", str(r),
                    "--worker-total", str(eff_workers),
                ]
                if skyra_4bit:
                    cmd.append("--skyra-4bit")
                if retry_errors:
                    cmd.append("--retry-errors")
                p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=env)
                t = threading.Thread(target=_stream_pipe, args=(p.stdout, f"[GPU-{r}]"), daemon=True)
                t.start()
                procs.append(p)
                threads.append(t)

            for p in procs:
                rc = p.wait()
                if rc != 0:
                    raise RuntimeError(f"Phase B GPU worker exited with code {rc}")
            for t in threads:
                t.join(timeout=5.0)
            _merge_worker_shards(output_dir)
            return _load_all_stage2_records(output_dir)

    my_rank = max(0, worker_rank)
    my_total = max(1, worker_total)
    my_pending = [s for idx, s in enumerate(pending_samples) if idx % my_total == my_rank]
    if not my_pending:
        return completed_s2

    from pipeline.forensics.skyra_detector import SkyraVideoDetector, SKYRA_RL_MODEL_ID, SKYRA_SFT_MODEL_ID

    model_id = SKYRA_SFT_MODEL_ID if skyra_model == "skyra-sft" else SKYRA_RL_MODEL_ID
    skyra = SkyraVideoDetector(
        model_id=model_id,
        backend=skyra_backend,
        load_in_4bit=skyra_4bit,
        num_frames=skyra_frames,
        max_new_tokens=skyra_max_tokens,
    )

    ckpt_file = os.path.join(output_dir, f"stage2_worker_{my_rank}.jsonl" if worker_rank >= 0 else "stage2_checkpoint.jsonl")
    reason_file = os.path.join(output_dir, f"skyra_stage2_reasoning_{my_rank}.jsonl" if worker_rank >= 0 else "skyra_stage2_reasoning.jsonl")

    t0 = time.time()
    with open(ckpt_file, "a", encoding="utf-8") as ck_f, open(reason_file, "a", encoding="utf-8") as r_f:
        for i, sample in enumerate(my_pending, start=1):
            if not os.path.exists(sample["path"]):
                logger.warning(f"[Skyra w{my_rank}] Missing video '{sample['path']}'. Skipping.")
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
                "tier": sample.get("tier", "Unknown"),
                "method": sample.get("method", "Unknown"),
                "super_category": sample.get("super_category", "Unknown"),
                "is_fake": bool(sample.get("is_fake", False)),
                "p_skyra": round(float(res["score"]), 6),
                "verdict": res["verdict"],
                "artifacts": res.get("artifacts", []),
                "reasoning": res.get("reasoning", ""),
            }
            r_f.write(json.dumps(r_rec) + "\n")
            r_f.flush()

            if i <= 3 or i % 5 == 0 or i == len(my_pending):
                elapsed = time.time() - t0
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


def print_source_of_truth_tables(results: Dict[str, Any]) -> None:
    esc = results["escalation_stats"]
    print("\n" + "=" * 102)
    print(f"  SOURCE-OF-TRUTH 100/TECH BENCHMARK (N = {esc['total_videos']} VIDEOS | STRICTLY BalAcc / RawAcc / AUROC)")
    print(
        f"  Stage-1 Exits: {esc['stage1_exited']} ({esc['gpu_compute_saved_pct']:.1f}% saved) | "
        f"Escalated: {esc['stage2_escalated']} | Skyra Rescued: {esc['skyra_rescued_fakes']} | "
        f"Added FP: {esc['skyra_added_fps']} | Missing S2: {esc['missing_stage2_predictions']}"
    )
    print("=" * 102)
    print(f"{'Model / Cascade':38s} | {'T*':6s} | {'BalAcc (95% CI)':18s} | {'RawAcc':7s} | {'AUROC':7s} | {'TPR':6s} | {'TNR':6s}")
    print("-" * 102)
    for k, m in results["overall"].items():
        b_ci = f"{m['bal_acc']*100:5.2f}% (+/-{m['ci95_bal_acc']*100:.2f}%)"
        print(f"{k[:38]:38s} | {m['threshold']:6.3f} | {b_ci:18s} | {m['raw_acc']*100:6.2f}% | {m['roc_auc']:7.4f} | {m['tpr']*100:5.1f}% | {m['tnr']*100:5.1f}%")

    print("\n" + "=" * 102)
    print("  PER-TIER BREAKDOWN: Base PE-L vs Stage1 P3_Temporal_PE vs Final Cascade")
    print("=" * 102)
    for tier, td in results["per_tier"].items():
        b = td["models"]["Stage1 :: Base GenD (PE-L)"]
        s1 = td["models"]["Stage1 :: P3_Temporal_PE"]
        cas = td["models"]["Cascade :: P3_Temporal_PE -> Skyra"]
        print(
            f"  {tier:18s} (F={td['n_fake']:4d}, R={td['n_real_eval']:3d}) | "
            f"Base:{b['bal_acc']*100:5.2f}/{b['roc_auc']:.4f} | "
            f"S1_P3:{s1['bal_acc']*100:5.2f}/{s1['roc_auc']:.4f} | "
            f"Cascade:{cas['bal_acc']*100:5.2f}% (+/-{cas['ci95_bal_acc']*100:.2f}%) Raw={cas['raw_acc']*100:5.2f}% AUC={cas['roc_auc']:.4f}"
        )


def main():
    parser = argparse.ArgumentParser(description="Run selective Phase B Skyra-RL and evaluate 100/tech Source-of-Truth cascade.")
    parser.add_argument("--manifest", type=str, required=True, help="Path to master_manifest_100.json.")
    parser.add_argument("--stage1-predictions", type=str, required=True, help="Path to Phase A stage1_predictions_p3_pe.jsonl.")
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--resume-dirs", nargs="*", default=[], help="Optional prior checkpoint dirs (e.g. Zip 2 + prior Phase B).")
    parser.add_argument("--skyra-model", type=str, default="skyra-rl", choices=["skyra-rl", "skyra-sft"])
    parser.add_argument("--skyra-backend", type=str, default="transformers", choices=["transformers", "vllm"])
    parser.add_argument("--skyra-frames", type=int, default=16)
    parser.add_argument("--skyra-max-tokens", type=int, default=512)
    parser.add_argument("--skyra-4bit", action="store_true")
    parser.add_argument("--skyra-workers", type=int, default=2)
    parser.add_argument("--retry-errors", action="store_true")
    parser.add_argument("--skip-skyra-inference", action="store_true", help="Evaluate immediately using existing cache only.")
    parser.add_argument("--worker-rank", type=int, default=-1)
    parser.add_argument("--worker-total", type=int, default=1)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    if args.worker_rank < 0:
        for rdir in args.resume_dirs:
            _import_resume_checkpoints(args.output_dir, rdir)

    with open(args.manifest, "r", encoding="utf-8") as f:
        mdata = json.load(f)
    manifest_samples = mdata.get("samples", mdata) if isinstance(mdata, dict) else mdata
    stage1_preds = load_stage1_predictions(args.stage1_predictions)
    cached_s2 = _load_all_stage2_records(args.output_dir)

    _, pending, r_stats = build_phase_b_escalation_queue(
        manifest_samples=manifest_samples,
        stage1_preds=stage1_preds,
        cached_stage2=cached_s2,
        retry_errors=args.retry_errors,
    )
    if args.worker_rank < 0:
        print(
            f"\n[PHASE B ROUTING] Total={r_stats['total_videos']} | Stage1 Exited={r_stats['stage1_exited']} | "
            f"Escalated={r_stats['stage2_escalated']} (No-face={r_stats['no_face_escalated']}) | "
            f"Cached Stage2 Reused={r_stats['cached_stage2_reused']} | "
            f"Pending Skyra={r_stats['pending_skyra_inference']} (Retries={r_stats['error_retries']})"
        )

    if not args.skip_skyra_inference and pending:
        cached_s2 = run_selective_skyra_workers(
            manifest_path=args.manifest,
            stage1_preds_path=args.stage1_predictions,
            output_dir=args.output_dir,
            pending_samples=pending,
            skyra_model=args.skyra_model,
            skyra_backend=args.skyra_backend,
            skyra_frames=args.skyra_frames,
            skyra_max_tokens=args.skyra_max_tokens,
            skyra_4bit=args.skyra_4bit,
            skyra_workers=args.skyra_workers,
            retry_errors=args.retry_errors,
            worker_rank=args.worker_rank,
            worker_total=args.worker_total,
        )

    if args.worker_rank >= 0:
        return

    results = evaluate_source_of_truth_cascade(
        manifest_samples=manifest_samples,
        stage1_preds=stage1_preds,
        stage2_cache=cached_s2,
        output_dir=args.output_dir,
    )
    print_source_of_truth_tables(results)
    print(f"\n[+] Saved 100/tech Source-of-Truth outputs to: {args.output_dir}")


if __name__ == "__main__":
    main()
