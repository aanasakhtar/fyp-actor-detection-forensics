"""
2-Stage Hybrid Deepfake Forensic Cascade:
  Stage 1: Fast Facial Manipulation Screening (GenD PE-L + CLIP-L with 4-TTA & quality gate)
  Stage 2: Selective MLLM Full-Scene Reasoning (Skyra-RL / Skyra-SFT)

High-confidence facial manipulations flagged in Stage 1 exit immediately (saving GPU compute),
while Stage-1 negative / uncertain / no-face videos are escalated to Stage 2 so full-scene
generative AI (Sora, Kling, Wan2.2, Hunyuan1.5, Luma, etc.) is caught while preserving high
real specificity.
"""

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from pipeline.evaluation.forensic_metrics import compute_forensic_metrics

VALID_ROUTING_MODES = ("ensemble", "clip", "pe", "or", "and")


@dataclass
class HybridCascadeConfig:
    """Configuration and frozen Celeb-DF v2 calibration cutoffs for the 2-stage cascade."""

    t_pe: float = 0.903
    t_clip: float = 0.866
    t_ensemble: float = 0.885
    t_skyra: float = 0.50
    routing_mode: str = "ensemble"
    always_escalate_no_face: bool = True

    def get_stage1_threshold(self, mode: Optional[str] = None) -> float:
        m = (mode or self.routing_mode).lower().strip()
        if m == "clip":
            return float(self.t_clip)
        if m == "pe":
            return float(self.t_pe)
        return float(self.t_ensemble)


def calibrate_to_half(score: float, threshold: float) -> float:
    """
    Order-preserving piecewise-linear mapping from [0, 1] -> [0, 1] centered at 0.50.
    Guarantees calibrate_to_half(score, t) >= 0.50 iff score >= t, preserving rank order.
    """
    s = max(0.0, min(1.0, float(score)))
    t = max(1e-4, min(1.0 - 1e-4, float(threshold)))
    if s < t:
        return float(0.5 * (s / t))
    return float(0.5 + 0.5 * ((s - t) / (1.0 - t)))


def compute_stage1_score(
    p_pe: Optional[float],
    p_clip: Optional[float],
    mode: str = "ensemble",
) -> float:
    """Compute scalar Stage-1 score across GenD backbones for the specified routing mode."""
    m = mode.lower().strip()
    has_pe = p_pe is not None
    has_clip = p_clip is not None
    if not has_pe and not has_clip:
        return 0.0

    v_pe = float(p_pe) if has_pe else float(p_clip)
    v_clip = float(p_clip) if has_clip else float(p_pe)

    if m == "clip":
        return v_clip if has_clip else 0.0
    if m == "pe":
        return v_pe if has_pe else 0.0
    if m == "or":
        return max(v_pe, v_clip)
    if m == "and":
        return min(v_pe, v_clip)
    return 0.5 * (v_pe + v_clip)


def _stage1_flagged_fake(
    p_pe: Optional[float],
    p_clip: Optional[float],
    has_face: bool,
    config: HybridCascadeConfig,
    mode: Optional[str] = None,
) -> bool:
    if not has_face:
        return False
    m = (mode or config.routing_mode).lower().strip()
    if m == "clip":
        return p_clip is not None and float(p_clip) >= config.t_clip
    if m == "pe":
        return p_pe is not None and float(p_pe) >= config.t_pe
    if m == "or":
        flag_pe = p_pe is not None and float(p_pe) >= config.t_pe
        flag_clip = p_clip is not None and float(p_clip) >= config.t_clip
        return flag_pe or flag_clip
    if m == "and":
        flag_pe = p_pe is not None and float(p_pe) >= config.t_pe
        flag_clip = p_clip is not None and float(p_clip) >= config.t_clip
        return flag_pe and flag_clip

    # Default 'ensemble': calibrated score or average >= t_ensemble
    ens = compute_stage1_score(p_pe, p_clip, mode="ensemble")
    return ens >= config.t_ensemble


def should_escalate_to_stage2(
    p_pe: Optional[float],
    p_clip: Optional[float],
    has_face: bool,
    config: HybridCascadeConfig,
) -> Tuple[bool, str]:
    """
    Decide whether a sample needs Stage-2 (Skyra-RL) inspection.
    Returns (escalate, reason).
    """
    if not has_face and config.always_escalate_no_face:
        return True, "no_face_detected"

    if _stage1_flagged_fake(p_pe, p_clip, has_face=has_face, config=config):
        return False, "stage1_high_conf_fake"

    return True, "stage1_negative_or_uncertain"


def combine_cascade_prediction(
    p_stage1: float,
    t_stage1: float,
    has_face: bool,
    escalated: bool,
    p_skyra: Optional[float],
    skyra_verdict: Optional[str] = None,
    t_skyra: float = 0.50,
    skyra_artifacts: Optional[List[Any]] = None,
) -> Dict[str, Any]:
    """Combine Stage-1 and Stage-2 predictions into a unified score & decision."""
    norm_s1 = calibrate_to_half(p_stage1, t_stage1) if has_face else 0.0

    if not escalated:
        score = max(0.50, norm_s1) if norm_s1 >= 0.50 else 0.50
        return {
            "cascade_score": round(float(score), 6),
            "cascade_pred": 1,
            "decided_by": "Stage1_GenD",
            "norm_stage1": round(float(norm_s1), 6),
            "norm_skyra": 0.0,
        }

    if skyra_verdict == "Error":
        n_tags = len(skyra_artifacts) if skyra_artifacts else 0
        if n_tags >= 1:
            norm_sk = min(0.95, 0.70 + 0.08 * n_tags)
        else:
            # Truncated with zero grounded forgery tags -> abstain instead of injecting FP at 0.50
            norm_sk = 0.0
    else:
        p_sk = float(p_skyra) if p_skyra is not None else 0.0
        norm_sk = calibrate_to_half(p_sk, t_skyra) if p_skyra is not None else 0.0
        if skyra_verdict == "Fake" and norm_sk < 0.50:
            norm_sk = 0.5001

    cascade_score = round(float(max(norm_s1, norm_sk)), 6)
    cascade_pred = 1 if cascade_score >= 0.50 else 0
    if cascade_pred == 1:
        decided_by = "Stage2_Skyra_Rescue" if norm_s1 < 0.50 else "Stage1_GenD"
    else:
        decided_by = "Stage2_Skyra_Confirmed_Real"

    return {
        "cascade_score": cascade_score,
        "cascade_pred": cascade_pred,
        "decided_by": decided_by,
        "norm_stage1": round(float(norm_s1), 6),
        "norm_skyra": round(float(norm_sk), 6),
    }


def _extract_record_fields(rec: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize flat or nested checkpoint record into canonical fields."""
    scores = rec.get("scores", {}) or {}
    p_pe = rec.get("p_pe", scores.get("GenD (PE-L)"))
    p_clip = rec.get("p_clip", scores.get("GenD (CLIP-L)"))
    p_ens = rec.get("p_ensemble", scores.get("GenD (Ensemble)"))
    if p_ens is None and (p_pe is not None or p_clip is not None):
        p_ens = compute_stage1_score(p_pe, p_clip, mode="ensemble")

    p_skyra = rec.get("p_skyra")
    if p_skyra is None:
        for k, v in scores.items():
            if "skyra" in k.lower():
                p_skyra = v
                break

    if "has_face" in rec:
        has_face = bool(rec["has_face"])
    elif "faces_detected" in rec:
        has_face = int(rec["faces_detected"]) > 0
    else:
        has_face = (p_pe is not None and float(p_pe) > 0.0) or (p_clip is not None and float(p_clip) > 0.0)

    return {
        "sample_id": rec.get("sample_id", ""),
        "tier": rec.get("tier", "Unknown"),
        "source_dataset": rec.get("source_dataset", "Unknown"),
        "method": rec.get("method", "Unknown"),
        "super_category": rec.get("super_category", "Fake" if rec.get("is_fake") else "Real"),
        "is_fake": bool(rec.get("is_fake", False)),
        "has_face": has_face,
        "p_pe": float(p_pe) if p_pe is not None else 0.0,
        "p_clip": float(p_clip) if p_clip is not None else 0.0,
        "p_ensemble": float(p_ens) if p_ens is not None else 0.0,
        "p_skyra": float(p_skyra) if p_skyra is not None else None,
        "skyra_verdict": rec.get("skyra_verdict"),
        "skyra_artifacts": rec.get("skyra_artifacts", rec.get("artifacts", [])) or [],
    }


def _compute_core_metrics(
    y_true: List[int],
    y_scores: List[float],
    threshold: float,
) -> Dict[str, Any]:
    """Return strict BalAcc, RawAcc, AUROC + TPR/TNR/counts (no MCC)."""
    m = compute_forensic_metrics(y_true, y_scores, threshold=threshold)
    cm = m["confusion_matrix"]
    tn, fp = cm[0][0], cm[0][1]
    fn, tp = cm[1][0], cm[1][1]
    tpr = tp / max(1, tp + fn)
    tnr = tn / max(1, tn + fp)
    return {
        "threshold": round(float(threshold), 4),
        "bal_acc": m["balanced_accuracy"],
        "raw_acc": m["accuracy"],
        "roc_auc": m["roc_auc"],
        "tpr": round(float(tpr), 4),
        "tnr": round(float(tnr), 4),
        "tp": int(tp),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "n_samples": len(y_true),
    }


def _score_cascade_variant(
    norm_records: List[Dict[str, Any]],
    variant_mode: str,
    config: HybridCascadeConfig,
) -> List[Dict[str, Any]]:
    """Apply cascade decision rule for a given Stage-1 mode ('clip' or 'ensemble')."""
    var_cfg = HybridCascadeConfig(
        t_pe=config.t_pe,
        t_clip=config.t_clip,
        t_ensemble=config.t_ensemble,
        t_skyra=config.t_skyra,
        routing_mode=variant_mode,
        always_escalate_no_face=config.always_escalate_no_face,
    )
    t_s1 = var_cfg.get_stage1_threshold(variant_mode)
    out: List[Dict[str, Any]] = []
    for nr in norm_records:
        p_s1 = compute_stage1_score(nr["p_pe"], nr["p_clip"], mode=variant_mode)
        esc, reason = should_escalate_to_stage2(nr["p_pe"], nr["p_clip"], nr["has_face"], var_cfg)
        comb = combine_cascade_prediction(
            p_stage1=p_s1,
            t_stage1=t_s1,
            has_face=nr["has_face"],
            escalated=esc,
            p_skyra=nr["p_skyra"],
            skyra_verdict=nr["skyra_verdict"],
            t_skyra=config.t_skyra,
            skyra_artifacts=nr.get("skyra_artifacts"),
        )
        out.append({
            **nr,
            "escalated": esc,
            "escalation_reason": reason,
            **comb,
        })
    return out


def evaluate_cascade_variants(
    records: List[Dict[str, Any]],
    config: Optional[HybridCascadeConfig] = None,
) -> Dict[str, Any]:
    """
    Evaluate standalone Stage-1 models vs. 2-Stage Hybrid Cascades on merged records.
    Strictly computes BalAcc, RawAcc, and AUROC (zero MCC).
    """
    cfg = config or HybridCascadeConfig()
    norm = [_extract_record_fields(r) for r in records]
    y_all = [1 if r["is_fake"] else 0 for r in norm]

    cas_clip = _score_cascade_variant(norm, "clip", cfg)
    cas_ens = _score_cascade_variant(norm, "ensemble", cfg)
    cas_active = _score_cascade_variant(norm, cfg.routing_mode, cfg)

    model_specs: List[Tuple[str, List[float], float]] = [
        ("GenD (PE-L) @ 0.50", [r["p_pe"] for r in norm], 0.50),
        (f"GenD (PE-L) @ {cfg.t_pe:.3f}", [r["p_pe"] for r in norm], cfg.t_pe),
        ("GenD (CLIP-L) @ 0.50", [r["p_clip"] for r in norm], 0.50),
        (f"GenD (CLIP-L) @ {cfg.t_clip:.3f}", [r["p_clip"] for r in norm], cfg.t_clip),
        ("GenD (Ensemble) @ 0.50", [r["p_ensemble"] for r in norm], 0.50),
        (f"GenD (Ensemble) @ {cfg.t_ensemble:.3f}", [r["p_ensemble"] for r in norm], cfg.t_ensemble),
        ("2-Stage Cascade (CLIP -> Skyra)", [r["cascade_score"] for r in cas_clip], 0.50),
        ("2-Stage Cascade (Ensemble -> Skyra)", [r["cascade_score"] for r in cas_ens], 0.50),
    ]
    if cfg.routing_mode not in {"clip", "ensemble"}:
        model_specs.append((f"2-Stage Cascade ({cfg.routing_mode.upper()} -> Skyra)", [r["cascade_score"] for r in cas_active], 0.50))

    overall: Dict[str, Dict[str, Any]] = {}
    for label, sc, th in model_specs:
        overall[label] = _compute_core_metrics(y_all, sc, th)

    # Operational escalation summary for the active routing mode
    n_tot = len(cas_active)
    n_esc = sum(1 for r in cas_active if r["escalated"])
    n_s1_exit = n_tot - n_esc
    n_no_face_esc = sum(1 for r in cas_active if r["escalation_reason"] == "no_face_detected")
    n_skyra_rescued = sum(1 for r in cas_active if r["is_fake"] and r["decided_by"] == "Stage2_Skyra_Rescue")
    n_skyra_fp = sum(1 for r in cas_active if (not r["is_fake"]) and r["decided_by"] == "Stage2_Skyra_Rescue")
    n_skyra_avail = sum(1 for r in cas_active if r["escalated"] and r["p_skyra"] is not None)

    escalation_stats = {
        "routing_mode": cfg.routing_mode,
        "total_videos": n_tot,
        "stage1_exited_count": n_s1_exit,
        "stage2_escalated_count": n_esc,
        "stage2_evaluated_count": n_skyra_avail,
        "escalation_rate": round(n_esc / max(1, n_tot), 4),
        "gpu_compute_saved_pct": round(100.0 * n_s1_exit / max(1, n_tot), 2),
        "no_face_escalated_count": n_no_face_esc,
        "skyra_rescued_fakes_count": n_skyra_rescued,
        "skyra_added_fps_count": n_skyra_fp,
    }

    # Named comparison extractors for breakdowns
    ens_label = f"GenD (Ensemble) @ {cfg.t_ensemble:.3f}"
    clip_label = f"GenD (CLIP-L) @ {cfg.t_clip:.3f}"
    cas_ens_label = "2-Stage Cascade (Ensemble -> Skyra)"
    cas_clip_label = "2-Stage Cascade (CLIP -> Skyra)"

    # Build aligned score vectors by sample index
    idx_scores: Dict[str, Tuple[List[float], float]] = {
        "GenD (PE-L)": ([r["p_pe"] for r in norm], cfg.t_pe),
        "GenD (CLIP-L)": ([r["p_clip"] for r in norm], cfg.t_clip),
        "GenD (Ensemble)": ([r["p_ensemble"] for r in norm], cfg.t_ensemble),
        "2-Stage Cascade (CLIP)": ([r["cascade_score"] for r in cas_clip], 0.50),
        "2-Stage Cascade (Ensemble)": ([r["cascade_score"] for r in cas_ens], 0.50),
    }

    # Global Real pools for fake-only tiers / methods
    all_real_indices = [i for i, r in enumerate(norm) if not r["is_fake"]]
    celeb_real_indices = [i for i, r in enumerate(norm) if (not r["is_fake"]) and r["tier"] in {"Tier1_CelebDFv2", "Tier2_CelebDFpp"}]
    modern_real_indices = [i for i, r in enumerate(norm) if (not r["is_fake"]) and r["tier"] in {"Tier3A_CivicBench", "Tier4_WildYT"}]

    def _subset_eval(indices: List[int]) -> Dict[str, Dict[str, Any]]:
        ys = [y_all[i] for i in indices]
        res: Dict[str, Dict[str, Any]] = {}
        for mname, (vec, th) in idx_scores.items():
            res[mname] = _compute_core_metrics(ys, [vec[i] for i in indices], th)
        return res

    # Per-Tier breakdown
    tiers_present = sorted({r["tier"] for r in norm})
    per_tier: Dict[str, Any] = {}
    for tier in tiers_present:
        t_idx = [i for i, r in enumerate(norm) if r["tier"] == tier]
        t_fake_idx = [i for i in t_idx if norm[i]["is_fake"]]
        t_real_idx = [i for i in t_idx if not norm[i]["is_fake"]]
        real_ctrl = "In-Tier Reals"
        eval_idx = t_idx

        if not t_real_idx and t_fake_idx:
            if tier == "Tier2_CelebDFpp" and celeb_real_indices:
                eval_idx = t_fake_idx + celeb_real_indices
                real_ctrl = "Tier1 Celeb-DF Real Pool"
            elif tier in {"Tier3B_AIGVDBench", "Tier3_AIGVDBench"} and modern_real_indices:
                eval_idx = t_fake_idx + modern_real_indices
                real_ctrl = "Tier3A+Tier4 Real Pool"
            elif all_real_indices:
                eval_idx = t_fake_idx + all_real_indices
                real_ctrl = "Global Real Pool"

        per_tier[tier] = {
            "n_fake": len(t_fake_idx),
            "n_real_eval": len(eval_idx) - len(t_fake_idx),
            "real_control": real_ctrl,
            "models": _subset_eval(eval_idx),
        }

    # Per-Super-Category breakdown (vs appropriate real pool)
    sc_present = sorted({r["super_category"] for r in norm if r["is_fake"]})
    per_super_category: Dict[str, Any] = {}
    for sc in sc_present:
        f_idx = [i for i, r in enumerate(norm) if r["is_fake"] and r["super_category"] == sc]
        if sc in {"FS", "FR", "TF"} and celeb_real_indices:
            r_idx = celeb_real_indices
            ctrl = "Celeb-DF Real Pool"
        elif sc in {"T2V_Open", "T2V_Commercial", "Wild_YT"} and modern_real_indices:
            r_idx = modern_real_indices
            ctrl = "CivicBench+WildYT Real Pool"
        else:
            r_idx = all_real_indices
            ctrl = "Global Real Pool"
        per_super_category[sc] = {
            "n_fake": len(f_idx),
            "n_real_eval": len(r_idx),
            "real_control": ctrl,
            "models": _subset_eval(f_idx + r_idx),
        }

    # Per-Real-Subset specificity (% correctly predicted Real)
    real_subsets = sorted({r["method"] for r in norm if not r["is_fake"]})
    per_real_subset: Dict[str, Dict[str, Any]] = {}
    for rm in real_subsets:
        r_idx = [i for i, r in enumerate(norm) if (not r["is_fake"]) and r["method"] == rm]
        spec_map: Dict[str, float] = {}
        for mname, (vec, th) in idx_scores.items():
            preds = [1 if vec[i] >= th else 0 for i in r_idx]
            spec_map[mname] = round(float(np.mean([1 - p for p in preds])), 4) if preds else 0.0
        per_real_subset[rm] = {
            "n_real": len(r_idx),
            "specificity": spec_map,
        }

    # Per-Method breakdown vs matched real pool
    fake_methods = sorted({r["method"] for r in norm if r["is_fake"]})
    per_method: Dict[str, Any] = {}
    for meth in fake_methods:
        f_idx = [i for i, r in enumerate(norm) if r["is_fake"] and r["method"] == meth]
        sc_lbl = norm[f_idx[0]]["super_category"]
        tier_lbl = norm[f_idx[0]]["tier"]
        if tier_lbl in {"Tier1_CelebDFv2", "Tier2_CelebDFpp"} and celeb_real_indices:
            r_idx = celeb_real_indices
        elif tier_lbl in {"Tier3A_CivicBench", "Tier3B_AIGVDBench", "Tier4_WildYT"} and modern_real_indices:
            r_idx = modern_real_indices
        else:
            r_idx = all_real_indices

        m_eval = _subset_eval(f_idx + r_idx)
        m_ens = m_eval["GenD (Ensemble)"]
        m_cas = m_eval["2-Stage Cascade (Ensemble)"]
        per_method[meth] = {
            "tier": tier_lbl,
            "super_category": sc_lbl,
            "n_fake": len(f_idx),
            "n_real_eval": len(r_idx),
            "models": m_eval,
            "delta_bal_acc": round(m_cas["bal_acc"] - m_ens["bal_acc"], 4),
            "delta_auroc": round(m_cas["roc_auc"] - m_ens["roc_auc"], 4),
        }

    return {
        "config": {
            "t_pe": cfg.t_pe,
            "t_clip": cfg.t_clip,
            "t_ensemble": cfg.t_ensemble,
            "t_skyra": cfg.t_skyra,
            "routing_mode": cfg.routing_mode,
            "always_escalate_no_face": cfg.always_escalate_no_face,
        },
        "escalation_stats": escalation_stats,
        "overall": overall,
        "per_tier": per_tier,
        "per_super_category": per_super_category,
        "per_real_subset": per_real_subset,
        "per_method": per_method,
        "headline_keys": {
            "ensemble": ens_label,
            "clip": clip_label,
            "cascade_ensemble": cas_ens_label,
            "cascade_clip": cas_clip_label,
        },
    }
