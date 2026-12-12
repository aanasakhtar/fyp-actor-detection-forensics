"""
Train & Evaluate Priority 2 (Compression-Robust Residual Probe) & Priority 3 (Temporal
Consistency Head) on frozen GenD Stage-1 embeddings, reusing cached Stage-2 Skyra-RL verdicts.

Strictly reports BalAcc, RawAcc, and AUROC (zero MCC) across Overall, Per-Tier,
Per-Super-Category, Per-Real-Subset, and all 36 Fake Methods on held-out test_features.pt.
"""

import os
import sys
import csv
import json
import time
import random
import argparse
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

src_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src"))
if src_dir not in sys.path:
    sys.path.insert(0, src_dir)

from pipeline.evaluation.forensic_metrics import compute_forensic_metrics
from pipeline.forensics.hybrid_cascade import (
    HybridCascadeConfig,
    combine_cascade_prediction,
    evaluate_cascade_variants,
)
from pipeline.forensics.stage1_heads import (
    NUM_TEMPORAL_CUES,
    CompressionRobustProbe,
    TemporalConsistencyHead,
    compute_temporal_cues,
    compute_masked_emb_deltas_torch,
    prob_to_logit,
    twin_view_consistency_loss,
    find_optimal_youden_threshold,
    find_domain_balanced_youden_threshold,
    save_head_checkpoint,
)
from pipeline.utils.logging import get_logger

logger = get_logger("train_and_eval_adapted_stage1")


def _seed_everything(seed: int) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _load_stage2_cache(path: str) -> Dict[str, Dict[str, Any]]:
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
                if not sid:
                    continue
                cur = records.get(sid)
                # Prefer explicit verdict over Error
                if cur is None or (cur.get("skyra_verdict") == "Error" and rec.get("skyra_verdict") != "Error"):
                    records[sid] = rec
            except Exception:
                continue
    return records


def _load_baseline_stage1(path: str) -> Dict[str, Dict[str, Any]]:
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


def _build_cues_and_priors(feats: Dict[str, Any], degraded: bool = False) -> Tuple[Any, Any]:
    """Build [N, T, 11] temporal cues and [N, T, 2] prior logits from stacked feature dict."""
    import torch

    pe_e = feats["deg_pe_embs" if degraded else "pe_embs"].float().numpy()
    cl_e = feats["deg_clip_embs" if degraded else "clip_embs"].float().numpy()
    pe_p = feats["deg_pe_probs" if degraded else "pe_probs"].float().numpy()
    cl_p = feats["deg_clip_probs" if degraded else "clip_probs"].float().numpy()
    bb = feats["bboxes"].float().numpy()
    ts = feats["timestamps"].float().numpy()
    qw = feats["quality_weights"].float().numpy()
    vm = feats["valid_mask"].bool().numpy()

    n, t_len, _ = pe_e.shape
    cues_arr = np.zeros((n, t_len, NUM_TEMPORAL_CUES), dtype=np.float32)
    for i in range(n):
        c_i, _, _ = compute_temporal_cues(
            pe_embs=pe_e[i],
            clip_embs=cl_e[i],
            pe_probs=pe_p[i],
            clip_probs=cl_p[i],
            bboxes=bb[i],
            timestamps=ts[i],
            quality_weights=qw[i],
            valid_mask=vm[i],
        )
        cues_arr[i] = c_i

    l_pe = prob_to_logit(pe_p)
    l_cl = prob_to_logit(cl_p)
    priors = np.stack([l_pe, l_cl], axis=-1).astype(np.float32)
    priors *= vm[..., None].astype(np.float32)
    return torch.from_numpy(cues_arr), torch.from_numpy(priors)


def _forward_head_batch(
    model_name: str,
    model: Any,
    pe_e: Any,
    cl_e: Any,
    priors: Any,
    cues: Any,
    qw: Any,
    vm: Any,
) -> Any:
    """Dispatch forward pass cleanly for PE-only probe, Dual probe, or Temporal GRU head."""
    import torch

    if model_name == "P2_Probe_PE":
        return model(pe_e.float(), priors[:, :, :1], qw, vm)
    if model_name == "P2_Probe_Dual":
        dual_e = torch.cat([pe_e.float(), cl_e.float()], dim=-1)
        return model(dual_e, priors, qw, vm)
    if model_name == "P3_Temporal_PE":
        pe_f = pe_e.float()
        deltas = compute_masked_emb_deltas_torch(pe_f, vm)
        cues_pe = cues.clone()
        # Zero out CLIP-specific temporal cue channels [clip_delta_norm=1, clip_cos=3, logit_clip=5, clip_prob_diff=7]
        cues_pe[:, :, [1, 3, 5, 7]] = 0.0
        return model(pe_f, deltas, cues_pe, priors[:, :, :1], qw, vm)
    if model_name == "P3_Temporal_Dual":
        dual_e = torch.cat([pe_e.float(), cl_e.float()], dim=-1)
        deltas = compute_masked_emb_deltas_torch(dual_e, vm)
        return model(dual_e, deltas, cues, priors, qw, vm)
    raise ValueError(f"Unknown model name: {model_name}")


def _build_balanced_sample_weights(
    feats: Dict[str, Any],
    train_indices: List[int],
) -> List[float]:
    """
    Balance training draws 50/50 Real vs Fake:
      - Fake (0.50 total): equal share across Fake super-categories (FS, FR, TF, T2V_Open)
      - Real (0.50 total): explicit domain shares (Celeb-real 0.50, CivicBench-Real 0.35,
        YouTube-real 0.15) dynamically normalized across present Real domains so celebrity
        interviews are never starved by broadcast/YouTube clips.
    """
    strata: List[str] = []
    counts: Dict[str, int] = {}
    is_fake_list = feats["is_fake"].tolist()
    for idx in train_indices:
        if is_fake_list[idx]:
            st = f"FAKE::{feats['super_category'][idx]}"
        else:
            meth = str(feats["method"][idx]).strip()
            st = f"REAL::{meth}"
        strata.append(st)
        counts[st] = counts.get(st, 0) + 1

    fake_strata = sorted({s for s in strata if s.startswith("FAKE::")})
    real_strata = sorted({s for s in strata if s.startswith("REAL::")})

    def _real_prior(st_name: str) -> float:
        low = st_name.lower()
        if "celeb-real" in low or "celebreal" in low:
            return 0.50
        if "civic" in low:
            return 0.35
        if "youtube" in low:
            return 0.15
        return 0.25

    real_share_raw = {rs: _real_prior(rs) for rs in real_strata}
    real_share_sum = max(1e-8, sum(real_share_raw.values()))
    real_share = {rs: v / real_share_sum for rs, v in real_share_raw.items()}

    n_fake_strata = max(1, len(fake_strata))
    weights: List[float] = []
    for st in strata:
        if st.startswith("FAKE::"):
            weights.append(0.5 / (n_fake_strata * counts[st]))
        else:
            weights.append((0.5 * real_share[st]) / counts[st])
    return weights


def _predict_dataset_probs(
    model_name: str,
    model: Any,
    feats: Dict[str, Any],
    cues: Any,
    priors: Any,
    indices: List[int],
    batch_size: int,
    device: str,
    degraded: bool = False,
) -> np.ndarray:
    import torch

    model.eval()
    pe_key = "deg_pe_embs" if degraded else "pe_embs"
    cl_key = "deg_clip_embs" if degraded else "clip_embs"

    out_probs = np.zeros((len(indices),), dtype=np.float32)
    with torch.no_grad():
        for start in range(0, len(indices), batch_size):
            b_idx = indices[start:start + batch_size]
            idx_t = torch.tensor(b_idx, dtype=torch.long)
            pe_e = feats[pe_key][idx_t].to(device)
            cl_e = feats[cl_key][idx_t].to(device)
            pr_b = priors[idx_t].to(device)
            cu_b = cues[idx_t].to(device)
            qw_b = feats["quality_weights"][idx_t].to(device)
            vm_b = feats["valid_mask"][idx_t].to(device)
            has_f = feats["has_face"][idx_t].numpy()

            logits = _forward_head_batch(model_name, model, pe_e, cl_e, pr_b, cu_b, qw_b, vm_b)
            probs = torch.sigmoid(logits).detach().cpu().numpy()
            probs = np.where(has_f, probs, 0.0)
            out_probs[start:start + len(b_idx)] = probs
    return out_probs


def train_stage1_heads(
    train_feats: Dict[str, Any],
    output_dir: str,
    epochs: int = 35,
    batch_size: int = 64,
    lr: float = 5e-4,
    weight_decay: float = 1e-2,
    lambda_cons: float = 0.5,
    seed: int = 42,
    device: Optional[str] = None,
) -> Dict[str, Dict[str, Any]]:
    """
    Train P2_Probe_PE, P2_Probe_Dual, and P3_Temporal_Dual on split=='train'
    with Twin-View Consistency, select best epoch + freeze threshold T* on split=='val'.
    """
    import torch
    from torch.utils.data import WeightedRandomSampler

    _seed_everything(seed)
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    has_deg = bool(train_feats.get("with_degraded_view", False))
    has_face_arr = train_feats["has_face"].bool().numpy()
    splits = train_feats["split"]
    n_tot = len(splits)

    train_idx = [i for i in range(n_tot) if splits[i] == "train" and has_face_arr[i]]
    val_idx = [i for i in range(n_tot) if splits[i] == "val" and has_face_arr[i]]
    if not train_idx:
        raise ValueError("No valid face-detected samples in split=='train'.")
    if not val_idx:
        # Deterministic 15% fallback if manifest had no val tag
        rng = np.random.default_rng(seed)
        perm = rng.permutation(train_idx).tolist()
        n_v = max(2, int(round(0.15 * len(perm))))
        val_idx, train_idx = perm[:n_v], perm[n_v:]

    print(
        f"\n[STAGE-1 ADAPTATION TRAINING] Device={device} | Train faces={len(train_idx)} | "
        f"Val faces={len(val_idx)} | Twin-Degraded={has_deg} | Epochs={epochs}"
    )

    cues_clean, priors_clean = _build_cues_and_priors(train_feats, degraded=False)
    if has_deg:
        cues_deg, priors_deg = _build_cues_and_priors(train_feats, degraded=True)
    else:
        cues_deg, priors_deg = cues_clean, priors_clean

    d_pe = int(train_feats["d_pe"])
    d_clip = int(train_feats.get("d_clip", 0))
    has_clip = d_clip > 0
    d_dual = d_pe + d_clip

    specs = [
        ("P2_Probe_PE", "p2_probe_pe.pt", CompressionRobustProbe(input_dim=d_pe, num_prior_logits=1, hidden_dim=256, dropout=0.30), {"arch": "CompressionRobustProbe", "input_dim": d_pe, "num_prior_logits": 1, "hidden_dim": 256, "dropout": 0.30}),
        ("P3_Temporal_PE", "p3_temporal_pe.pt", TemporalConsistencyHead(emb_dim=d_pe, cue_dim=NUM_TEMPORAL_CUES, num_prior_logits=1, d_model=256, dropout=0.25), {"arch": "TemporalConsistencyHead", "emb_dim": d_pe, "cue_dim": NUM_TEMPORAL_CUES, "num_prior_logits": 1, "d_model": 256, "dropout": 0.25}),
    ]
    if has_clip:
        specs.extend([
            ("P2_Probe_Dual", "p2_probe_dual.pt", CompressionRobustProbe(input_dim=d_dual, num_prior_logits=2, hidden_dim=256, dropout=0.30), {"arch": "CompressionRobustProbe", "input_dim": d_dual, "num_prior_logits": 2, "hidden_dim": 256, "dropout": 0.30}),
            ("P3_Temporal_Dual", "p3_temporal_dual.pt", TemporalConsistencyHead(emb_dim=d_dual, cue_dim=NUM_TEMPORAL_CUES, num_prior_logits=2, d_model=256, dropout=0.25), {"arch": "TemporalConsistencyHead", "emb_dim": d_dual, "cue_dim": NUM_TEMPORAL_CUES, "num_prior_logits": 2, "d_model": 256, "dropout": 0.25}),
        ])

    val_y = [1 if bool(train_feats["is_fake"][i].item()) else 0 for i in val_idx]
    val_groups = [
        str(train_feats["super_category"][i]) if bool(train_feats["is_fake"][i].item()) else str(train_feats["method"][i])
        for i in val_idx
    ]
    sample_weights = _build_balanced_sample_weights(train_feats, train_idx)
    y_train_all = train_feats["is_fake"].float()

    trained_artifacts: Dict[str, Dict[str, Any]] = {}
    os.makedirs(output_dir, exist_ok=True)

    for model_name, ckpt_filename, model, meta_base in specs:
        model = model.to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))

        best_score = -1.0
        best_state: Optional[Dict[str, Any]] = None
        best_val_summary: Dict[str, Any] = {}

        t0 = time.time()
        for ep in range(1, max(1, epochs) + 1):
            model.train()
            sampler = WeightedRandomSampler(
                weights=sample_weights,
                num_samples=len(train_idx),
                replacement=True,
                generator=torch.Generator().manual_seed(seed + ep),
            )
            order = [train_idx[pos] for pos in list(sampler)]

            ep_loss = 0.0
            n_batches = 0
            for start in range(0, len(order), batch_size):
                b_idx = order[start:start + batch_size]
                idx_t = torch.tensor(b_idx, dtype=torch.long)

                pe_c = train_feats["pe_embs"][idx_t].to(device)
                cl_c = train_feats["clip_embs"][idx_t].to(device)
                pr_c = priors_clean[idx_t].to(device)
                cu_c = cues_clean[idx_t].to(device)
                qw_b = train_feats["quality_weights"][idx_t].to(device)
                vm_b = train_feats["valid_mask"][idx_t].to(device)
                tgt = y_train_all[idx_t].to(device)

                if has_deg:
                    pe_d = train_feats["deg_pe_embs"][idx_t].to(device)
                    cl_d = train_feats["deg_clip_embs"][idx_t].to(device)
                    pr_d = priors_deg[idx_t].to(device)
                    cu_d = cues_deg[idx_t].to(device)
                else:
                    pe_d, cl_d, pr_d, cu_d = pe_c, cl_c, pr_c, cu_c

                optimizer.zero_grad(set_to_none=True)
                log_c = _forward_head_batch(model_name, model, pe_c, cl_c, pr_c, cu_c, qw_b, vm_b)
                log_d = _forward_head_batch(model_name, model, pe_d, cl_d, pr_d, cu_d, qw_b, vm_b)
                loss = twin_view_consistency_loss(log_c, log_d, tgt, lambda_cons=lambda_cons if has_deg else 0.0)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

                ep_loss += float(loss.item())
                n_batches += 1
            scheduler.step()

            # Evaluate strictly on held-out Validation split (clean + degraded)
            vp_clean = _predict_dataset_probs(
                model_name, model, train_feats, cues_clean, priors_clean, val_idx, batch_size, device, degraded=False
            )
            mc = compute_forensic_metrics(val_y, vp_clean.tolist(), threshold=0.50)
            if has_deg:
                vp_deg = _predict_dataset_probs(
                    model_name, model, train_feats, cues_deg, priors_deg, val_idx, batch_size, device, degraded=True
                )
                md = compute_forensic_metrics(val_y, vp_deg.tolist(), threshold=0.50)
                sel_auc = 0.5 * (mc["roc_auc"] + md["roc_auc"])
                val_y_comb = val_y + val_y
                val_p_comb = vp_clean.tolist() + vp_deg.tolist()
                val_g_comb = val_groups + val_groups
            else:
                md = mc
                sel_auc = mc["roc_auc"]
                val_y_comb = val_y
                val_p_comb = vp_clean.tolist()
                val_g_comb = val_groups

            if sel_auc > best_score:
                best_score = sel_auc
                best_t, t_stats = find_domain_balanced_youden_threshold(val_y_comb, val_p_comb, val_g_comb)
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                best_val_summary = {
                    "epoch": ep,
                    "val_clean_auroc": float(mc["roc_auc"]),
                    "val_deg_auroc": float(md["roc_auc"]),
                    "val_sel_auroc": round(float(sel_auc), 4),
                    "frozen_threshold": float(best_t),
                    "val_bal_acc_at_t": float(t_stats["bal_acc"]),
                    "val_raw_acc_at_t": float(t_stats["raw_acc"]),
                }

        if best_state is not None:
            model.load_state_dict(best_state)
        meta_out = {**meta_base, "model_name": model_name, **best_val_summary}
        ckpt_path = os.path.join(output_dir, ckpt_filename)
        save_head_checkpoint(ckpt_path, model, meta_out)
        trained_artifacts[model_name] = {
            "model": model,
            "checkpoint": ckpt_path,
            **best_val_summary,
        }
        dt = time.time() - t0
        print(
            f"  [{model_name:16s}] Best Ep={best_val_summary['epoch']:2d} | "
            f"Val AUC(clean/deg)={best_val_summary['val_clean_auroc']:.4f}/{best_val_summary['val_deg_auroc']:.4f} | "
            f"Frozen T*={best_val_summary['frozen_threshold']:.4f} | "
            f"Val BalAcc={best_val_summary['val_bal_acc_at_t']*100:.2f}% | {dt:.1f}s"
        )

    return trained_artifacts


def _metrics(y_true: List[int], y_scores: List[float], threshold: float) -> Dict[str, Any]:
    m = compute_forensic_metrics(y_true, y_scores, threshold=threshold)
    cm = m["confusion_matrix"]
    tn, fp = cm[0][0], cm[0][1]
    fn, tp = cm[1][0], cm[1][1]
    return {
        "threshold": round(float(threshold), 4),
        "bal_acc": m["balanced_accuracy"],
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


def evaluate_adapted_models(
    test_feats: Dict[str, Any],
    trained_artifacts: Dict[str, Dict[str, Any]],
    stage2_cache: Dict[str, Dict[str, Any]],
    baseline_s1_cache: Optional[Dict[str, Dict[str, Any]]] = None,
    output_dir: str = "",
    batch_size: int = 64,
    device: str = "cpu",
) -> Dict[str, Any]:
    """
    Evaluate all Stage-1 models (standalone AND in 2-Stage Hybrid Cascade with cached Skyra-RL)
    on the canonical held-out test set. Strictly reports BalAcc, RawAcc, AUROC (no MCC).
    """
    n = len(test_feats["sample_id"])
    all_idx = list(range(n))
    cues_test, priors_test = _build_cues_and_priors(test_feats, degraded=False)

    # 1. Obtain Stage-1 standalone probability vectors & frozen thresholds
    stage1_probs: Dict[str, np.ndarray] = {}
    stage1_thresh: Dict[str, float] = {}

    has_face_arr = test_feats["has_face"].bool().numpy()
    has_clip = int(test_feats.get("d_clip", 0)) > 0
    pe_p = test_feats["pe_probs"].float().numpy()
    cl_p = test_feats["clip_probs"].float().numpy()
    qw = test_feats["quality_weights"].float().numpy()
    vm = test_feats["valid_mask"].bool().numpy()

    base_pe = np.zeros((n,), dtype=np.float32)
    for i in range(n):
        if has_face_arr[i] and vm[i].any():
            w = qw[i, vm[i]]
            w = w / np.maximum(1e-6, w.sum())
            base_pe[i] = float(np.sum(w * pe_p[i, vm[i]]))

    if baseline_s1_cache and len(baseline_s1_cache) == n:
        base_ens = np.zeros((n,), dtype=np.float32)
        for i, sid in enumerate(test_feats["sample_id"]):
            rec = baseline_s1_cache.get(sid)
            if rec and rec.get("has_face", False):
                sc = rec.get("scores", {})
                base_ens[i] = float(sc.get("GenD (Ensemble)", 0.0))
        stage1_probs["Baseline GenD (Ens)"] = base_ens
        stage1_thresh["Baseline GenD (Ens)"] = 0.885
    elif has_clip:
        ens = np.zeros((n,), dtype=np.float32)
        for i in range(n):
            if has_face_arr[i] and vm[i].any():
                w = qw[i, vm[i]]
                w = w / np.maximum(1e-6, w.sum())
                ens[i] = float(np.sum(w * 0.5 * (pe_p[i, vm[i]] + cl_p[i, vm[i]])))
        stage1_probs["Baseline GenD (Ens)"] = ens
        stage1_thresh["Baseline GenD (Ens)"] = 0.885
    else:
        stage1_probs["Baseline GenD (PE-L)"] = base_pe
        stage1_thresh["Baseline GenD (PE-L)"] = 0.903

    for model_name, art in trained_artifacts.items():
        probs = _predict_dataset_probs(
            model_name, art["model"], test_feats, cues_test, priors_test, all_idx, batch_size, device, degraded=False
        )
        stage1_probs[model_name] = probs
        stage1_thresh[model_name] = float(art["frozen_threshold"])

    # 2. Build Cascade predictions reusing cached Skyra-RL Stage-2 outputs
    meta_rows: List[Dict[str, Any]] = []
    for i in range(n):
        sid = test_feats["sample_id"][i]
        s2 = stage2_cache.get(sid)
        meta_rows.append({
            "sample_id": sid,
            "tier": test_feats["tier"][i],
            "method": test_feats["method"][i],
            "super_category": test_feats["super_category"][i],
            "is_fake": bool(test_feats["is_fake"][i].item()),
            "has_face": bool(has_face_arr[i]),
            "p_skyra": s2.get("p_skyra") if s2 else None,
            "skyra_verdict": s2.get("skyra_verdict") if s2 else None,
            "skyra_artifacts": s2.get("skyra_artifacts", s2.get("artifacts", [])) if s2 else [],
        })

    model_scores: Dict[str, Tuple[List[float], float]] = {}
    escalation_summary: Dict[str, Dict[str, Any]] = {}

    for m_name, p_arr in stage1_probs.items():
        t_s1 = stage1_thresh[m_name]
        model_scores[f"Stage1 :: {m_name}"] = (p_arr.tolist(), t_s1)

        cas_scores: List[float] = []
        n_exit = 0
        n_esc = 0
        n_rescued = 0
        n_fp_s2 = 0
        n_uncached_esc = 0
        n_uncached_esc_fake = 0

        for i, row in enumerate(meta_rows):
            hf = row["has_face"]
            ps1 = float(p_arr[i]) if hf else 0.0
            esc = (not hf) or (ps1 < t_s1)
            if esc:
                n_esc += 1
                if row["p_skyra"] is None and row["skyra_verdict"] is None:
                    n_uncached_esc += 1
                    if row["is_fake"]:
                        n_uncached_esc_fake += 1
            else:
                n_exit += 1

            comb = combine_cascade_prediction(
                p_stage1=ps1,
                t_stage1=t_s1,
                has_face=hf,
                escalated=esc,
                p_skyra=row["p_skyra"],
                skyra_verdict=row["skyra_verdict"],
                t_skyra=0.50,
                skyra_artifacts=row["skyra_artifacts"],
            )
            cas_scores.append(comb["cascade_score"])
            if row["is_fake"] and comb["decided_by"] == "Stage2_Skyra_Rescue":
                n_rescued += 1
            elif (not row["is_fake"]) and comb["decided_by"] == "Stage2_Skyra_Rescue":
                n_fp_s2 += 1

        cas_key = f"Cascade :: {m_name} -> Skyra"
        model_scores[cas_key] = (cas_scores, 0.50)
        escalation_summary[cas_key] = {
            "stage1_threshold": t_s1,
            "stage1_exited": n_exit,
            "stage2_escalated": n_esc,
            "gpu_compute_saved_pct": round(100.0 * n_exit / max(1, n), 2),
            "skyra_rescued_fakes": n_rescued,
            "skyra_added_fps": n_fp_s2,
            "uncached_newly_escalated": n_uncached_esc,
            "uncached_newly_escalated_fake": n_uncached_esc_fake,
        }

    # Exact baseline Zip 2 check via evaluate_cascade_variants if baseline_s1_cache provided
    if baseline_s1_cache:
        merged_recs = []
        for row in meta_rows:
            s1r = baseline_s1_cache.get(row["sample_id"], {})
            merged_recs.append({
                **row,
                "scores": s1r.get("scores", {"GenD (PE-L)": 0.0, "GenD (CLIP-L)": 0.0}),
                "has_face": s1r.get("has_face", row["has_face"]),
            })
        exact_base = evaluate_cascade_variants(merged_recs, HybridCascadeConfig())
    else:
        exact_base = {}

    y_all = [1 if r["is_fake"] else 0 for r in meta_rows]
    overall = {name: _metrics(y_all, sc, th) for name, (sc, th) in model_scores.items()}

    # Global Real pools matching benchmark_hybrid_cascade.py convention
    all_reals = [i for i, r in enumerate(meta_rows) if not r["is_fake"]]
    celeb_reals = [i for i, r in enumerate(meta_rows) if (not r["is_fake"]) and r["tier"] in {"Tier1_CelebDFv2", "Tier2_CelebDFpp"}]
    modern_reals = [i for i, r in enumerate(meta_rows) if (not r["is_fake"]) and r["tier"] in {"Tier3A_CivicBench", "Tier4_WildYT"}]

    def _eval_subset(indices: List[int]) -> Dict[str, Dict[str, Any]]:
        ys = [y_all[j] for j in indices]
        return {name: _metrics(ys, [sc[j] for j in indices], th) for name, (sc, th) in model_scores.items()}

    per_tier: Dict[str, Any] = {}
    for tier in sorted({r["tier"] for r in meta_rows}):
        fakes = [i for i, r in enumerate(meta_rows) if r["tier"] == tier and r["is_fake"]]
        reals = [i for i, r in enumerate(meta_rows) if r["tier"] == tier and not r["is_fake"]]
        if not reals:
            reals = modern_reals if tier in {"Tier3B_AIGVDBench", "Tier3A_CivicBench"} else (celeb_reals or all_reals)
        per_tier[tier] = {
            "n_fake": len(fakes),
            "n_real_eval": len(reals),
            "models": _eval_subset(fakes + reals),
        }

    per_super_category: Dict[str, Any] = {}
    for sc in sorted({r["super_category"] for r in meta_rows if r["is_fake"]}):
        fakes = [i for i, r in enumerate(meta_rows) if r["super_category"] == sc and r["is_fake"]]
        reals = modern_reals if sc in {"T2V_Open", "T2V_Commercial", "Wild_YT"} else celeb_reals
        if not reals:
            reals = all_reals
        per_super_category[sc] = {
            "n_fake": len(fakes),
            "n_real_eval": len(reals),
            "models": _eval_subset(fakes + reals),
        }

    per_real_subset: Dict[str, Any] = {}
    for sub in sorted({r["method"] for r in meta_rows if not r["is_fake"]}):
        idxs = [i for i, r in enumerate(meta_rows) if (not r["is_fake"]) and r["method"] == sub]
        spec = {}
        for name, (sc_vec, th) in model_scores.items():
            tn = sum(1 for j in idxs if sc_vec[j] < th)
            spec[name] = round(tn / max(1, len(idxs)), 4)
        per_real_subset[sub] = {"n_real": len(idxs), "specificity": spec}

    per_method: List[Dict[str, Any]] = []
    for meth in sorted({r["method"] for r in meta_rows if r["is_fake"]}):
        fakes = [i for i, r in enumerate(meta_rows) if r["is_fake"] and r["method"] == meth]
        tier = meta_rows[fakes[0]]["tier"]
        sc_cat = meta_rows[fakes[0]]["super_category"]
        reals = modern_reals if tier in {"Tier3A_CivicBench", "Tier3B_AIGVDBench", "Tier4_WildYT"} else celeb_reals
        if not reals:
            reals = all_reals
        res_m = _eval_subset(fakes + reals)
        row_out = {
            "method": meth,
            "tier": tier,
            "super_category": sc_cat,
            "n_fake": len(fakes),
            "n_real_eval": len(reals),
        }
        for key, tag in [
            ("Cascade :: Baseline GenD (Ens) -> Skyra", "base_cas"),
            ("Cascade :: Baseline GenD (PE-L) -> Skyra", "base_cas"),
            ("Cascade :: P2_Probe_PE -> Skyra", "p2_pe_cas"),
            ("Cascade :: P2_Probe_Dual -> Skyra", "p2_dual_cas"),
            ("Cascade :: P3_Temporal_PE -> Skyra", "p3_pe_cas"),
            ("Cascade :: P3_Temporal_Dual -> Skyra", "p3_cas"),
            ("Stage1 :: Baseline GenD (Ens)", "base_s1"),
            ("Stage1 :: Baseline GenD (PE-L)", "base_s1"),
            ("Stage1 :: P2_Probe_PE", "p2_pe_s1"),
            ("Stage1 :: P2_Probe_Dual", "p2_dual_s1"),
            ("Stage1 :: P3_Temporal_PE", "p3_pe_s1"),
            ("Stage1 :: P3_Temporal_Dual", "p3_s1"),
        ]:
            if key in res_m:
                row_out[f"{tag}_bal_acc"] = res_m[key]["bal_acc"]
                row_out[f"{tag}_raw_acc"] = res_m[key]["raw_acc"]
                row_out[f"{tag}_auroc"] = res_m[key]["roc_auc"]
                row_out[f"{tag}_tpr"] = res_m[key]["tpr"]
        per_method.append(row_out)

    results = {
        "overall": overall,
        "escalation_summary": escalation_summary,
        "per_tier": per_tier,
        "per_super_category": per_super_category,
        "per_real_subset": per_real_subset,
        "per_method": per_method,
        "baseline_zip2_reference": exact_base.get("overall", {}),
    }

    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        for head_key, out_name in [
            ("P3_Temporal_PE", "stage1_predictions_p3_pe.jsonl"),
            ("P2_Probe_PE", "stage1_predictions_p2_pe.jsonl"),
        ]:
            if head_key in stage1_probs:
                p_vec = stage1_probs[head_key]
                t_val = stage1_thresh[head_key]
                pred_p = os.path.join(output_dir, out_name)
                with open(pred_p, "w", encoding="utf-8") as pf:
                    for idx, row in enumerate(meta_rows):
                        ps1 = float(p_vec[idx]) if row["has_face"] else 0.0
                        pf.write(json.dumps({
                            "sample_id": row["sample_id"],
                            "tier": row["tier"],
                            "method": row["method"],
                            "super_category": row["super_category"],
                            "is_fake": row["is_fake"],
                            "has_face": row["has_face"],
                            "p_stage1": round(ps1, 6),
                            "t_stage1": round(float(t_val), 5),
                            "escalate_to_stage2": bool((not row["has_face"]) or (ps1 < t_val)),
                            "p_base_pe": round(float(base_pe[idx]), 6),
                        }) + "\n")

        with open(os.path.join(output_dir, "adapted_cascade_results.json"), "w", encoding="utf-8") as jf:
            json.dump(results, jf, indent=2)
        if per_method:
            csv_path = os.path.join(output_dir, "adapted_per_method_metrics.csv")
            keys = sorted({k for r in per_method for k in r.keys()})
            with open(csv_path, "w", newline="", encoding="utf-8") as cf:
                w = csv.DictWriter(cf, fieldnames=keys)
                w.writeheader()
                w.writerows(per_method)
        _save_dashboard_png(results, os.path.join(output_dir, "adapted_comparison_dashboard.png"))

    return results


def _save_dashboard_png(results: Dict[str, Any], out_png: str) -> None:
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

    cas_keys = [
        ("Cascade :: Baseline GenD (Ens) -> Skyra", "Baseline Ens->Skyra", "#64748b"),
        ("Cascade :: Baseline GenD (PE-L) -> Skyra", "Baseline PE->Skyra", "#64748b"),
        ("Cascade :: P2_Probe_PE -> Skyra", "P2 Probe(PE)->Skyra", "#0284c7"),
        ("Cascade :: P2_Probe_Dual -> Skyra", "P2 Probe(Dual)->Skyra", "#2563eb"),
        ("Cascade :: P3_Temporal_PE -> Skyra", "P3 Temp(PE)->Skyra", "#059669"),
        ("Cascade :: P3_Temporal_Dual -> Skyra", "P3 Temp(Dual)->Skyra", "#16a34a"),
    ]
    present = [(k, lbl, col) for k, lbl, col in cas_keys if k in ov]
    if not present:
        return

    fig, axes = plt.subplots(2, 2, figsize=(16, 11))
    fig.suptitle("Priority 2 + Priority 3 Adapted Stage-1 vs Baseline Cascade (BalAcc / RawAcc / AUROC)", fontsize=14, fontweight="bold")

    # Panel 1: Overall comparison
    ax = axes[0, 0]
    metrics = ["bal_acc", "raw_acc", "roc_auc"]
    x = np.arange(len(metrics))
    width = 0.8 / max(1, len(present))
    for i, (k, lbl, col) in enumerate(present):
        vals = [ov[k][m] * 100.0 if m != "roc_auc" else ov[k][m] * 100.0 for m in metrics]
        ax.bar(x + (i - (len(present) - 1) / 2) * width, vals, width, label=lbl, color=col)
    ax.set_xticks(x)
    ax.set_xticklabels(["BalAcc (%)", "RawAcc (%)", "AUROC x100"])
    ax.set_ylim(50, 100)
    ax.set_title("Overall Performance (N=2,078)")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)

    # Panel 2: Per-Tier BalAcc
    ax = axes[0, 1]
    tiers = sorted(pt.keys())
    xt = np.arange(len(tiers))
    for i, (k, lbl, col) in enumerate(present):
        vals = [pt[t]["models"][k]["bal_acc"] * 100.0 for t in tiers]
        ax.bar(xt + (i - (len(present) - 1) / 2) * width, vals, width, label=lbl, color=col)
    ax.set_xticks(xt)
    ax.set_xticklabels([t.replace("Tier", "T").replace("_", "\n") for t in tiers], fontsize=8)
    ax.set_ylim(40, 102)
    ax.set_title("Per-Tier Balanced Accuracy (%)")
    ax.grid(axis="y", alpha=0.3)

    # Panel 3: Per-Real-Subset Specificity
    ax = axes[1, 0]
    reals = sorted(prs.keys())
    xr = np.arange(len(reals))
    for i, (k, lbl, col) in enumerate(present):
        vals = [prs[r]["specificity"][k] * 100.0 for r in reals]
        ax.bar(xr + (i - (len(present) - 1) / 2) * width, vals, width, label=lbl, color=col)
    ax.set_xticks(xr)
    ax.set_xticklabels(reals, fontsize=8)
    ax.set_ylim(50, 102)
    ax.set_title("Real-Video Specificity (% Correctly Real)")
    ax.grid(axis="y", alpha=0.3)

    # Panel 4: Hard Tier-2 (FR/TF) & WildYT AUROC
    ax = axes[1, 1]
    focus = [
        "SadTalker", "EchoMimic", "LivePortrait", "DaGAN",
        "FSRT", "MCNET", "LIA", "HyperReenact", "IP_LAP", "WildYT_AI"
    ]
    pm_map = {r["method"]: r for r in pm}
    shown = [m for m in focus if m in pm_map]
    xm = np.arange(len(shown))
    for i, (tag, lbl, col) in enumerate([
        ("base_cas_auroc", "Baseline Ens->Skyra", "#64748b"),
        ("p2_pe_cas_auroc", "P2 Probe(PE)->Skyra", "#0284c7"),
        ("p3_pe_cas_auroc", "P3 Temp(PE)->Skyra", "#059669"),
        ("p3_cas_auroc", "P3 Temp(Dual)->Skyra", "#16a34a"),
    ]):
        if shown and tag in pm_map[shown[0]]:
            vals = [pm_map[m][tag] for m in shown]
            ax.bar(xm + (i - 1.5) * 0.20, vals, 0.20, label=lbl, color=col)
    ax.set_xticks(xm)
    ax.set_xticklabels(shown, rotation=30, ha="right", fontsize=8)
    ax.set_ylim(0.35, 1.02)
    ax.set_title("Hard Tier-2 FR/TF & WildYT AUROC")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_png, dpi=160)
    plt.close(fig)


def print_summary_tables(results: Dict[str, Any]) -> None:
    ov = results["overall"]
    print("\n" + "=" * 100)
    print("  OVERALL EVALUATION: STANDALONE STAGE-1 VS 2-STAGE CASCADE (STRICTLY BalAcc / RawAcc / AUROC)")
    print("=" * 100)
    print(f"{'Model / Cascade':42s} | {'T*':6s} | {'BalAcc':7s} | {'RawAcc':7s} | {'AUROC':7s} | {'TPR':7s} | {'TNR':7s}")
    print("-" * 100)
    for name, m in ov.items():
        print(
            f"{name[:42]:42s} | {m['threshold']:6.4f} | {m['bal_acc']*100:6.2f}% | "
            f"{m['raw_acc']*100:6.2f}% | {m['roc_auc']:7.4f} | {m['tpr']*100:6.2f}% | {m['tnr']*100:6.2f}%"
        )

    print("\n" + "=" * 100)
    print("  PER-TIER 2-STAGE CASCADE BREAKDOWN (BalAcc / RawAcc / AUROC)")
    print("=" * 100)
    cas_cols = [
        ("Cascade :: Baseline GenD (Ens) -> Skyra", "Base"),
        ("Cascade :: Baseline GenD (PE-L) -> Skyra", "Base_PE"),
        ("Cascade :: P2_Probe_PE -> Skyra", "P2_PE"),
        ("Cascade :: P2_Probe_Dual -> Skyra", "P2_Dual"),
        ("Cascade :: P3_Temporal_PE -> Skyra", "P3_PE"),
        ("Cascade :: P3_Temporal_Dual -> Skyra", "P3_Dual"),
    ]
    for tier, td in results["per_tier"].items():
        parts = []
        for k, short in cas_cols:
            if k in td["models"]:
                mm = td["models"][k]
                parts.append(f"{short}: {mm['bal_acc']*100:5.2f}/{mm['raw_acc']*100:5.2f}/{mm['roc_auc']:.4f}")
        print(f"  {tier:18s} (F={td['n_fake']:3d}, R={td['n_real_eval']:3d}) | " + " | ".join(parts))

    print("\n" + "=" * 100)
    print("  REAL-VIDEO SPECIFICITY (% CORRECTLY REAL)")
    print("=" * 100)
    for sub, sd in results["per_real_subset"].items():
        parts = [f"{short}: {sd['specificity'][k]*100:5.1f}%" for k, short in cas_cols if k in sd["specificity"]]
        print(f"  {sub:18s} (N={sd['n_real']:3d}) | " + " | ".join(parts))

    print("\n" + "=" * 100)
    print("  ESCALATION & CACHE AUDIT")
    print("=" * 100)
    for k, es in results["escalation_summary"].items():
        print(
            f"  {k:40s} | T*={es['stage1_threshold']:.4f} | S1_Exit={es['stage1_exited']:4d} "
            f"({es['gpu_compute_saved_pct']:5.1f}% saved) | S2_Esc={es['stage2_escalated']:4d} | "
            f"Uncached_New_Esc={es['uncached_newly_escalated']} (Fakes={es['uncached_newly_escalated_fake']})"
        )


def main():
    parser = argparse.ArgumentParser(description="Train P2/P3 adapted Stage-1 heads and evaluate 2-stage cascade.")
    parser.add_argument("--train-features", type=str, required=True)
    parser.add_argument("--test-features", type=str, required=True)
    parser.add_argument("--stage2-checkpoint", type=str, default="", help="Optional cached stage2_checkpoint.jsonl.")
    parser.add_argument("--baseline-stage1-checkpoint", type=str, default="", help="Optional Zip 2 stage1_checkpoint.jsonl.")
    parser.add_argument("--output-dir", type=str, default="/kaggle/working/results/adapted_stage1_p2_p3")
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--lambda-cons", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_feats = torch.load(args.train_features, map_location="cpu", weights_only=False)
    test_feats = torch.load(args.test_features, map_location="cpu", weights_only=False)
    stage2_cache = _load_stage2_cache(args.stage2_checkpoint)
    baseline_s1 = _load_baseline_stage1(args.baseline_stage1_checkpoint) if args.baseline_stage1_checkpoint else None

    trained = train_stage1_heads(
        train_feats=train_feats,
        output_dir=args.output_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        lambda_cons=args.lambda_cons,
        seed=args.seed,
        device=device,
    )
    results = evaluate_adapted_models(
        test_feats=test_feats,
        trained_artifacts=trained,
        stage2_cache=stage2_cache,
        baseline_s1_cache=baseline_s1,
        output_dir=args.output_dir,
        batch_size=args.batch_size,
        device=device,
    )
    print_summary_tables(results)
    print(f"\n[+] Saved full adapted P2+P3 evaluation outputs to: {args.output_dir}")


if __name__ == "__main__":
    main()
