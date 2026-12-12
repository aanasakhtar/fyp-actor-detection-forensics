"""
Priority 2 & Priority 3 Adapted Stage-1 Forensic Heads over Frozen GenD Embeddings:

  - Priority 2 (`CompressionRobustProbe`):
      Quality-aware attention-pooled residual MLP on frozen GenD embeddings trained
      with Twin-View Consistency loss (clean + video-consistent degraded twins) so
      real social-media compression no longer triggers false positives.

  - Priority 3 (`TemporalConsistencyHead`):
      Bidirectional 2-layer GRU + dual quality-aware attention/max pooling over
      consecutive GenD frame embeddings, frame-to-frame embedding deltas (e_t - e_{t-1}),
      and 11 temporal consistency cues (delta norms, cosine distance, probability jitter,
      bbox motion, delta-t, quality) with a learned residual skip from base logits.
"""

from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from pipeline.evaluation.forensic_metrics import compute_forensic_metrics

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:
    torch = None
    nn = object
    F = None


NUM_TEMPORAL_CUES = 11


def prob_to_logit(p: np.ndarray, eps: float = 1e-4) -> np.ndarray:
    """Convert probabilities in [0, 1] safely into log-odds logits."""
    arr = np.asarray(p, dtype=np.float32)
    clipped = np.clip(arr, eps, 1.0 - eps)
    return np.log(clipped / (1.0 - clipped)).astype(np.float32)


def compute_temporal_cues(
    pe_embs: np.ndarray,
    clip_embs: np.ndarray,
    pe_probs: np.ndarray,
    clip_probs: np.ndarray,
    bboxes: np.ndarray,
    timestamps: np.ndarray,
    quality_weights: np.ndarray,
    valid_mask: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute frame-to-frame embedding deltas and 11 scalar temporal consistency cues.

    Returns:
      cues:        [T, 11] float32
      pe_deltas:   [T, D_pe] float32  (L2-normalized embedding change from prev valid frame)
      clip_deltas: [T, D_clip] float32
    """
    T = int(pe_embs.shape[0])
    d_pe = int(pe_embs.shape[1]) if pe_embs.ndim == 2 else 0
    d_clip = int(clip_embs.shape[1]) if clip_embs.ndim == 2 else 0

    cues = np.zeros((T, NUM_TEMPORAL_CUES), dtype=np.float32)
    pe_deltas = np.zeros((T, d_pe), dtype=np.float32)
    clip_deltas = np.zeros((T, d_clip), dtype=np.float32)

    if T == 0:
        return cues, pe_deltas, clip_deltas

    pe_f = np.asarray(pe_embs, dtype=np.float32)
    clip_f = np.asarray(clip_embs, dtype=np.float32)
    pe_norms = np.linalg.norm(pe_f, axis=-1, keepdims=True)
    clip_norms = np.linalg.norm(clip_f, axis=-1, keepdims=True)
    pe_unit = np.where(pe_norms > 1e-6, pe_f / np.maximum(pe_norms, 1e-6), 0.0)
    clip_unit = np.where(clip_norms > 1e-6, clip_f / np.maximum(clip_norms, 1e-6), 0.0)

    l_pe = prob_to_logit(pe_probs)
    l_clip = prob_to_logit(clip_probs)
    bb = np.asarray(bboxes, dtype=np.float32)
    ts = np.asarray(timestamps, dtype=np.float32)
    qw = np.asarray(quality_weights, dtype=np.float32)
    mask = np.asarray(valid_mask, dtype=bool)

    prev_valid: Optional[int] = None
    for t in range(T):
        if not mask[t]:
            continue
        cues[t, 4] = float(l_pe[t])
        cues[t, 5] = float(l_clip[t])
        cues[t, 10] = float(qw[t])

        if prev_valid is not None:
            if d_pe > 0:
                dp = pe_unit[t] - pe_unit[prev_valid]
                pe_deltas[t] = dp
                cues[t, 0] = float(np.linalg.norm(dp))
                cues[t, 2] = float(1.0 - np.clip(np.dot(pe_unit[t], pe_unit[prev_valid]), -1.0, 1.0))
            if d_clip > 0:
                dc = clip_unit[t] - clip_unit[prev_valid]
                clip_deltas[t] = dc
                cues[t, 1] = float(np.linalg.norm(dc))
                cues[t, 3] = float(1.0 - np.clip(np.dot(clip_unit[t], clip_unit[prev_valid]), -1.0, 1.0))

            cues[t, 6] = float(abs(float(pe_probs[t]) - float(pe_probs[prev_valid])))
            cues[t, 7] = float(abs(float(clip_probs[t]) - float(clip_probs[prev_valid])))
            if bb.shape[0] == T and bb.shape[1] >= 4:
                cues[t, 8] = float(np.linalg.norm(bb[t, :4] - bb[prev_valid, :4]))
            dt = max(0.0, float(ts[t]) - float(ts[prev_valid])) if ts.shape[0] == T else 0.0
            cues[t, 9] = float(min(dt, 2.0) / 2.0)

        prev_valid = t

    return cues, pe_deltas.astype(np.float32), clip_deltas.astype(np.float32)


def _quality_masked_attention_weights(
    attn_logits: Any,
    quality_weights: Any,
    valid_mask: Any,
) -> Tuple[Any, Any]:
    """Compute valid-frame masked softmax weights modulated by SCRFD quality scores."""
    has_any = valid_mask.any(dim=1)  # [B]
    q_log = torch.log(torch.clamp(quality_weights.float(), min=1e-3, max=1.0))
    logits = attn_logits.float() + q_log
    # Avoid NaN for all-False rows by filling -1e4 on masked positions
    logits = logits.masked_fill(~valid_mask, -1e4)
    weights = torch.softmax(logits, dim=1)
    weights = weights * valid_mask.float()
    denom = weights.sum(dim=1, keepdim=True).clamp(min=1e-6)
    weights = weights / denom
    return weights, has_any


if torch is not None:

    def compute_masked_emb_deltas_torch(embs: Any, valid_mask: Any) -> Any:
        """
        Vectorized computation of L2-normalized embedding deltas relative to each sample's
        previous valid frame along T. Matches `compute_temporal_cues` frame deltas cleanly.
        """
        x = F.normalize(embs.float(), p=2, dim=-1, eps=1e-6)
        bsz, seq_len, dim = x.shape
        deltas = torch.zeros_like(x)
        if seq_len <= 1:
            return deltas

        # Track previous valid embedding sequentially over short T (~16)
        prev = torch.zeros((bsz, dim), dtype=x.dtype, device=x.device)
        has_prev = torch.zeros((bsz,), dtype=torch.bool, device=x.device)
        for t in range(seq_len):
            m_t = valid_mask[:, t]
            use_diff = m_t & has_prev
            deltas[:, t] = torch.where(use_diff.unsqueeze(-1), x[:, t] - prev, deltas[:, t])
            prev = torch.where(m_t.unsqueeze(-1), x[:, t], prev)
            has_prev = has_prev | m_t
        return deltas

    class CompressionRobustProbe(nn.Module):
        """
        Priority 2: Compression-robust residual MLP + quality-aware attention pooling
        over frozen L2-normalized GenD embeddings.
        """

        def __init__(
            self,
            input_dim: int = 2048,
            num_prior_logits: int = 2,
            hidden_dim: int = 256,
            dropout: float = 0.30,
        ):
            super().__init__()
            self.input_dim = int(input_dim)
            self.num_prior_logits = int(num_prior_logits)
            self.hidden_dim = int(hidden_dim)

            self.norm = nn.LayerNorm(self.input_dim)
            self.proj = nn.Sequential(
                nn.Dropout(dropout),
                nn.Linear(self.input_dim, self.hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout * 0.7),
            )
            self.attn_gate = nn.Linear(self.hidden_dim, 1)
            self.classifier = nn.Linear(self.hidden_dim, 1)
            self.prior_skip = nn.Linear(self.num_prior_logits, 1)
            # Warm-start residual skip at equal average of pretrained Stage-1 GenD logits
            nn.init.constant_(self.prior_skip.weight, 1.0 / max(1, self.num_prior_logits))
            nn.init.zeros_(self.prior_skip.bias)

        def forward(
            self,
            embs: Any,
            prior_logits: Any,
            quality_weights: Any,
            valid_mask: Any,
        ) -> Any:
            # L2-normalize backbone embeddings per frame along channel dim
            x = F.normalize(embs.float(), p=2, dim=-1, eps=1e-6)
            h = self.proj(self.norm(x))  # [B, T, H]

            attn_raw = self.attn_gate(h).squeeze(-1)  # [B, T]
            weights, has_any = _quality_masked_attention_weights(attn_raw, quality_weights, valid_mask)

            pooled = torch.sum(weights.unsqueeze(-1) * h, dim=1)  # [B, H]
            q_w = weights.unsqueeze(-1)
            prior_mean = torch.sum(q_w * prior_logits.float(), dim=1)  # [B, K]

            out_logit = (self.classifier(pooled) + self.prior_skip(prior_mean)).squeeze(-1)  # [B]
            no_face_fill = torch.full_like(out_logit, -10.0)
            return torch.where(has_any, out_logit, no_face_fill)


    class TemporalConsistencyHead(nn.Module):
        """
        Priority 3: Bidirectional 2-layer GRU over consecutive frame embeddings,
        embedding deltas (e_t - e_{t-1}), and temporal stability cues, with dual
        quality-aware attention + max pooling and prior-logit residual skip.
        """

        def __init__(
            self,
            emb_dim: int = 2048,
            cue_dim: int = NUM_TEMPORAL_CUES,
            num_prior_logits: int = 2,
            d_model: int = 256,
            dropout: float = 0.25,
        ):
            super().__init__()
            self.emb_dim = int(emb_dim)
            self.cue_dim = int(cue_dim)
            self.num_prior_logits = int(num_prior_logits)
            self.d_model = int(d_model)

            emb_out = 160
            delta_out = 64
            cue_out = max(16, d_model - emb_out - delta_out)
            hidden_in = emb_out + delta_out + cue_out

            self.emb_branch = nn.Sequential(
                nn.LayerNorm(self.emb_dim),
                nn.Dropout(dropout),
                nn.Linear(self.emb_dim, emb_out),
                nn.GELU(),
            )
            self.delta_branch = nn.Sequential(
                nn.LayerNorm(self.emb_dim),
                nn.Dropout(dropout),
                nn.Linear(self.emb_dim, delta_out),
                nn.GELU(),
            )
            self.cue_branch = nn.Sequential(
                nn.LayerNorm(self.cue_dim),
                nn.Linear(self.cue_dim, cue_out),
                nn.GELU(),
            )
            self.in_norm = nn.LayerNorm(hidden_in)
            self.gru = nn.GRU(
                input_size=hidden_in,
                hidden_size=hidden_in // 2,
                num_layers=2,
                batch_first=True,
                bidirectional=True,
                dropout=dropout,
            )
            self.out_norm = nn.LayerNorm(hidden_in)
            self.attn_gate = nn.Linear(hidden_in, 1)
            self.head = nn.Sequential(
                nn.Dropout(dropout),
                nn.Linear(hidden_in * 2, 128),
                nn.GELU(),
                nn.Dropout(dropout * 0.7),
                nn.Linear(128, 1),
            )
            self.prior_skip = nn.Linear(self.num_prior_logits, 1)
            nn.init.constant_(self.prior_skip.weight, 1.0 / max(1, self.num_prior_logits))
            nn.init.zeros_(self.prior_skip.bias)

        def forward(
            self,
            embs: Any,
            emb_deltas: Any,
            cues: Any,
            prior_logits: Any,
            quality_weights: Any,
            valid_mask: Any,
        ) -> Any:
            x_e = F.normalize(embs.float(), p=2, dim=-1, eps=1e-6)
            h_e = self.emb_branch(x_e)
            h_d = self.delta_branch(emb_deltas.float())
            h_c = self.cue_branch(cues.float())

            seq_in = self.in_norm(torch.cat([h_e, h_d, h_c], dim=-1))  # [B, T, D]
            gru_out, _ = self.gru(seq_in)
            seq_feat = self.out_norm(gru_out + seq_in)  # residual temporal state [B, T, D]

            attn_raw = self.attn_gate(seq_feat).squeeze(-1)
            weights, has_any = _quality_masked_attention_weights(attn_raw, quality_weights, valid_mask)

            attn_pool = torch.sum(weights.unsqueeze(-1) * seq_feat, dim=1)  # [B, D]
            masked_for_max = seq_feat.masked_fill(~valid_mask.unsqueeze(-1), -1e4)
            max_pool = torch.max(masked_for_max, dim=1).values
            max_pool = torch.where(has_any.unsqueeze(-1), max_pool, torch.zeros_like(max_pool))

            prior_mean = torch.sum(weights.unsqueeze(-1) * prior_logits.float(), dim=1)
            comb = torch.cat([attn_pool, max_pool], dim=-1)
            out_logit = (self.head(comb) + self.prior_skip(prior_mean)).squeeze(-1)
            no_face_fill = torch.full_like(out_logit, -10.0)
            return torch.where(has_any, out_logit, no_face_fill)


    def twin_view_consistency_loss(
        logits_clean: Any,
        logits_deg: Any,
        targets: Any,
        pos_weight: Optional[Any] = None,
        lambda_cons: float = 0.5,
    ) -> Any:
        """
        Twin-view BCE + Smooth-L1 consistency loss encouraging identical logits on
        clean vs. social-media degraded twins for both Real and Fake videos.
        """
        t_f = targets.float()
        if pos_weight is not None:
            pw = pos_weight.to(logits_clean.device, dtype=logits_clean.dtype)
            bce_clean = F.binary_cross_entropy_with_logits(logits_clean, t_f, pos_weight=pw)
            bce_deg = F.binary_cross_entropy_with_logits(logits_deg, t_f, pos_weight=pw)
        else:
            bce_clean = F.binary_cross_entropy_with_logits(logits_clean, t_f)
            bce_deg = F.binary_cross_entropy_with_logits(logits_deg, t_f)

        cons = F.smooth_l1_loss(logits_clean, logits_deg)
        return 0.5 * (bce_clean + bce_deg) + float(lambda_cons) * cons


    def save_head_checkpoint(
        path: str,
        model: nn.Module,
        metadata: Dict[str, Any],
    ) -> None:
        """Save trained Stage-1 head weights alongside architecture config & frozen threshold."""
        payload = {
            "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "metadata": dict(metadata),
        }
        torch.save(payload, path)


    def load_head_checkpoint(
        path: str,
        device: str = "cpu",
    ) -> Tuple[nn.Module, Dict[str, Any]]:
        """Instantiate either CompressionRobustProbe or TemporalConsistencyHead from checkpoint."""
        payload = torch.load(path, map_location=device, weights_only=False)
        meta = dict(payload.get("metadata", {}))
        arch = meta.get("arch", "")
        if arch == "CompressionRobustProbe":
            model: nn.Module = CompressionRobustProbe(
                input_dim=int(meta["input_dim"]),
                num_prior_logits=int(meta.get("num_prior_logits", 2)),
                hidden_dim=int(meta.get("hidden_dim", 256)),
                dropout=float(meta.get("dropout", 0.30)),
            )
        elif arch == "TemporalConsistencyHead":
            model = TemporalConsistencyHead(
                emb_dim=int(meta["emb_dim"]),
                cue_dim=int(meta.get("cue_dim", NUM_TEMPORAL_CUES)),
                num_prior_logits=int(meta.get("num_prior_logits", 2)),
                d_model=int(meta.get("d_model", 256)),
                dropout=float(meta.get("dropout", 0.25)),
            )
        else:
            raise ValueError(f"Unknown Stage-1 head architecture in checkpoint '{path}': {arch!r}")

        model.load_state_dict(payload["state_dict"])
        model.to(device)
        model.eval()
        return model, meta

else:

    class CompressionRobustProbe:  # type: ignore[no-redef]
        def __init__(self, *args, **kwargs):
            raise ImportError("PyTorch is required for CompressionRobustProbe.")

    class TemporalConsistencyHead:  # type: ignore[no-redef]
        def __init__(self, *args, **kwargs):
            raise ImportError("PyTorch is required for TemporalConsistencyHead.")

    def compute_masked_emb_deltas_torch(*args, **kwargs):  # type: ignore[no-redef]
        raise ImportError("PyTorch is required for compute_masked_emb_deltas_torch.")

    def twin_view_consistency_loss(*args, **kwargs):  # type: ignore[no-redef]
        raise ImportError("PyTorch is required for twin_view_consistency_loss.")

    def save_head_checkpoint(*args, **kwargs):  # type: ignore[no-redef]
        raise ImportError("PyTorch is required for save_head_checkpoint.")

    def load_head_checkpoint(*args, **kwargs):  # type: ignore[no-redef]
        raise ImportError("PyTorch is required for load_head_checkpoint.")


def find_optimal_youden_threshold(
    y_true: List[int],
    y_probs: List[float],
) -> Tuple[float, Dict[str, float]]:
    """
    Sweep unique validation probabilities to maximize Youden's J = TPR + TNR - 1.
    Returns (best_threshold, {"bal_acc", "raw_acc", "roc_auc", "tpr", "tnr"}) — NO MCC.
    """
    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_probs, dtype=float)

    if len(yt) == 0 or len(np.unique(yt)) < 2:
        m = compute_forensic_metrics(y_true, y_probs, threshold=0.50)
        return 0.50, {
            "bal_acc": m["balanced_accuracy"],
            "raw_acc": m["accuracy"],
            "roc_auc": m["roc_auc"],
            "tpr": 0.0,
            "tnr": 0.0,
        }

    uniq = np.sort(np.unique(yp))
    if len(uniq) == 1:
        candidates = uniq
    elif len(uniq) > 256:
        candidates = np.quantile(yp, np.linspace(0.01, 0.99, 256))
    else:
        candidates = 0.5 * (uniq[:-1] + uniq[1:])

    best_j = -2.0
    best_cands: List[float] = []
    pos_mask = yt == 1
    neg_mask = yt == 0

    for cand in candidates:
        t = float(np.clip(cand, 1e-4, 1.0 - 1e-4))
        preds = yp >= t
        tpr = float(np.mean(preds[pos_mask]))
        tnr = float(np.mean(~preds[neg_mask]))
        j = tpr + tnr - 1.0
        if j > best_j + 1e-9:
            best_j = j
            best_cands = [t]
        elif abs(j - best_j) <= 1e-9:
            best_cands.append(t)

    best_t = float(0.5 * (min(best_cands) + max(best_cands))) if best_cands else 0.50

    m = compute_forensic_metrics(yt.tolist(), yp.tolist(), threshold=best_t)
    cm = m["confusion_matrix"]
    tn, fp = cm[0][0], cm[0][1]
    fn, tp = cm[1][0], cm[1][1]
    return round(best_t, 5), {
        "bal_acc": float(m["balanced_accuracy"]),
        "raw_acc": float(m["accuracy"]),
        "roc_auc": float(m["roc_auc"]),
        "tpr": round(float(tp / max(1, tp + fn)), 4),
        "tnr": round(float(tn / max(1, tn + fp)), 4),
    }


def find_domain_balanced_youden_threshold(
    y_true: List[int],
    y_probs: List[float],
    groups: List[str],
) -> Tuple[float, Dict[str, float]]:
    """
    Macro-domain Youden calibration: sweeps validation probability midpoints to maximize
    macro_J = mean(TPR across Fake categories) + mean(TNR across Real domains) - 1.
    Prevents high-count compressed reals (CivicBench-Real) from washing out lower-count
    real domains (Celeb-real / YouTube-real), returning strictly BalAcc/RawAcc/AUROC (no MCC).
    """
    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_probs, dtype=float)
    grp_arr = np.asarray(groups, dtype=object)

    if len(yt) == 0 or len(np.unique(yt)) < 2 or len(grp_arr) != len(yt):
        return find_optimal_youden_threshold(y_true, y_probs)

    pos_groups = sorted({str(g) for g, y in zip(grp_arr, yt) if y == 1})
    neg_groups = sorted({str(g) for g, y in zip(grp_arr, yt) if y == 0})
    pos_masks = [(yt == 1) & (grp_arr == g) for g in pos_groups]
    neg_masks = [(yt == 0) & (grp_arr == g) for g in neg_groups]

    uniq = np.sort(np.unique(yp))
    if len(uniq) == 1:
        candidates = uniq
    elif len(uniq) > 256:
        candidates = np.quantile(yp, np.linspace(0.01, 0.99, 256))
    else:
        candidates = 0.5 * (uniq[:-1] + uniq[1:])

    best_j = -2.0
    best_cands: List[float] = []
    for cand in candidates:
        t = float(np.clip(cand, 1e-4, 1.0 - 1e-4))
        preds = yp >= t
        macro_tpr = float(np.mean([np.mean(preds[m]) for m in pos_masks])) if pos_masks else 0.0
        macro_tnr = float(np.mean([np.mean(~preds[m]) for m in neg_masks])) if neg_masks else 0.0
        j = macro_tpr + macro_tnr - 1.0
        if j > best_j + 1e-9:
            best_j = j
            best_cands = [t]
        elif abs(j - best_j) <= 1e-9:
            best_cands.append(t)

    best_t = float(0.5 * (min(best_cands) + max(best_cands))) if best_cands else 0.50
    preds_best = yp >= best_t
    macro_tpr_b = float(np.mean([np.mean(preds_best[m]) for m in pos_masks])) if pos_masks else 0.0
    macro_tnr_b = float(np.mean([np.mean(~preds_best[m]) for m in neg_masks])) if neg_masks else 0.0

    m = compute_forensic_metrics(yt.tolist(), yp.tolist(), threshold=best_t)
    cm = m["confusion_matrix"]
    tn, fp = cm[0][0], cm[0][1]
    fn, tp = cm[1][0], cm[1][1]
    return round(best_t, 5), {
        "bal_acc": float(m["balanced_accuracy"]),
        "raw_acc": float(m["accuracy"]),
        "roc_auc": float(m["roc_auc"]),
        "tpr": round(float(tp / max(1, tp + fn)), 4),
        "tnr": round(float(tn / max(1, tn + fp)), 4),
        "macro_tpr": round(macro_tpr_b, 4),
        "macro_tnr": round(macro_tnr_b, 4),
    }
