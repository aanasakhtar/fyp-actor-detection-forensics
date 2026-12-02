"""
Facial manipulation and deepfake detection evaluation metrics.
"""

import numpy as np
from typing import List, Dict, Any, Tuple, Optional
from sklearn.metrics import (
    roc_curve,
    roc_auc_score,
    average_precision_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    matthews_corrcoef,
    confusion_matrix
)

# Canonical threshold calibration strategies compared across splits
CALIBRATION_STRATEGIES: List[Tuple[str, str, float]] = [
    ("Default (T = 0.50)", "default", 0.50),
    ("Standard Youden's J", "youden", 0.0),
    ("Weighted Youden (w=0.60)", "youden_w60", 0.60),
    ("Prior-Weighted Youden (10:90)", "prior_10_90", 0.10),
    ("Recall >= 90%", "recall_90", 0.90),
    ("Recall >= 92%", "recall_92", 0.92),
    ("Recall >= 95%", "recall_95", 0.95),
    ("Recall >= 98%", "recall_98", 0.98),
    ("Bi-Criterion (Rec>=90%, Spec>=75%)", "target_90_75", 0.90),
]

def compute_forensic_metrics(
    y_true: List[int], 
    y_scores: List[float], 
    threshold: float = 0.50
) -> Dict[str, Any]:
    """
    Calculate ROC-AUC, PR-AUC, Accuracy, Precision, Recall, F1, MCC, and Confusion Matrix.
    """
    if len(y_true) == 0 or len(set(y_true)) < 2:
        return {
            "roc_auc": 0.0,
            "pr_auc": 0.0,
            "accuracy": 0.0,
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
            "mcc": 0.0,
            "confusion_matrix": [[0, 0], [0, 0]],
            "sample_count": len(y_true)
        }
        
    y_arr = np.array(y_true)
    score_arr = np.array(y_scores)
    y_pred = (score_arr >= threshold).astype(int)
    
    auc = float(roc_auc_score(y_arr, score_arr))
    pr_auc = float(average_precision_score(y_arr, score_arr))
    acc = float(accuracy_score(y_arr, y_pred))
    prec = float(precision_score(y_arr, y_pred, zero_division=0))
    rec = float(recall_score(y_arr, y_pred, zero_division=0))
    f1 = float(f1_score(y_arr, y_pred, zero_division=0))
    mcc = float(matthews_corrcoef(y_arr, y_pred))
    cm = confusion_matrix(y_arr, y_pred).tolist()
    
    return {
        "roc_auc": round(auc, 4),
        "pr_auc": round(pr_auc, 4),
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "mcc": round(mcc, 4),
        "confusion_matrix": cm,
        "sample_count": len(y_true)
    }



def find_threshold_by_strategy(
    y_true: List[int],
    scores: List[float],
    strategy: str,
    target_recall: float = 0.98,
    beta: float = 2.0,
    rw_pos_prior: float = 0.10,
) -> Tuple[float, str]:
    """
    Learn decision threshold strictly on a Calibration/Train split.

    Supported strategies:
      - 'default': Fixed 0.50 cutoff
      - 'youden': Standard Youden's J (TPR - FPR)
      - 'youden_w60': Weighted Youden (0.60 * TPR - 0.40 * FPR)
      - 'prior_10_90': Prior-Weighted Youden ((0.10 * TPR) - (0.90 * FPR))
      - 'recall_90' / 'recall_92' / 'recall_95' / 'recall_98': Min FPR with TPR >= target
      - 'target_90_75' / 'bi_criterion': Recall >= 90% and Specificity >= 75% (FPR <= 25%)
      - 'f2': Max F2 score
      - 'raw_acc': Max raw accuracy
    """
    if strategy == "default":
        return 0.50, "Fixed 0.50 Cutoff"

    if len(set(y_true)) < 2:
        return 0.50, "Default (Single Class)"

    fpr, tpr, thresholds = roc_curve(y_true, scores)
    y_arr = np.asarray(y_true, dtype=int)
    sc_arr = np.asarray(scores, dtype=float)
    finite_mask = np.isfinite(thresholds)

    if strategy.startswith("recall_"):
        if strategy == "recall_90":
            t_target = 0.90
        elif strategy == "recall_92":
            t_target = 0.92
        elif strategy == "recall_95":
            t_target = 0.95
        elif strategy == "recall_98":
            t_target = 0.98
        else:
            t_target = target_recall
        valid_indices = np.where((tpr >= t_target) & finite_mask)[0]
        if len(valid_indices) > 0:
            best_idx = valid_indices[0]
            opt_t = float(thresholds[best_idx])
            desc = f"Target Recall >= {t_target * 100:.0f}%"
        else:
            valid_f = np.where(finite_mask)[0]
            best_idx = valid_f[int(np.argmax(tpr[valid_f] - fpr[valid_f]))]
            opt_t = float(thresholds[best_idx])
            desc = "Fallback Youden"

    elif strategy in {"prior_10_90", "youden_10_90", "prior_weighted"}:
        # Maximize (0.10 * TPR) - (0.90 * FPR) over finite thresholds
        w_pos = rw_pos_prior
        w_neg = 1.0 - rw_pos_prior
        valid_f = np.where(finite_mask)[0]
        if len(valid_f) > 0:
            utility = (w_pos * tpr[valid_f]) - (w_neg * fpr[valid_f])
            best_idx = valid_f[int(np.argmax(utility))]
            opt_t = float(thresholds[best_idx])
        else:
            opt_t = 0.50
        desc = f"Prior-Weighted Youden ({int(round(w_pos * 100))}:{int(round(w_neg * 100))})"

    elif strategy in {"target_90_75", "bi_criterion", "neyman_pearson"}:
        valid_indices = np.where((tpr >= 0.90) & (fpr <= 0.25) & finite_mask)[0]
        if len(valid_indices) > 0:
            best_idx = valid_indices[int(np.argmax(tpr[valid_indices] - fpr[valid_indices]))]
            opt_t = float(thresholds[best_idx])
            desc = "Bi-Criterion (Rec>=90%, Spec>=75%)"
        else:
            valid_f = np.where(finite_mask)[0]
            dists = np.sqrt((fpr[valid_f] - 0.15) ** 2 + (tpr[valid_f] - 0.92) ** 2)
            best_idx = valid_f[int(np.argmin(dists))]
            opt_t = float(thresholds[best_idx])
            desc = "Bi-Criterion (Pareto Target)"

    elif strategy in {"youden_w60", "weighted_youden"}:
        w = 0.60
        valid_f = np.where(finite_mask)[0]
        j_w = w * tpr[valid_f] - (1.0 - w) * fpr[valid_f]
        best_idx = valid_f[int(np.argmax(j_w))]
        opt_t = float(thresholds[best_idx])
        desc = "Weighted Youden (w=0.60)"

    elif strategy in {"f2", "f_beta"}:
        b2 = beta ** 2
        best_f, best_t = -1.0, 0.50
        cand_thresh = [float(t) for t in thresholds if np.isfinite(t) and 0.05 <= t <= 0.98]
        for t in (cand_thresh or [0.50]):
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
        desc = f"Max F_{beta:.0f} (Recall-Weighted)"

    elif strategy in {"raw_acc", "accuracy"}:
        best_acc, best_t = -1.0, 0.50
        cand_thresh = [float(t) for t in thresholds if np.isfinite(t) and 0.05 <= t <= 0.98]
        for t in (cand_thresh or [0.50]):
            acc = float(np.mean((sc_arr >= t).astype(int) == y_arr))
            if acc > best_acc:
                best_acc, best_t = acc, t
        opt_t = float(best_t)
        desc = "Max Raw Accuracy"

    else:  # standard youden
        valid_f = np.where(finite_mask)[0]
        j_scores = tpr[valid_f] - fpr[valid_f]
        best_idx = valid_f[int(np.argmax(j_scores))]
        opt_t = float(thresholds[best_idx])
        desc = "Standard Youden's J"

    return round(max(0.05, min(0.995, opt_t)), 4), desc


def compute_dual_view_metrics(
    y_true: List[int],
    y_scores: List[float],
    threshold: float = 0.50,
    rw_pos_prior: float = 0.10,
) -> Dict[str, Any]:
    """
    Compute BOTH:
      1. Prior-Invariant / Raw Benchmark Metrics:
         ROC-AUC, Balanced Accuracy, TPR (Recall), TNR (Specificity), FPR (Real),
         Raw Precision, Raw F1, Raw MCC, Raw PR-AUC, Raw Accuracy.
      2. Real-World Prior-Adjusted Metrics (e.g., 10% Fake / 90% Real):
         Sample-weighted RW_Precision, RW_F1, RW_MCC, RW_PR-AUC using:
           w_pos = rw_pos_prior / test_pos_prior
           w_neg = (1 - rw_pos_prior) / test_neg_prior
    """
    m_dict = compute_forensic_metrics(y_true, y_scores, threshold=threshold)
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

    if len(y_true) == 0 or len(set(y_true)) < 2:
        m_dict.update({
            "test_pos_prior": 0.0,
            "test_neg_prior": 0.0,
            "rw_pos_prior": round(float(rw_pos_prior), 4),
            "w_pos": 0.0,
            "w_neg": 0.0,
            "rw_precision": 0.0,
            "rw_f1": 0.0,
            "rw_mcc": 0.0,
            "rw_pr_auc": 0.0,
        })
        return m_dict

    y_arr = np.asarray(y_true, dtype=int)
    score_arr = np.asarray(y_scores, dtype=float)
    y_pred = (score_arr >= threshold).astype(int)

    test_pos_prior = float(np.mean(y_arr == 1))
    test_neg_prior = float(np.mean(y_arr == 0))
    w_pos = rw_pos_prior / test_pos_prior
    w_neg = (1.0 - rw_pos_prior) / test_neg_prior
    sample_weights = np.where(y_arr == 1, w_pos, w_neg)

    rw_precision = float(precision_score(y_arr, y_pred, sample_weight=sample_weights, zero_division=0))
    rw_f1 = float(f1_score(y_arr, y_pred, sample_weight=sample_weights, zero_division=0))
    rw_mcc = float(matthews_corrcoef(y_arr, y_pred, sample_weight=sample_weights))
    rw_pr_auc = float(average_precision_score(y_arr, score_arr, sample_weight=sample_weights))

    m_dict.update({
        "test_pos_prior": round(test_pos_prior, 4),
        "test_neg_prior": round(test_neg_prior, 4),
        "rw_pos_prior": round(float(rw_pos_prior), 4),
        "w_pos": round(float(w_pos), 4),
        "w_neg": round(float(w_neg), 4),
        "rw_precision": round(rw_precision, 4),
        "rw_f1": round(rw_f1, 4),
        "rw_mcc": round(rw_mcc, 4),
        "rw_pr_auc": round(rw_pr_auc, 4),
    })
    return m_dict


def evaluate_locked_strategies(
    calib_y: List[int],
    calib_scores_by_model: Dict[str, List[float]],
    eval_y: List[int],
    eval_scores_by_model: Dict[str, List[float]],
    rw_pos_prior: float = 0.10,
    strategies: Optional[List[Tuple[str, str, float]]] = None,
    locked_thresholds: Optional[Dict[str, Dict[str, float]]] = None,
) -> Tuple[Dict[str, List[Dict[str, Any]]], Dict[str, Dict[str, float]]]:
    """
    Learn T* strictly on (calib_y, calib_scores_by_model) (or use pre-locked thresholds),
    and evaluate both Raw Benchmark metrics and Real-World Prior-Adjusted metrics on eval split.
    """
    strats = strategies or CALIBRATION_STRATEGIES
    learned: Dict[str, Dict[str, float]] = {}
    results: Dict[str, List[Dict[str, Any]]] = {}

    for m, ev_scores in eval_scores_by_model.items():
        results[m] = []
        learned[m] = {}
        cal_scores = calib_scores_by_model.get(m, [])

        for label, strat_key, param in strats:
            if locked_thresholds and m in locked_thresholds and strat_key in locked_thresholds[m]:
                t_star = float(locked_thresholds[m][strat_key])
            elif strat_key == "default":
                t_star = 0.50
            else:
                t_star, _ = find_threshold_by_strategy(
                    calib_y, cal_scores, strategy=strat_key, target_recall=param, rw_pos_prior=rw_pos_prior
                )
            learned[m][strat_key] = t_star
            metrics = compute_dual_view_metrics(eval_y, ev_scores, threshold=t_star, rw_pos_prior=rw_pos_prior)
            results[m].append({
                "model": m,
                "strategy_label": label,
                "strategy_key": strat_key,
                "threshold": t_star,
                **metrics,
            })

    return results, learned


def print_dual_view_tables(
    split_title: str,
    comparison_by_model: Dict[str, List[Dict[str, Any]]],
    rw_pos_prior: float = 0.10,
) -> None:
    """Print clean ASCII comparison tables showing Raw Benchmark & Real-World (10:90) metrics side-by-side."""
    rw_pct = f"{int(round(rw_pos_prior * 100))}:{int(round((1.0 - rw_pos_prior) * 100))}"
    sep = "=" * 155
    dash = "-" * 155
    for m, rows in comparison_by_model.items():
        n_eval = rows[0]["sample_count"] if rows else 0
        pos_p = rows[0]["test_pos_prior"] * 100.0 if rows else 0.0
        neg_p = rows[0]["test_neg_prior"] * 100.0 if rows else 0.0
        print("\n" + sep)
        print(
            f"  {split_title} | MODEL: {m.upper()} | N={n_eval} "
            f"(Raw Split: {pos_p:.1f}% Fake / {neg_p:.1f}% Real -> Reweighted {rw_pct} Fake:Real)"
        )
        print(sep)
        print(
            f"{'Strategy':35s} | {'T*':6s} | {'AUC':6s} | {'BalAcc':7s} | {'TPR':7s} | {'TNR':7s} | {'FPR':7s} | "
            f"{'RawPrec':7s} | {'RawF1':6s} || {'RW_Prec':7s} | {'RW_F1':6s} | {'RW_MCC':7s} | {'RW_PRAUC':8s}"
        )
        print(dash)
        for r in rows:
            print(
                f"{r['strategy_label'][:35]:35s} | "
                f"{r['threshold']:6.3f} | "
                f"{r['roc_auc']:6.4f} | "
                f"{r['balanced_accuracy']*100:6.2f}% | "
                f"{r['recall']*100:6.2f}% | "
                f"{r['specificity']*100:6.2f}% | "
                f"{r['fpr_on_real']*100:6.2f}% | "
                f"{r['precision']*100:6.2f}% | "
                f"{r['f1']:6.4f} || "
                f"{r['rw_precision']*100:6.2f}% | "
                f"{r['rw_f1']:6.4f} | "
                f"{r['rw_mcc']:+7.4f} | "
                f"{r['rw_pr_auc']:8.4f}"
            )
        print(sep)
