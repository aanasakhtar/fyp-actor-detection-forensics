"""
Unit tests for evaluation metrics (forensic metrics, verification metrics, aggregation).
"""

from pipeline.evaluation.forensic_metrics import compute_forensic_metrics
from pipeline.evaluation.recognition_metrics import compute_verification_metrics
from pipeline.forensics.gend_detector import BaseGenDDetector

def test_forensic_metrics_perfect_classifier():
    y_true = [0, 0, 1, 1]
    y_scores = [0.1, 0.2, 0.8, 0.9]
    metrics = compute_forensic_metrics(y_true, y_scores, threshold=0.5)
    
    assert metrics["accuracy"] == 1.0
    assert metrics["balanced_accuracy"] == 1.0
    assert metrics["roc_auc"] == 1.0
    assert metrics["precision"] == 1.0
    assert metrics["recall"] == 1.0
    assert metrics["f1"] == 1.0
    assert "mcc" not in metrics

def test_score_aggregation():
    scores = [0.1, 0.1, 0.2, 0.2, 0.9]  # 4 real frames, 1 spurious high frame
    trimmed = BaseGenDDetector.aggregate_scores(scores, method="trimmed_mean", trim_ratio=0.20)
    assert trimmed < 0.50

def test_verification_metrics():
    genuine = [0.85, 0.90, 0.95]
    impostor = [0.10, 0.15, 0.20]
    metrics = compute_verification_metrics(genuine, impostor)
    
    assert metrics["roc_auc"] == 1.0
    assert metrics["eer"] == 0.0
    assert metrics["genuine_mean"] > metrics["impostor_mean"]

def test_detection_metrics_and_geometry():
    import numpy as np
    from pipeline.evaluation.detection_metrics import (
        compute_bbox_iou,
        compute_inter_pupillary_distance,
        compute_landmark_geometric_validity
    )
    # IoU
    box1 = np.array([0, 0, 100, 100], dtype=np.float32)
    box2 = np.array([50, 0, 150, 100], dtype=np.float32)
    iou = compute_bbox_iou(box1, box2)
    assert 0.30 < iou < 0.35

    # IPD
    kps = np.array([
        [30.0, 30.0],  # Left eye
        [70.0, 30.0],  # Right eye
        [50.0, 50.0],  # Nose
        [35.0, 75.0],  # Left mouth
        [65.0, 75.0]   # Right mouth
    ], dtype=np.float32)
    ipd = compute_inter_pupillary_distance(kps)
    assert abs(ipd - 40.0) < 1e-4

    # Geometric validity
    valid = compute_landmark_geometric_validity(kps, box1)
    assert valid is True


def test_sbi_detector_interface():
    from pipeline.forensics.sbi_detector import SBIEfficientNetDetector
    scores = [0.05, 0.08, 0.12, 0.10, 0.95]
    agg = SBIEfficientNetDetector.aggregate_scores(scores, method="trimmed_mean", trim_ratio=0.20)
    assert agg < 0.20


def test_forensic_metrics_with_confusion_matrix():
    y_true = [0, 0, 0, 1, 1]
    y_scores = [0.1, 0.2, 0.6, 0.8, 0.9]  # 1 false positive on real (0.6)
    metrics = compute_forensic_metrics(y_true, y_scores, threshold=0.5)
    cm = metrics["confusion_matrix"]
    tn, fp = cm[0][0], cm[0][1]
    fn, tp = cm[1][0], cm[1][1]
    assert tn == 2
    assert fp == 1
    assert tp == 2
    assert fn == 0
    fpr = fp / (fp + tn)
    assert abs(fpr - 0.3333) < 1e-2
    assert abs(metrics["balanced_accuracy"] - (5.0 / 6.0)) < 1e-3
    assert "mcc" not in metrics




def test_prior_weighted_youden_10_90_and_dual_view_metrics():
    from pipeline.evaluation.forensic_metrics import (
        find_threshold_by_strategy,
        compute_dual_view_metrics,
        evaluate_locked_strategies,
    )

    # Skewed 90% Fake / 10% Real dataset: 10 Real, 90 Fake
    y_calib = [0] * 10 + [1] * 90
    # 1 real has false alarm score 0.75; 70 fakes >= 0.85, 20 fakes in [0.55, 0.70]
    sc_calib = [0.10] * 9 + [0.75] + [0.60] * 20 + [0.90] * 70

    t_youden, _ = find_threshold_by_strategy(y_calib, sc_calib, strategy="youden")
    t_10_90, desc_10_90 = find_threshold_by_strategy(y_calib, sc_calib, strategy="prior_10_90", rw_pos_prior=0.10)
    assert "10:90" in desc_10_90
    # 10:90 heavily penalizes FPR so chooses threshold above the 0.75 false alarm
    assert t_10_90 > 0.75

    # Verify dual-view importance weighting at T=0.50 on 90% Fake / 10% Real split
    # At T=0.50: TP=90, FP=1, FN=0, TN=9 -> TPR=1.0, FPR=0.10, TNR=0.90
    # Raw precision = 90 / 91 = 0.9890
    # Under 10:90 shift: w_pos = 0.10/0.90 = 1/9, w_neg = 0.90/0.10 = 9
    # Weighted TP = 90*(1/9)=10, Weighted FP = 1*9=9 -> RW_Precision = 10/(10+9) = 0.5263
    dv = compute_dual_view_metrics(y_calib, sc_calib, threshold=0.50, rw_pos_prior=0.10)
    assert abs(dv["precision"] - (90 / 91)) < 1e-3
    assert abs(dv["rw_precision"] - (10 / 19)) < 1e-3
    assert dv["balanced_accuracy"] == 0.95
    assert dv["accuracy"] == 0.99
    assert 0.0 <= dv["roc_auc"] <= 1.0
    assert 0.0 <= dv["rw_f1"] <= 1.0
    assert 0.0 <= dv["rw_pr_auc"] <= 1.0
    assert "mcc" not in dv
    assert "rw_mcc" not in dv

    # Verify strict locking across splits (no re-tuning on eval split)
    y_eval = [0, 0, 1, 1]
    sc_eval = [0.2, 0.8, 0.6, 0.9]
    res, locked = evaluate_locked_strategies(
        calib_y=y_calib,
        calib_scores_by_model={"GenD (CLIP-L)": sc_calib},
        eval_y=y_eval,
        eval_scores_by_model={"GenD (CLIP-L)": sc_eval},
        rw_pos_prior=0.10,
    )
    assert len(res["GenD (CLIP-L)"]) == 9
    assert locked["GenD (CLIP-L)"]["prior_10_90"] == t_10_90
    assert locked["GenD (CLIP-L)"]["youden"] == t_youden


def test_quality_weighted_aggregation():
    import numpy as np
    from pipeline.evaluation.detection_metrics import (
        compute_frame_quality_weight,
        aggregate_quality_weighted_scores,
    )

    # Blurry flat patch vs sharp textured patch
    blurry = np.full((120, 120, 3), 128, dtype=np.uint8)
    sharp = np.random.RandomState(42).randint(0, 255, (120, 120, 3), dtype=np.uint8)
    bbox = np.array([10.0, 10.0, 110.0, 110.0], dtype=np.float32)
    kps = np.array([[35, 40], [85, 40], [60, 65], [40, 90], [80, 90]], dtype=np.float32)

    q_blur = compute_frame_quality_weight(blurry, bbox, confidence=0.55, landmarks_5=kps)
    q_sharp = compute_frame_quality_weight(sharp, bbox, confidence=0.92, landmarks_5=kps)
    assert q_sharp > q_blur

    # High-quality frames predicting authentic (0.1) outweigh noisy blurry false-alarm frame (0.85)
    scores = [0.10, 0.12, 0.11, 0.85, 0.14, 0.13]
    weights = [1.0, 1.0, 1.0, 0.05, 1.0, 1.0]
    agg = aggregate_quality_weighted_scores(scores, weights, trim_ratio=0.15)
    assert agg < 0.15
