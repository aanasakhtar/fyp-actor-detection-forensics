"""
Face detection evaluation metrics.
"""

from typing import List, Dict, Any, Optional
import numpy as np

def compute_detection_coverage(frame_detections: List[List[Any]]) -> float:
    """
    Calculate proportion of frames containing at least one detected face.
    frame_detections is a list of lists of detections per frame.
    """
    if not frame_detections:
        return 0.0
    valid_frames = sum(1 for dets in frame_detections if len(dets) > 0)
    return float(valid_frames / len(frame_detections))

def compute_detection_confidence_summary(confidences: List[float]) -> Dict[str, float]:
    """Summary statistics for face detection confidence scores."""
    if not confidences:
        return {"mean": 0.0, "std": 0.0, "min": 0.0, "max": 0.0}
    arr = np.array(confidences)
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr))
    }

def compute_bbox_iou(box_a: np.ndarray, box_b: np.ndarray) -> float:
    """Calculate Intersection over Union (IoU) between two bounding boxes [xmin, ymin, xmax, ymax]."""
    x_a = max(box_a[0], box_b[0])
    y_a = max(box_a[1], box_b[1])
    x_b = min(box_a[2], box_b[2])
    y_b = min(box_a[3], box_b[3])
    inter_area = max(0.0, x_b - x_a) * max(0.0, y_b - y_a)
    area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
    area_b = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])
    union_area = area_a + area_b - inter_area
    if union_area <= 0:
        return 0.0
    return float(inter_area / union_area)

def compute_inter_pupillary_distance(kps_5: np.ndarray) -> float:
    """
    Compute Euclidean distance between left eye (index 0) and right eye (index 1) in pixels.
    kps_5 shape: (5, 2)
    """
    if kps_5 is None or len(kps_5) < 2:
        return 0.0
    left_eye = kps_5[0]
    right_eye = kps_5[1]
    return float(np.linalg.norm(left_eye - right_eye))

def compute_landmark_geometric_validity(kps_5: np.ndarray, bbox: np.ndarray) -> bool:
    """
    Verify physiological sanity of 5-point facial landmarks:
    1. Both eyes above nose, nose above mouth corners.
    2. Landmarks fall within or near the bounding box.
    3. Inter-pupillary distance > 5 pixels.
    """
    if kps_5 is None or len(kps_5) < 5:
        return False
    left_eye, right_eye, nose, left_mouth, right_mouth = kps_5[:5]
    eyes_y = (left_eye[1] + right_eye[1]) / 2.0
    mouth_y = (left_mouth[1] + right_mouth[1]) / 2.0
    if not (eyes_y <= nose[1] + 12.0 and nose[1] <= mouth_y + 12.0):
        return False
    ipd = np.linalg.norm(left_eye - right_eye)
    if ipd < 5.0:
        return False
    margin_w = (bbox[2] - bbox[0]) * 0.25
    margin_h = (bbox[3] - bbox[1]) * 0.25
    if np.any(kps_5[:, 0] < bbox[0] - margin_w) or np.any(kps_5[:, 0] > bbox[2] + margin_w):
        return False
    if np.any(kps_5[:, 1] < bbox[1] - margin_h) or np.any(kps_5[:, 1] > bbox[3] + margin_h):
        return False
    return True



def compute_frame_quality_weight(
    image_bgr: np.ndarray,
    bbox: np.ndarray,
    confidence: float,
    landmarks_5: np.ndarray = None,
) -> float:
    """
    Compute a positive frame-quality weight in [0.05, 1.0] combining:
      1. SCRFD detection confidence (p_det)
      2. Face scale via Inter-Pupillary Distance (IPD) or bbox width
      3. Landmark physiological validity
      4. Laplacian sharpness inside the face ROI (down-weights motion blur / macroblocking)
    """
    w_conf = float(np.clip((confidence - 0.45) / 0.45, 0.15, 1.0))

    ipd = compute_inter_pupillary_distance(landmarks_5)
    if ipd > 0.0:
        w_scale = float(np.clip(ipd / 60.0, 0.20, 1.0))
        w_geo = 1.0 if compute_landmark_geometric_validity(landmarks_5, bbox) else 0.35
    else:
        box_w = float(bbox[2] - bbox[0]) if bbox is not None and len(bbox) >= 4 else 60.0
        w_scale = float(np.clip(box_w / 120.0, 0.20, 1.0))
        w_geo = 0.70

    h, w = image_bgr.shape[:2]
    if bbox is not None and len(bbox) >= 4:
        x1 = max(0, int(bbox[0]))
        y1 = max(0, int(bbox[1]))
        x2 = min(w, int(bbox[2]))
        y2 = min(h, int(bbox[3]))
        roi = image_bgr[y1:y2, x1:x2]
    else:
        roi = image_bgr

    w_sharp = 0.50
    if roi.size > 0 and min(roi.shape[:2]) >= 8:
        gray = np.mean(roi, axis=2).astype(np.float32) if roi.ndim == 3 else roi.astype(np.float32)
        try:
            import cv2
            lap_var = float(cv2.Laplacian(gray, cv2.CV_32F).var())
        except Exception:
            gx = np.diff(gray, axis=1)
            gy = np.diff(gray, axis=0)
            lap_var = float(np.var(gx) + np.var(gy))
        w_sharp = float(np.clip(lap_var / 80.0, 0.20, 1.0))

    return max(0.05, float(w_conf * w_scale * w_geo * w_sharp))


def aggregate_quality_weighted_scores(
    frame_scores: List[float],
    frame_weights: Optional[List[float]] = None,
    trim_ratio: float = 0.15,
) -> float:
    """
    Trim extreme outlier frames and compute a quality-weighted mean over the remaining frames.
    Down-weights blurry, low-resolution, or poorly detected frames on compressed clips.
    """
    if not frame_scores:
        return 0.0
    sc = np.asarray(frame_scores, dtype=np.float32)
    if frame_weights is None or len(frame_weights) != len(frame_scores):
        wt = np.ones_like(sc)
    else:
        wt = np.maximum(0.05, np.asarray(frame_weights, dtype=np.float32))

    order = np.argsort(sc)
    if len(sc) > 4 and trim_ratio > 0.0:
        k = int(len(sc) * trim_ratio)
        if k > 0 and (len(sc) - 2 * k) >= 1:
            order = order[k:len(sc) - k]

    sc_kept = sc[order]
    wt_kept = wt[order]
    denom = float(np.sum(wt_kept))
    return float(np.sum(sc_kept * wt_kept) / denom) if denom > 0.0 else float(np.mean(sc_kept))
