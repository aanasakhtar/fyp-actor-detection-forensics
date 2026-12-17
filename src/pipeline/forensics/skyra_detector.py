"""
Skyra (arXiv:2512.15693v2) MLLM Video Detector for Grounded Artifact Reasoning.

Supports JoeLeelyf/Skyra-RL and JoeLeelyf/Skyra-SFT (Qwen2.5-VL-7B backbone)
using official 16-frame 256p INTER_LANCZOS4 extraction, official taxonomy
system prompt, grounded <think>...</think> artifact tag parsing, and continuous
p(Fake) verdict-logit probability scoring for ROC-AUC evaluation.
"""

import os
import re
import math
import shutil
import tempfile
from typing import List, Dict, Any, Optional, Tuple
import numpy as np

from pipeline.utils.logging import get_logger

logger = get_logger("skyra_detector")

SKYRA_RL_MODEL_ID = "JoeLeelyf/Skyra-RL"
SKYRA_SFT_MODEL_ID = "JoeLeelyf/Skyra-SFT"

SKYRA_SYSTEM_PROMPT = """\nYou are an expert AI video analyst. Your primary task is to review a sequence of video frames and provide a step-by-step analysis of their authenticity.\n\nYou MUST output your entire analysis using the following structure:\n1.  A `<think>...</think>` block containing your detailed reasoning.\n2.  An `<answer>...</answer>` block containing the final, one-word verdict: 'Fake' or 'Real'.\n\nInside the `<think>` block, you MUST:\n1.  Start by briefly describing the overall content of the video frames.\n2.  Follow a detailed, step-by-step "discovery" or "verification" process.\n3.  When you identify an artifact (or clear a region), you MUST use a valid L3 Category Name from the "Artifact Category Definitions" provided below.\n4.  You MUST embed your finding using the following exact tag structure:\n    <type>L3 Category Name</type> in <t>[startTime, endTime]</t> at <bbox>[x1, y1, x2, y2]</bbox>\n5.  If multiple artifacts are present, you must find and tag all of them in temporal order.\n6.  Your entire reasoning process must be self-contained\n\n---\n## Artifact Category Definitions (Valid L3 Categories for the <type> tag)\n\n### 1. Low-Level Forgery\n* **1.1 Texture Anomaly**:\n    * <type>Structure Anomaly</type>\n    * <type>Texture Jittering</type>\n    * <type>Unnatural Blur</type>\n* **1.2 Color and Lighting Anomaly**:\n    * <type>Color Over-saturation</type>\n    * <type>Lighting Inconsistency</type>\n* **1.3 Move Forgery**:\n    * <type>Camera Motion Inconsistency</type>\n\n### 2. Violation of Laws\n* **2.1 Object Inconsistency**:\n    * <type>Abnormal Object Disappearance</type>\n    * <type>Abnormal Object Appearance</type>\n    * <type>Person Identity Inconsistency</type>\n    * <type>General Object Identity Inconsistency</type>\n    * <type>Shape Distortion</type>\n* **2.2 Interaction Inconsistency**:\n    * <type>Abnormal Rigid-Body Crossing</type>\n    * <type>Abnormal Multi-Object Merging</type>\n    * <type>Abnormal Object Splitting</type>\n    * <type>General Interaction Anomaly</type>\n* **2.3 Unnatural Movement**:\n    * <type>Unnatural Human Movement</type>\n    * <type>Unnatural Animal Movement</type>\n    * <type>Unnatural General Object Movement</type>\n* **2.4 Violation of Causality Law**:\n    * <type>Violation of Physical Law</type>\n    * <type>Violation of General Causality Law</type>\n* **2.5 Violation of Commonsense**:\n    * <type>Abnormal Human Body Structure</type>\n    * <type>Abnormal General Object Structure</type>\n    * <type>Text Distortion</type>\n"""


def build_skyra_user_prompt(frame_paths: List[str], timestamps: List[float]) -> str:
    """Build user prompt matching JoeLeelyf/Skyra/eval/inference_end2end/model_engine.py."""
    lines = ["Here are the video frames and their corresponding timestamps:"]
    for ts, _ in zip(timestamps, frame_paths):
        lines.append(f"[T={ts:.2f}s] <image>")
    lines.append(
        "\nPlease analyze the video frames, determine if the video is "
        "real or fake, and provide your reasoning."
    )
    return "\n".join(lines)


def build_skyra_messages(
    frame_paths: List[str],
    timestamps: List[float],
    min_pixels: int = 224 * 224,
    max_pixels: int = 1280 * 28 * 28,
) -> List[Dict[str, Any]]:
    """Build interleaved Qwen2.5-VL chat messages for Skyra inference."""
    user_prompt = build_skyra_user_prompt(frame_paths, timestamps)
    user_content: List[Dict[str, Any]] = []
    frame_path_iter = iter(frame_paths)
    text_parts = re.split(r"<image>", user_prompt)

    for i, text_part in enumerate(text_parts):
        if text_part.strip():
            user_content.append({"type": "text", "text": text_part})
        if i < len(text_parts) - 1:
            try:
                user_content.append({
                    "type": "image",
                    "image": next(frame_path_iter),
                    "min_pixels": min_pixels,
                    "max_pixels": max_pixels,
                })
            except StopIteration:
                break

    return [
        {"role": "system", "content": SKYRA_SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]


def parse_skyra_answer(response: str) -> str:
    """Extract 'Fake', 'Real', or 'Error' verdict from Skyra response text."""
    if not response:
        return "Error"
    match = re.search(r"<answer>(.*?)</answer>", response, re.DOTALL | re.IGNORECASE)
    if match:
        answer = match.group(1).strip()
        if "fake" in answer.lower():
            return "Fake"
        if "real" in answer.lower():
            return "Real"
        return answer or "Error"

    # Fallback: check trailing text for an explicit standalone verdict
    tail = response.strip()[-120:]
    matches = re.findall(r"\b(fake|real)\b", tail, re.IGNORECASE)
    if matches:
        return "Fake" if matches[-1].lower() == "fake" else "Real"
    return "Error"


def extract_skyra_think(response: str) -> str:
    """Extract the <think>...</think> reasoning block if present."""
    if not response:
        return ""
    match = re.search(r"<think>(.*?)</think>", response, re.DOTALL | re.IGNORECASE)
    if match:
        return match.group(1).strip()
    return response.strip()


_SKYRA_TAG_RE = re.compile(r"<(type|t|bbox)>(.*?)</\1>", re.DOTALL | re.IGNORECASE)
_SKYRA_TAG_KEYS = {"type": "type", "t": "time", "bbox": "bbox"}
# Tags of one finding are joined by short connectors such as " in ", " at " or ", ".
# A longer gap means the next tag belongs to a different sentence or finding.
_SKYRA_TAG_MAX_GAP = 60


def extract_skyra_artifacts(response: str) -> List[Dict[str, str]]:
    """Parse grounded <type>/<t>/<bbox> findings from Skyra CoT output.

    The system prompt asks for ``<type>..</type> in <t>..</t> at <bbox>..</bbox>``, but the
    model sometimes writes the time and box first (``<t>..</t> at <bbox>..</bbox> ... <type>..</type>``).
    Adjacent tags are grouped into one finding whatever their order; a group ends when a tag kind
    repeats or when more than ``_SKYRA_TAG_MAX_GAP`` characters separate two tags. Only groups with a
    ``<type>`` are returned; a missing time or box is returned as an empty string. A time/box written
    sentences away from its ``<type>``, with no other tag between them, is joined to that type.
    """
    if not response:
        return []
    groups: List[Dict[str, str]] = []
    current: Dict[str, str] = {}
    last_end = None
    for m in _SKYRA_TAG_RE.finditer(response):
        key = _SKYRA_TAG_KEYS[m.group(1).lower()]
        gap_too_long = last_end is not None and (m.start() - last_end) > _SKYRA_TAG_MAX_GAP
        if current and (key in current or gap_too_long):
            groups.append(current)
            current = {}
        current[key] = m.group(2).strip()
        last_end = m.end()
    if current:
        groups.append(current)

    # A location written apart from its type ("In <t>..</t> at <bbox>..</bbox>, the person ... This is
    # <type>..</type>.") leaves a location-only group next to a type-only group with no other tag between
    # them: join the two. A location next to a complete finding (e.g. a region the model cleared) is dropped.
    def _loc_only(g: Dict[str, str]) -> bool:
        return "type" not in g and ("time" in g or "bbox" in g)

    def _type_only(g: Dict[str, str]) -> bool:
        return set(g) == {"type"}

    merged: List[Dict[str, str]] = []
    i = 0
    while i < len(groups):
        g = groups[i]
        if _loc_only(g) and i + 1 < len(groups) and _type_only(groups[i + 1]):
            merged.append({**g, **groups[i + 1]})
            i += 2
            continue
        if _loc_only(g) and merged and _type_only(merged[-1]):
            merged[-1] = {**merged[-1], **g}
            i += 1
            continue
        merged.append(g)
        i += 1

    return [
        {"type": g["type"], "time": g.get("time", ""), "bbox": g.get("bbox", "")}
        for g in merged
        if g.get("type")
    ]


def _logsumexp_1d(vals: np.ndarray) -> float:
    if len(vals) == 0:
        return -1e9
    m = float(np.max(vals))
    return m + math.log(float(np.sum(np.exp(vals - m))))


def compute_verdict_prob_from_logits(
    logits_vec: np.ndarray,
    fake_token_ids: List[int],
    real_token_ids: List[int],
    temperature: float = 4.0,
) -> float:
    """Compute temperature-scaled 2-way softmax p(Fake) to prevent GRPO logit saturation."""
    arr = np.asarray(logits_vec, dtype=np.float64)
    v_fake = [i for i in fake_token_ids if 0 <= i < len(arr)]
    v_real = [i for i in real_token_ids if 0 <= i < len(arr)]
    if not v_fake or not v_real:
        return 0.50

    tau = max(1e-3, float(temperature))
    log_fake = _logsumexp_1d(arr[v_fake])
    log_real = _logsumexp_1d(arr[v_real])
    diff = max(-40.0, min(40.0, (log_real - log_fake) / tau))
    p_fake = 1.0 / (1.0 + math.exp(diff))
    return float(max(1e-6, min(1.0 - 1e-6, p_fake)))


def compute_laplacian_sharpness(image: np.ndarray) -> float:
    """Compute pure-NumPy 2D discrete Laplacian variance as a fast sharpness metric."""
    arr = np.asarray(image, dtype=np.float32)
    if arr.ndim == 3:
        gray = arr.mean(axis=2)
    elif arr.ndim == 2:
        gray = arr
    else:
        return 0.0
    if gray.shape[0] < 3 or gray.shape[1] < 3:
        return 0.0
    lap = (
        -4.0 * gray[1:-1, 1:-1]
        + gray[:-2, 1:-1]
        + gray[2:, 1:-1]
        + gray[1:-1, :-2]
        + gray[1:-1, 2:]
    )
    return float(np.var(lap))


def select_sharpest_frame(
    candidates: List[Tuple[int, np.ndarray]]
) -> Tuple[int, np.ndarray]:
    """Return the (frame_idx, frame) candidate with highest Laplacian sharpness."""
    if not candidates:
        raise ValueError("select_sharpest_frame received empty candidate list.")
    if len(candidates) == 1:
        return candidates[0]
    best = max(candidates, key=lambda item: compute_laplacian_sharpness(item[1]))
    return best


def fuse_log_odds_probabilities(
    probs: List[float],
    weights: Optional[List[float]] = None,
) -> float:
    """Fuse multiple p(Fake) scores via weighted average in log-odds (logit) space."""
    if not probs:
        return 0.50
    w_arr = (
        np.ones(len(probs), dtype=np.float64)
        if weights is None or len(weights) != len(probs)
        else np.asarray(weights, dtype=np.float64)
    )
    w_sum = float(np.sum(w_arr))
    if w_sum <= 0:
        w_arr = np.ones(len(probs), dtype=np.float64)
        w_sum = float(len(probs))
    w_arr = w_arr / w_sum

    logits = 0.0
    eps = 1e-5
    for p, w in zip(probs, w_arr):
        pc = max(eps, min(1.0 - eps, float(p)))
        logits += float(w) * math.log(pc / (1.0 - pc))
    logits = max(-40.0, min(40.0, logits))
    fused = 1.0 / (1.0 + math.exp(-logits))
    return float(max(eps, min(1.0 - eps, fused)))


def compute_expanded_portrait_crop_box(
    bboxes: List[Tuple[float, float, float, float]],
    frame_w: int,
    frame_h: int,
    expand_factor: float = 2.5,
) -> Optional[Tuple[int, int, int, int]]:
    """
    Compute an expanded portrait ROI (x1, y1, x2, y2) centered on the median face box
    so View 2 preserves facial skin texture, blending boundary, neck, and shoulders.
    """
    if not bboxes or frame_w <= 0 or frame_h <= 0:
        return None
    arr = np.asarray(bboxes, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 4:
        return None
    med = np.median(arr, axis=0)
    x1, y1, x2, y2 = float(med[0]), float(med[1]), float(med[2]), float(med[3])
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2)

    half_w = 0.5 * bw * expand_factor
    half_h = 0.5 * bh * expand_factor
    ix1 = max(0, int(round(cx - half_w)))
    iy1 = max(0, int(round(cy - half_h)))
    ix2 = min(int(frame_w), int(round(cx + half_w)))
    iy2 = min(int(frame_h), int(round(cy + half_h)))
    if (ix2 - ix1) < 64 or (iy2 - iy1) < 64:
        return None
    return (ix1, iy1, ix2, iy2)


def _detect_median_face_box_cv2(
    frames_bgr: List[np.ndarray],
    expand_factor: float = 2.5,
) -> Optional[Tuple[int, int, int, int]]:
    """Fast CPU Haar-cascade face probe across sampled frames for View 2 portrait ROI."""
    if not frames_bgr:
        return None
    try:
        import cv2

        cascade_path = os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
        clf = cv2.CascadeClassifier(cascade_path)
        if clf.empty():
            return None

        step = max(1, len(frames_bgr) // 6)
        probe_frames = frames_bgr[::step][:6]
        bboxes: List[Tuple[float, float, float, float]] = []
        fh, fw = frames_bgr[0].shape[:2]

        for frm in probe_frames:
            gray = cv2.cvtColor(frm, cv2.COLOR_BGR2GRAY)
            faces = clf.detectMultiScale(gray, scaleFactor=1.15, minNeighbors=4, minSize=(36, 36))
            if len(faces) > 0:
                x, y, w, h = max(faces, key=lambda b: int(b[2]) * int(b[3]))
                bboxes.append((float(x), float(y), float(x + w), float(y + h)))

        if not bboxes:
            return None
        return compute_expanded_portrait_crop_box(bboxes, fw, fh, expand_factor=expand_factor)
    except Exception:
        return None


def _resize_short_side_256p(frame_bgr: np.ndarray, short_side: int = 256) -> np.ndarray:
    import cv2

    h, w = frame_bgr.shape[:2]
    if h < w:
        new_h = short_side
        new_w = max(1, int(w * (short_side / max(1, h))))
    else:
        new_w = short_side
        new_h = max(1, int(h * (short_side / max(1, w))))
    return cv2.resize(frame_bgr, (new_w, new_h), interpolation=cv2.INTER_LANCZOS4)


def write_frames_to_temp_dir(
    frames_bgr: List[np.ndarray],
    short_side: int = 256,
    crop_box: Optional[Tuple[int, int, int, int]] = None,
    hflip: bool = False,
) -> Tuple[str, List[str]]:
    """Save BGR frames (optionally ROI-cropped and/or flipped) as PNGs in a temp dir."""
    import cv2

    temp_dir = tempfile.mkdtemp(prefix="skyra_view_")
    saved_paths: List[str] = []
    for k, frm in enumerate(frames_bgr, start=1):
        img = frm
        if crop_box is not None:
            x1, y1, x2, y2 = crop_box
            fh, fw = img.shape[:2]
            cx1 = max(0, min(fw - 1, x1))
            cy1 = max(0, min(fh - 1, y1))
            cx2 = max(cx1 + 1, min(fw, x2))
            cy2 = max(cy1 + 1, min(fh, y2))
            img = img[cy1:cy2, cx1:cx2]
        if hflip:
            img = img[:, ::-1]
        resized = _resize_short_side_256p(img, short_side=short_side)
        out_p = os.path.join(temp_dir, f"{k}.png")
        cv2.imwrite(out_p, resized)
        saved_paths.append(os.path.abspath(out_p))
    return temp_dir, saved_paths


def extract_uniform_frames_256p(
    video_path: str,
    num_frames: int = 16,
    short_side: int = 256,
    frame_paths_override: Optional[List[str]] = None,
    sharp_frame_selection: bool = False,
    local_window: int = 2,
    return_raw_frames: bool = False,
) -> Any:
    """
    Extract up to num_frames uniformly sampled frames, resize short side to
    short_side (256px) with LANCZOS4, and write PNGs to a temporary directory.
    If return_raw_frames=True, returns (temp_dir, frame_paths, timestamps_sec, raw_frames_bgr).
    """
    import cv2

    temp_dir = tempfile.mkdtemp(prefix="skyra_frames_")
    saved_paths: List[str] = []
    timestamps: List[float] = []
    raw_frames: List[np.ndarray] = []

    if frame_paths_override:
        total = len(frame_paths_override)
        if total == 0:
            raise ValueError(f"Empty frame_paths_override for '{video_path}'.")
        if total <= num_frames:
            indices = list(range(total))
        else:
            indices = [int(round(i * (total - 1) / (num_frames - 1))) for i in range(num_frames)]
        for k, idx in enumerate(indices, start=1):
            img = cv2.imread(frame_paths_override[idx])
            if img is None:
                continue
            raw_frames.append(img)
            resized = _resize_short_side_256p(img, short_side=short_side)
            out_p = os.path.join(temp_dir, f"{k}.png")
            cv2.imwrite(out_p, resized)
            saved_paths.append(os.path.abspath(out_p))
            timestamps.append(float(idx))
        if not saved_paths:
            shutil.rmtree(temp_dir, ignore_errors=True)
            raise ValueError(f"Failed to read any frames from '{video_path}'.")
        if return_raw_frames:
            return temp_dir, saved_paths, timestamps, raw_frames
        return temp_dir, saved_paths, timestamps

    # Single-image media fallback
    ext = os.path.splitext(video_path)[1].lower()
    if ext in {".png", ".jpg", ".jpeg", ".bmp", ".webp"}:
        img = cv2.imread(video_path)
        if img is None:
            shutil.rmtree(temp_dir, ignore_errors=True)
            raise ValueError(f"Cannot read image: {video_path}")
        resized = _resize_short_side_256p(img, short_side=short_side)
        out_p = os.path.join(temp_dir, "1.png")
        cv2.imwrite(out_p, resized)
        if return_raw_frames:
            return temp_dir, [os.path.abspath(out_p)], [0.0], [img]
        return temp_dir, [os.path.abspath(out_p)], [0.0]

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        shutil.rmtree(temp_dir, ignore_errors=True)
        raise ValueError(f"Cannot open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0:
        fps = 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    frames_bgr: List[Tuple[int, np.ndarray]] = []
    if total_frames > 0:
        if total_frames <= num_frames:
            indices = list(range(total_frames))
        else:
            indices = [int(round(i * (total_frames - 1) / (num_frames - 1))) for i in range(num_frames)]
        for idx in indices:
            if sharp_frame_selection and total_frames > num_frames and local_window > 0:
                cand_idxs = sorted({
                    max(0, min(total_frames - 1, idx + off))
                    for off in (-local_window, 0, local_window)
                })
                cands: List[Tuple[int, np.ndarray]] = []
                for c_idx in cand_idxs:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, c_idx)
                    ret, frm = cap.read()
                    if ret and frm is not None:
                        cands.append((c_idx, frm))
                if cands:
                    frames_bgr.append(select_sharpest_frame(cands))
            else:
                cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                ret, frame = cap.read()
                if ret and frame is not None:
                    frames_bgr.append((idx, frame))

    # Sequential fallback if container seek metadata was unreliable
    if not frames_bgr:
        cap.release()
        cap = cv2.VideoCapture(video_path)
        all_decoded: List[np.ndarray] = []
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                break
            all_decoded.append(frame)
        if all_decoded:
            total = len(all_decoded)
            if total <= num_frames:
                indices = list(range(total))
            else:
                indices = [int(round(i * (total - 1) / (num_frames - 1))) for i in range(num_frames)]
            frames_bgr = [(idx, all_decoded[idx]) for idx in indices]

    cap.release()

    if not frames_bgr:
        shutil.rmtree(temp_dir, ignore_errors=True)
        raise ValueError(f"No readable frames extracted from video: {video_path}")

    for k, (idx, frame) in enumerate(frames_bgr, start=1):
        raw_frames.append(frame)
        resized = _resize_short_side_256p(frame, short_side=short_side)
        out_p = os.path.join(temp_dir, f"{k}.png")
        cv2.imwrite(out_p, resized)
        saved_paths.append(os.path.abspath(out_p))
        timestamps.append(idx / fps)

    if return_raw_frames:
        return temp_dir, saved_paths, timestamps, raw_frames
    return temp_dir, saved_paths, timestamps


class SkyraVideoDetector:
    """
    Full-video Multimodal LLM detector wrapping JoeLeelyf/Skyra-RL or Skyra-SFT.
    Exposes `is_video_model = True` so multi-method benchmarks route whole videos
    directly without SCRFD cropping.
    """

    is_video_model: bool = True

    def __init__(
        self,
        model_id: str = SKYRA_RL_MODEL_ID,
        backend: str = "transformers",
        load_in_4bit: bool = False,
        num_frames: int = 16,
        short_side: int = 256,
        max_new_tokens: int = 1024,
        tensor_parallel_size: Optional[int] = None,
        sharp_frame_selection: bool = False,
        enhanced_tta: bool = False,
        focus_short_side: int = 320,
        global_weight: float = 0.50,
    ):
        self.model_id = model_id
        self.backend = backend.lower().strip()
        self.load_in_4bit = bool(load_in_4bit)
        self.num_frames = int(num_frames)
        self.short_side = int(short_side)
        self.max_new_tokens = int(max_new_tokens)
        self.tensor_parallel_size = tensor_parallel_size
        self.enhanced_tta = bool(enhanced_tta)
        self.sharp_frame_selection = bool(sharp_frame_selection) or self.enhanced_tta
        self.focus_short_side = int(focus_short_side)
        self.global_weight = float(global_weight)

        self.model: Any = None
        self.llm: Any = None
        self.processor: Any = None
        self.sampling_params: Any = None
        self.fake_token_ids: List[int] = []
        self.real_token_ids: List[int] = []

        self._load_model()

    def _collect_verdict_token_ids(self) -> None:
        tok = getattr(self.processor, "tokenizer", None)
        if tok is None:
            return
        fake_ids, real_ids = set(), set()
        for w in ["Fake", " Fake", "fake", " fake"]:
            ids = tok.encode(w, add_special_tokens=False)
            if len(ids) == 1:
                fake_ids.add(ids[0])
        for w in ["Real", " Real", "real", " real"]:
            ids = tok.encode(w, add_special_tokens=False)
            if len(ids) == 1:
                real_ids.add(ids[0])
        # Qwen's BPE merges the closing ">" of "<answer>" with the verdict's first letter, so
        # "<answer>Fake</answer>" is generated as "<", "answer", ">F", "ake", ... and none of the
        # whole-word ids above appear. Add those first pieces (">F"/">f", ">R"/">r") as verdict tokens.
        # Encoding the piece itself matters: Qwen encodes ">Real" as ">" + "Real", yet ">R" is still a
        # vocabulary token and is the Real alternative the model weighs against ">F" at that step.
        # Leaving it out would compare ">F" only with the much weaker whole-word "Real" and inflate p(Fake).
        for piece, bucket in ((">F", fake_ids), (">f", fake_ids), (">R", real_ids), (">r", real_ids)):
            ids = tok.encode(piece, add_special_tokens=False)
            if len(ids) == 1 and tok.decode([ids[0]]) == piece:
                bucket.add(ids[0])
        for w, bucket in ((">Fake", fake_ids), (">fake", fake_ids), (">Real", real_ids), (">real", real_ids)):
            ids = tok.encode(w, add_special_tokens=False)
            if len(ids) >= 2:
                first = tok.decode([ids[0]])
                if len(first) > 1 and first.startswith(">") and w.startswith(first):
                    bucket.add(ids[0])
        self.fake_token_ids = sorted(fake_ids)
        self.real_token_ids = sorted(real_ids)

    def _load_model(self) -> None:
        import torch
        from transformers import AutoProcessor

        # Native hardware BF16 is only available on Ampere (sm_80)+;
        # Turing (T4, sm_75) and Pascal (P100, sm_60) lack BF16 Tensor Cores and MUST use FP16.
        cc_major = torch.cuda.get_device_capability(0)[0] if torch.cuda.is_available() else 0
        use_bf16 = cc_major >= 8
        torch_dtype = torch.bfloat16 if use_bf16 else torch.float16

        if self.backend == "vllm":
            from vllm import LLM, SamplingParams

            tp = self.tensor_parallel_size or max(1, torch.cuda.device_count())
            logger.info(f"Loading Skyra via vLLM from '{self.model_id}' (tp={tp}, dtype={'bfloat16' if use_bf16 else 'half'})...")
            self.llm = LLM(
                model=self.model_id,
                dtype="bfloat16" if use_bf16 else "half",
                tensor_parallel_size=tp,
                max_model_len=8192,
                gpu_memory_utilization=0.85,
                limit_mm_per_prompt={"image": max(16, self.num_frames), "video": 0},
            )
            self.processor = AutoProcessor.from_pretrained(self.model_id)
            self.sampling_params = SamplingParams(
                temperature=0.0,
                top_p=1.0,
                max_tokens=self.max_new_tokens,
                logprobs=20,
            )
            self.model = self.llm
            self._collect_verdict_token_ids()
            logger.info(f"Successfully loaded Skyra vLLM engine '{self.model_id}'.")
            return

        from transformers import Qwen2_5_VLForConditionalGeneration

        logger.info(
            f"Loading Skyra via transformers from '{self.model_id}' "
            f"(4bit={self.load_in_4bit}, dtype={torch_dtype}, cc_major={cc_major})..."
        )
        self.processor = AutoProcessor.from_pretrained(self.model_id)
        load_kwargs: Dict[str, Any] = {
            "device_map": "auto",
            "low_cpu_mem_usage": True,
            "attn_implementation": "sdpa",
        }
        if torch.cuda.is_available() and self.load_in_4bit and torch.cuda.device_count() == 1:
            # Pin 4-bit quantized weights strictly onto GPU 0 (important for multi-process CUDA_VISIBLE_DEVICES workers)
            load_kwargs["device_map"] = {"": 0}
        elif torch.cuda.is_available() and not self.load_in_4bit:
            n_gpus = torch.cuda.device_count()
            total_vram_gb = sum(
                torch.cuda.get_device_properties(i).total_memory / (1024 ** 3)
                for i in range(n_gpus)
            )
            if total_vram_gb >= 20.0:
                load_kwargs["max_memory"] = {
                    i: f"{max(1, int(torch.cuda.get_device_properties(i).total_memory / (1024 ** 3)) - 1)}GiB"
                    for i in range(n_gpus)
                }

        if self.load_in_4bit:
            from transformers import BitsAndBytesConfig

            load_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch_dtype,
            )
            self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                self.model_id, **load_kwargs
            ).eval()
        else:
            try:
                self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                    self.model_id, dtype=torch_dtype, **load_kwargs
                ).eval()
            except TypeError:
                self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                    self.model_id, torch_dtype=torch_dtype, **load_kwargs
                ).eval()

        self._collect_verdict_token_ids()
        actual_dtype = next(self.model.parameters()).dtype
        dev_map = getattr(self.model, "hf_device_map", None)
        dev_summary = sorted({str(v) for v in dev_map.values()}) if isinstance(dev_map, dict) else [str(next(self.model.parameters()).device)]
        logger.info(f"Loaded '{self.model_id}' | param dtype={actual_dtype} | devices={dev_summary}")
        if any(d in {"cpu", "disk"} for d in dev_summary):
            logger.warning(
                f"Skyra offloaded layers to {dev_summary}! Inference will be slow; pass --skyra-4bit for single-GPU execution."
            )

    def _extract_score_from_transformers_output(
        self,
        gen_token_ids: List[int],
        step_scores: Tuple[Any, ...],
        verdict: str,
    ) -> float:
        tok = getattr(self.processor, "tokenizer", None)
        if tok is not None and step_scores and self.fake_token_ids and self.real_token_ids:
            # Scan backwards for the first token inside <answer>...</answer> whose ID is a verdict token
            for idx in range(len(gen_token_ids) - 1, -1, -1):
                tid = int(gen_token_ids[idx])
                if tid in self.fake_token_ids or tid in self.real_token_ids:
                    # Include the verdict token itself: when it is a merged piece such as ">F",
                    # the ">" that closes "<answer>" is inside it, not in the prefix.
                    prefix = tok.decode(gen_token_ids[max(0, idx - 8):idx + 1], skip_special_tokens=True)
                    if "<answer>" in prefix or idx >= len(gen_token_ids) - 6:
                        if idx < len(step_scores):
                            logits_vec = step_scores[idx][0].detach().float().cpu().numpy()
                            p_fake = compute_verdict_prob_from_logits(
                                logits_vec, self.fake_token_ids, self.real_token_ids
                            )
                            if verdict == "Fake" and p_fake < 0.50:
                                return 0.95
                            if verdict == "Real" and p_fake > 0.50:
                                return 0.05
                            return p_fake

        if verdict == "Fake":
            return 0.95
        if verdict == "Real":
            return 0.05
        return 0.50

    def _extract_score_from_vllm_output(self, completion_output: Any, verdict: str) -> float:
        logprobs_list = getattr(completion_output, "logprobs", None)
        token_ids = getattr(completion_output, "token_ids", None)
        if logprobs_list and token_ids and self.fake_token_ids and self.real_token_ids:
            for idx in range(len(token_ids) - 1, -1, -1):
                tid = int(token_ids[idx])
                if tid in self.fake_token_ids or tid in self.real_token_ids:
                    lp_dict = logprobs_list[idx] or {}
                    fake_lps = [lp_dict[t].logprob for t in self.fake_token_ids if t in lp_dict]
                    real_lps = [lp_dict[t].logprob for t in self.real_token_ids if t in lp_dict]
                    if fake_lps and real_lps:
                        diff = max(-40.0, min(40.0, (max(real_lps) - max(fake_lps)) / 4.0))
                        p_fake = 1.0 / (1.0 + math.exp(diff))
                        if verdict == "Fake" and p_fake < 0.50:
                            return 0.95
                        if verdict == "Real" and p_fake > 0.50:
                            return 0.05
                        return float(max(1e-6, min(1.0 - 1e-6, p_fake)))
                    break

        if verdict == "Fake":
            return 0.95
        if verdict == "Real":
            return 0.05
        return 0.50

    def _infer_frame_paths(
        self,
        extracted_paths: List[str],
        timestamps: List[float],
    ) -> Dict[str, Any]:
        """Run a single Skyra forward pass over prepared PNG frame paths."""
        import torch
        from qwen_vl_utils import process_vision_info

        messages = build_skyra_messages(extracted_paths, timestamps)
        prompt = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )

        if self.backend == "vllm":
            image_inputs, _, video_kwargs = process_vision_info(
                messages, return_video_kwargs=True
            )
            mm_data = {"image": image_inputs} if image_inputs is not None else {}
            llm_inputs = {
                "prompt": prompt,
                "multi_modal_data": mm_data,
                "mm_processor_kwargs": video_kwargs,
            }
            outputs = self.llm.generate([llm_inputs], sampling_params=self.sampling_params, use_tqdm=False)
            comp = outputs[0].outputs[0]
            raw_text = comp.text
            verdict = parse_skyra_answer(raw_text)
            score = self._extract_score_from_vllm_output(comp, verdict)
        else:
            inputs: Any = None
            gen_out: Any = None
            try:
                image_inputs, video_inputs = process_vision_info(messages)
                inputs = self.processor(
                    text=[prompt],
                    images=image_inputs,
                    videos=video_inputs,
                    padding=True,
                    return_tensors="pt",
                )
                target_device = next(self.model.parameters()).device
                inputs = inputs.to(target_device)

                with torch.inference_mode():
                    gen_out = self.model.generate(
                        **inputs,
                        max_new_tokens=self.max_new_tokens,
                        do_sample=False,
                        use_cache=True,
                        return_dict_in_generate=True,
                        output_scores=True,
                    )

                in_len = inputs.input_ids.shape[1]
                gen_ids_tensor = gen_out.sequences[0][in_len:]
                gen_token_ids = [int(t) for t in gen_ids_tensor.tolist()]
                raw_text = self.processor.tokenizer.decode(
                    gen_token_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
                )
                verdict = parse_skyra_answer(raw_text)
                score = self._extract_score_from_transformers_output(
                    gen_token_ids, gen_out.scores, verdict
                )
            finally:
                del inputs, gen_out
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        return {
            "score": round(float(score), 6),
            "verdict": verdict,
            "reasoning": extract_skyra_think(raw_text),
            "artifacts": extract_skyra_artifacts(raw_text),
            "raw_response": raw_text,
        }

    def predict_video(
        self,
        video_path: str,
        frame_paths: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """Run Skyra CoT + verdict inference (vanilla or Enhanced Dual-Scale TTA)."""
        tmp_dir: Optional[str] = None
        tmp_view2_dir: Optional[str] = None
        try:
            if not self.enhanced_tta:
                tmp_dir, extracted_paths, timestamps = extract_uniform_frames_256p(
                    video_path=video_path,
                    num_frames=self.num_frames,
                    short_side=self.short_side,
                    frame_paths_override=frame_paths,
                    sharp_frame_selection=self.sharp_frame_selection,
                )
                return self._infer_frame_paths(extracted_paths, timestamps)

            # Enhanced Dual-Scale TTA:
            #   View 1 = Sharp-selected Global 256p
            #   View 2 = Expanded 2.5x Portrait ROI @ 320p (or Flipped Full-Scene @ 320p)
            tmp_dir, extracted_paths, timestamps, raw_frames = extract_uniform_frames_256p(
                video_path=video_path,
                num_frames=self.num_frames,
                short_side=self.short_side,
                frame_paths_override=frame_paths,
                sharp_frame_selection=True,
                return_raw_frames=True,
            )
            res_global = self._infer_frame_paths(extracted_paths, timestamps)

            roi_box = _detect_median_face_box_cv2(raw_frames, expand_factor=2.5)
            if roi_box is not None:
                view2_mode = "portrait_320p"
                tmp_view2_dir, view2_paths = write_frames_to_temp_dir(
                    raw_frames, short_side=self.focus_short_side, crop_box=roi_box, hflip=False
                )
            else:
                view2_mode = "hflip_320p"
                tmp_view2_dir, view2_paths = write_frames_to_temp_dir(
                    raw_frames, short_side=self.focus_short_side, crop_box=None, hflip=True
                )

            res_focus = self._infer_frame_paths(view2_paths, timestamps)
            fused_score = fuse_log_odds_probabilities(
                [res_global["score"], res_focus["score"]],
                weights=[self.global_weight, 1.0 - self.global_weight],
            )
            verdict = "Fake" if fused_score >= 0.50 else "Real"

            seen_arts = set()
            merged_arts: List[Dict[str, str]] = []
            for a in (res_global["artifacts"] + res_focus["artifacts"]):
                key = (a.get("type", ""), a.get("time", ""), a.get("bbox", ""))
                if key not in seen_arts:
                    seen_arts.add(key)
                    merged_arts.append(a)

            combined_reasoning = (
                f"[View 1 - Global 256p | p={res_global['score']:.4f} | {res_global['verdict']}]\n"
                f"{res_global['reasoning']}\n\n"
                f"[View 2 - {view2_mode} | p={res_focus['score']:.4f} | {res_focus['verdict']}]\n"
                f"{res_focus['reasoning']}"
            )
            return {
                "score": round(float(fused_score), 6),
                "verdict": verdict,
                "reasoning": combined_reasoning,
                "artifacts": merged_arts,
                "raw_response": res_global["raw_response"],
                "view_scores": {
                    "global_256p": res_global["score"],
                    view2_mode: res_focus["score"],
                },
            }
        except Exception as e:
            logger.warning(f"Skyra inference failed on '{video_path}': {e}")
            return {
                "score": 0.50,
                "verdict": "Error",
                "reasoning": f"Inference error: {e}",
                "artifacts": [],
                "raw_response": "",
            }
        finally:
            if tmp_dir:
                shutil.rmtree(tmp_dir, ignore_errors=True)
            if tmp_view2_dir:
                shutil.rmtree(tmp_view2_dir, ignore_errors=True)
