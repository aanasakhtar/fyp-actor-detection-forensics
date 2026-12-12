"""
Realistic, video-consistent social-media degradation transforms for compression-robust training.

Simulates YouTube/Shorts/TikTok re-encoding pipelines (spatial downscale/upscale,
mild beauty-filter skin smoothing, brightness/contrast jitter, crop/zoom shift,
and JPEG quantization round-trip) using pure PIL + NumPy so it works cleanly across
Linux/Kaggle and Windows environments without mandatory OpenCV native DLLs.
"""

import io
from dataclasses import dataclass
from typing import List, Optional
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter


@dataclass(frozen=True)
class SocialDegradationParams:
    """Deterministic per-video degradation parameters held constant across all frames."""

    jpeg_quality: int
    scale_factor: float
    blur_sigma: float
    smooth_alpha: float
    brightness_scale: float
    contrast_scale: float
    crop_shift_x: float
    crop_shift_y: float
    crop_zoom: float


def sample_degradation_params(
    rng: np.random.Generator,
    strength: str = "medium",
) -> SocialDegradationParams:
    """Sample realistic social-media compression & beautification parameters for one video."""
    st = (strength or "medium").lower().strip()
    if st == "light":
        q_low, q_high = 45, 78
        s_low, s_high = 0.65, 0.90
        alpha_high = 0.25
        zoom_low = 0.95
    elif st == "heavy":
        q_low, q_high = 18, 52
        s_low, s_high = 0.38, 0.68
        alpha_high = 0.55
        zoom_low = 0.88
    else:  # medium
        q_low, q_high = 24, 66
        s_low, s_high = 0.45, 0.78
        alpha_high = 0.45
        zoom_low = 0.92

    return SocialDegradationParams(
        jpeg_quality=int(rng.integers(q_low, q_high + 1)),
        scale_factor=float(rng.uniform(s_low, s_high)),
        blur_sigma=float(rng.uniform(0.3, 1.2)),
        smooth_alpha=float(rng.uniform(0.0, alpha_high)),
        brightness_scale=float(rng.uniform(0.92, 1.08)),
        contrast_scale=float(rng.uniform(0.88, 1.15)),
        crop_shift_x=float(rng.uniform(-0.04, 0.04)),
        crop_shift_y=float(rng.uniform(-0.04, 0.04)),
        crop_zoom=float(rng.uniform(zoom_low, 1.0)),
    )


def apply_social_media_degradation(
    image_bgr: np.ndarray,
    params: Optional[SocialDegradationParams] = None,
    rng: Optional[np.random.Generator] = None,
    strength: str = "medium",
) -> np.ndarray:
    """
    Apply realistic social-media compression + mild beauty smoothing to a BGR uint8 crop.
    Preserves exact (H, W, 3) uint8 BGR shape and channel order.
    """
    if image_bgr is None or image_bgr.size == 0:
        return image_bgr

    h, w = image_bgr.shape[:2]
    if h < 8 or w < 8:
        return image_bgr.copy()

    if params is None:
        local_rng = rng if rng is not None else np.random.default_rng()
        params = sample_degradation_params(local_rng, strength=strength)

    # BGR -> RGB PIL
    rgb = image_bgr[..., ::-1].astype(np.uint8, copy=False)
    pil_img = Image.fromarray(rgb, mode="RGB")

    # 1. Mild crop / zoom & shift (re-framed back to original HxW)
    if params.crop_zoom < 0.999 or abs(params.crop_shift_x) > 1e-4 or abs(params.crop_shift_y) > 1e-4:
        cw = max(8, int(round(w * params.crop_zoom)))
        ch = max(8, int(round(h * params.crop_zoom)))
        cx = (w - cw) * 0.5 + params.crop_shift_x * w
        cy = (h - ch) * 0.5 + params.crop_shift_y * h
        x1 = int(np.clip(round(cx), 0, max(0, w - cw)))
        y1 = int(np.clip(round(cy), 0, max(0, h - ch)))
        pil_img = pil_img.crop((x1, y1, x1 + cw, y1 + ch)).resize((w, h), resample=Image.BILINEAR)

    # 2. Resolution downscale + upscale (simulates mobile bitrate transcoding)
    if params.scale_factor < 0.99:
        dw = max(16, int(round(w * params.scale_factor)))
        dh = max(16, int(round(h * params.scale_factor)))
        pil_img = pil_img.resize((dw, dh), resample=Image.BILINEAR).resize((w, h), resample=Image.BILINEAR)

    # 3. Beauty-filter style mild skin smoothing blend
    if params.smooth_alpha > 1e-3 and params.blur_sigma > 0.05:
        blurred = pil_img.filter(ImageFilter.GaussianBlur(radius=params.blur_sigma))
        pil_img = Image.blend(pil_img, blurred, alpha=float(np.clip(params.smooth_alpha, 0.0, 0.75)))

    # 4. Mild brightness & contrast tone mapping
    if abs(params.brightness_scale - 1.0) > 1e-3:
        pil_img = ImageEnhance.Brightness(pil_img).enhance(params.brightness_scale)
    if abs(params.contrast_scale - 1.0) > 1e-3:
        pil_img = ImageEnhance.Contrast(pil_img).enhance(params.contrast_scale)

    # 5. JPEG quantization round-trip (4:2:0 chroma subsampling artifacts)
    buf = io.BytesIO()
    q = int(np.clip(params.jpeg_quality, 10, 95))
    pil_img.save(buf, format="JPEG", quality=q)
    buf.seek(0)
    with Image.open(buf) as decoded:
        out_rgb = np.asarray(decoded.convert("RGB"), dtype=np.uint8)

    # RGB -> BGR
    return np.ascontiguousarray(out_rgb[..., ::-1])


def apply_video_consistent_degradation(
    crops_bgr: List[np.ndarray],
    seed: int,
    strength: str = "medium",
) -> List[np.ndarray]:
    """
    Sample ONE SocialDegradationParams for the video and apply it identically to every frame
    so frame-to-frame temporal deltas reflect genuine motion rather than random per-frame noise.
    """
    if not crops_bgr:
        return []
    rng = np.random.default_rng(int(seed))
    params = sample_degradation_params(rng, strength=strength)
    return [apply_social_media_degradation(crop, params=params) for crop in crops_bgr]
