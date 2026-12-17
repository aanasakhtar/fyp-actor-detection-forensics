"""
Model registry: loads the repository's SCRFD, ArcFace and GenD wrappers and
checks that each one really loaded.

The repository wrappers were written for notebooks and fall back silently when
a model is missing (SCRFD returns no faces, ArcFace returns None, GenD returns
p(Fake)=0.0 for every crop). A monitoring interface must not turn those
fallbacks into findings, so this module inspects each wrapper after loading
and reports the component as *unavailable* with the reason instead.
"""

from __future__ import annotations

import importlib
import os
import sys
import threading
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from . import settings

if str(settings.SRC_DIR) not in sys.path:
    sys.path.insert(0, str(settings.SRC_DIR))


@dataclass
class ComponentStatus:
    key: str
    stage: str
    model: str
    state: str = "not_loaded"  # not_loaded | loading | available | unavailable | disabled
    reason: Optional[str] = None
    details: Dict[str, Any] = field(default_factory=dict)
    requirements: List[str] = field(default_factory=list)
    loaded_at: Optional[float] = None

    def as_dict(self) -> Dict[str, Any]:
        return {
            "key": self.key,
            "stage": self.stage,
            "model": self.model,
            "state": self.state,
            "reason": self.reason,
            "details": self.details,
            "requirements": self.requirements,
            "loaded_at": self.loaded_at,
        }


def _missing_modules(names: List[str]) -> List[str]:
    missing = []
    for n in names:
        try:
            importlib.import_module(n)
        except Exception:
            missing.append(n)
    return missing


def _file_info(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {"path": str(path), "exists": False}
    return {"path": str(path), "exists": True, "size_mb": round(path.stat().st_size / 1e6, 1)}


INSIGHTFACE_HOME = Path(os.environ.get("INSIGHTFACE_HOME", Path.home() / ".insightface"))


class ModelRegistry:
    """Lazily loads each component once and keeps its status."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        pack = settings.SCRFD_CFG.get("model_pack", "buffalo_l")
        self.status: Dict[str, ComponentStatus] = {
            "scrfd": ComponentStatus(
                key="scrfd",
                stage="Face detection",
                model=f"SCRFD 10G KPS ({settings.SCRFD_CFG['model_name']}, InsightFace '{pack}' pack)",
                requirements=["insightface", "onnxruntime", "opencv-python-headless",
                              f"~/.insightface/models/{pack}/{settings.SCRFD_CFG['model_name']} (auto-downloaded from GitHub on first run)"],
            ),
            "arcface": ComponentStatus(
                key="arcface",
                stage="Identity matching",
                model=f"ArcFace ResNet-50 ({settings.ARCFACE_CFG['model_name']}, WebFace600K)",
                requirements=["insightface", "onnxruntime",
                              f"~/.insightface/models/{pack}/{settings.ARCFACE_CFG['model_name']}"],
            ),
            "gend": ComponentStatus(
                key="gend",
                stage="AI alteration analysis",
                model=self._gend_label(),
                requirements=["torch", "transformers", "timm", "safetensors", "huggingface_hub",
                              f"Hugging Face checkpoint {self._gend_repo() or '(unknown backbone)'} plus its backbone weights (~3 GB, downloaded on first run)"],
            ),
        }
        self.scrfd = None
        self.arcface = None
        self.gend = None

    # ------------------------------------------------------------------ GenD helpers
    @staticmethod
    def _gend_repo() -> Optional[str]:
        b = settings.GEND_CFG["available_backbones"].get(settings.GEND_BACKBONE)
        return b["repo_id"] if b else None

    def _gend_label(self) -> str:
        repo = self._gend_repo()
        return f"GenD ({settings.GEND_BACKBONE}: {repo})" if repo else f"GenD (unknown backbone '{settings.GEND_BACKBONE}')"

    # ------------------------------------------------------------------ public
    def snapshot(self) -> Dict[str, Any]:
        return {k: v.as_dict() for k, v in self.status.items()}

    def ensure(self, key: str) -> ComponentStatus:
        with self._lock:
            st = self.status[key]
            if st.state in ("available", "unavailable", "disabled"):
                return st
            st.state = "loading"
            st.reason = None
            try:
                getattr(self, f"_load_{key}")(st)
            except Exception as e:  # never let a loader crash the server
                st.state = "unavailable"
                st.reason = f"{type(e).__name__}: {e}"
                st.details["traceback"] = traceback.format_exc(limit=3)
            st.loaded_at = time.time()
            return st

    def reset(self, key: str) -> None:
        with self._lock:
            st = self.status[key]
            st.state, st.reason, st.details = "not_loaded", None, {}
            setattr(self, key, None)

    # ------------------------------------------------------------------ loaders
    def _load_scrfd(self, st: ComponentStatus) -> None:
        missing = _missing_modules(["insightface", "onnxruntime", "cv2"])
        if missing:
            st.state, st.reason = "unavailable", f"Missing Python packages: {', '.join(missing)}"
            return
        from pipeline.detection.scrfd_detector import SCRFDDetector
        from pipeline.utils.device import get_onnx_providers

        det = SCRFDDetector(
            model_pack=settings.SCRFD_CFG.get("model_pack", "buffalo_l"),
            det_size=tuple(settings.SCRFD_CFG["input_size"]),
            conf_threshold=float(settings.SCRFD_CFG["confidence_threshold"]),
        )
        model_file = INSIGHTFACE_HOME / "models" / settings.SCRFD_CFG.get("model_pack", "buffalo_l") / settings.SCRFD_CFG["model_name"]
        st.details.update({"checkpoint": _file_info(model_file), "providers": get_onnx_providers(),
                           "input_size": settings.SCRFD_CFG["input_size"],
                           "confidence_threshold": settings.SCRFD_CFG["confidence_threshold"]})
        if det._app is None:
            st.state = "unavailable"
            st.reason = ("InsightFace FaceAnalysis could not be initialised (see server log). "
                         "Usually the buffalo_l pack could not be downloaded or onnxruntime failed to load.")
            return
        # Smoke test: a blank frame must run without error (and contain no face).
        det.detect_frame(np.zeros((240, 320, 3), dtype=np.uint8))
        self.scrfd = det
        st.state = "available"

    def _load_arcface(self, st: ComponentStatus) -> None:
        missing = _missing_modules(["insightface", "onnxruntime", "cv2"])
        if missing:
            st.state, st.reason = "unavailable", f"Missing Python packages: {', '.join(missing)}"
            return
        from pipeline.recognition.arcface_encoder import ArcFaceEncoder

        enc = ArcFaceEncoder(model_pack=settings.ARCFACE_CFG.get("model_pack", "buffalo_l"))
        model_file = INSIGHTFACE_HOME / "models" / settings.ARCFACE_CFG.get("model_pack", "buffalo_l") / settings.ARCFACE_CFG["model_name"]
        st.details.update({"checkpoint": _file_info(model_file),
                           "embedding_dimension": settings.ARCFACE_CFG["embedding_dimension"],
                           "metric": "cosine similarity of L2-normalised embeddings",
                           "match_threshold": settings.THRESHOLDS["identity_match"],
                           "uncertain_lower_bound": settings.THRESHOLDS["identity_uncertain_lower"]})
        if enc._rec_model is None:
            st.state = "unavailable"
            st.reason = "ArcFace recognition model could not be loaded from the InsightFace pack (see server log)."
            return
        emb = enc.extract_embedding(np.full((112, 112, 3), 127, dtype=np.uint8))
        if emb is None or emb.shape[0] != int(settings.ARCFACE_CFG["embedding_dimension"]):
            st.state, st.reason = "unavailable", "ArcFace smoke test did not return a 512-d embedding."
            return
        self.arcface = enc
        st.state = "available"

    def _load_gend(self, st: ComponentStatus) -> None:
        if settings.DISABLE_GEND:
            st.state, st.reason = "disabled", "Disabled by FYP_DISABLE_GEND=1."
            return
        repo = self._gend_repo()
        if repo is None:
            st.state, st.reason = "unavailable", f"Backbone '{settings.GEND_BACKBONE}' is not listed in configs/gend.yaml."
            return
        missing = _missing_modules(["torch", "transformers", "timm", "safetensors", "huggingface_hub"])
        if missing:
            st.state, st.reason = "unavailable", f"Missing Python packages: {', '.join(missing)}"
            return

        import torch
        from huggingface_hub import hf_hub_download
        from safetensors.torch import load_file
        from pipeline.forensics.gend_detector import BaseGenDDetector

        try:
            weights_path = hf_hub_download(repo_id=repo, filename="model.safetensors", token=os.environ.get("HF_TOKEN"))
        except Exception as e:
            st.state = "unavailable"
            st.reason = (f"Could not obtain GenD checkpoint '{repo}' from Hugging Face ({type(e).__name__}). "
                         "Check network access to huggingface.co or pre-download it into the HF cache.")
            return

        det = BaseGenDDetector(repo_id=repo, device=os.environ.get("FYP_GEND_DEVICE") or None,
                               decision_threshold=settings.THRESHOLDS["alteration_decision"])
        if det.model is None:
            st.state, st.reason = "unavailable", f"GenD model '{repo}' failed to load (see server log)."
            return

        # Verify every checkpoint tensor landed in the model (the repo loader uses strict=False).
        ckpt = load_file(weights_path)
        model_sd = det.model.state_dict()
        missing_keys = [k for k in model_sd if k not in ckpt]
        unexpected = [k for k in ckpt if k not in model_sd]
        mismatched = [k for k in ckpt if k in model_sd and ckpt[k].numel() != model_sd[k].numel()]
        not_equal = [k for k in ckpt if k in model_sd and ckpt[k].numel() == model_sd[k].numel()
                     and not torch.equal(ckpt[k].reshape(-1).to(model_sd[k].dtype), model_sd[k].reshape(-1).cpu())]
        del ckpt
        st.details.update({
            "hf_repo": repo,
            "backbone_config": getattr(det.model.config, "backbone", None),
            "head": getattr(det.model.config, "head", None),
            "checkpoint": _file_info(Path(weights_path)),
            "device": str(det.device),
            "weights_check": {"model_tensors": len(model_sd), "missing_from_checkpoint": len(missing_keys),
                              "unexpected_in_checkpoint": len(unexpected), "shape_mismatch": len(mismatched),
                              "values_differ": len(not_equal)},
            "crop": f"align_face_gend 5-point alignment, scale {settings.GEND_CFG['preprocessing']['bbox_expansion_factor']}, 224x224",
            "decision_threshold": settings.THRESHOLDS["alteration_decision"],
            "uncertainty_margin": settings.THRESHOLDS["alteration_uncertainty_margin"],
            "aggregation": settings.THRESHOLDS["alteration_aggregation"],
        })
        if missing_keys or unexpected or mismatched or not_equal:
            st.state = "unavailable"
            st.reason = ("GenD weights did not load completely into the model "
                         f"(missing {len(missing_keys)}, unexpected {len(unexpected)}, "
                         f"mismatched {len(mismatched)}, differing {len(not_equal)}); refusing to score. "
                         "For the DINOv3 variant this happens when the gated facebook/dinov3 backbone cannot be "
                         "downloaded and the repository loader substitutes DINOv2.")
            return
        self.gend = det
        st.state = "available"

    # ------------------------------------------------------------------ inference helpers
    def gend_scores(self, crops_bgr: List[np.ndarray], batch_size: int = 8) -> List[float]:
        """p(Fake) per crop. Unlike BaseGenDDetector.predict_crops, errors are raised, never turned into 0.0."""
        import cv2
        import torch
        from PIL import Image

        model = self.gend.model
        fe = model.feature_extractor
        out: List[float] = []
        for i in range(0, len(crops_bgr), batch_size):
            chunk = [Image.fromarray(cv2.cvtColor(c, cv2.COLOR_BGR2RGB)) for c in crops_bgr[i:i + batch_size]]
            x = torch.stack([fe.preprocess(img) for img in chunk]).to(self.gend.device)
            with torch.no_grad():
                logits = model(x)
                if hasattr(logits, "logits"):
                    logits = logits.logits
                probs = torch.softmax(logits.float(), dim=-1)
            if probs.shape[-1] != 2:
                raise RuntimeError(f"GenD returned {probs.shape[-1]} classes; expected 2 (real, fake).")
            out.extend(float(p) for p in probs[:, 1].cpu().numpy())
        return out


registry = ModelRegistry()
