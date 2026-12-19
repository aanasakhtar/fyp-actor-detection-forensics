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
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from . import settings

if str(settings.SRC_DIR) not in sys.path:
    sys.path.insert(0, str(settings.SRC_DIR))


class SkyraInferenceError(RuntimeError):
    """Skyra-RL ran but produced no usable Real/Fake verdict."""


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
                stage="AI alteration analysis (GenD backbone)",
                model=self._gend_label(),
                requirements=["torch", "transformers", "timm", "safetensors", "huggingface_hub",
                              f"Hugging Face checkpoint {self._gend_repo() or '(unknown backbone)'} (DINOv3 blocked)"],
            ),
            "temporal_head": ComponentStatus(
                key="temporal_head",
                stage="Stage-1 Temporal Forensics (P3_Temporal_PE)",
                model=f"TemporalConsistencyHead BiGRU ({settings.TEMPORAL_HEAD_PATH.name}, T* = {settings.THRESHOLDS['stage1_temporal_threshold']:.4f})",
                requirements=["torch", "GenD backbone=perception_encoder (yermandy/GenD_PE_L)",
                              f"{settings.TEMPORAL_HEAD_PATH} (~3.5 MB)"],
            ),
            "skyra": ComponentStatus(
                key="skyra",
                stage="Stage-2 Vision-Language Reasoning (Skyra-RL)",
                model=f"JoeLeelyf/Skyra-RL (7B VLM, {'4-bit NF4' if settings.SKYRA_4BIT else 'FP16'}, {settings.SKYRA_FRAMES} frames, {settings.SKYRA_MAX_TOKENS} tokens)",
                requirements=["CUDA GPU (>=12 GB VRAM)", "transformers>=4.49.0", "qwen-vl-utils",
                              "bitsandbytes", "FYP_ENABLE_SKYRA=1"],
            ),
        }
        self.scrfd = None
        self.arcface = None
        self.gend = None
        self.temporal_head = None
        self.temporal_meta: Dict[str, Any] = {}
        self.skyra = None
        self.remote_stage1_url: Optional[str] = None
        self.remote_stage1_meta: Dict[str, Any] = {}
        self.remote_skyra_url: Optional[str] = None

    @staticmethod
    def _remote_headers() -> Dict[str, str]:
        return {"X-API-Key": settings.REMOTE_API_KEY} if settings.REMOTE_API_KEY else {}

    def _fetch_remote_health(self, base_url: str) -> Dict[str, Any]:
        import requests
        r = requests.get(f"{base_url}/health", headers=self._remote_headers(), timeout=15)
        r.raise_for_status()
        return r.json()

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
            if key == "gend":
                self.remote_stage1_url = None
            elif key == "temporal_head":
                self.temporal_meta = {}
                self.remote_stage1_meta = {}
            elif key == "skyra":
                self.remote_skyra_url = None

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
        if settings.GEND_BACKBONE.lower().strip() in settings.BLOCKED_GEND_BACKBONES:
            st.state = "disabled"
            st.reason = ("GenD DINOv3-L is disabled/blocked in this prototype (gated backbone silently "
                         "falls back to DINOv2 with mismatched tensors). Use perception_encoder or clip_vit_l14.")
            return
        if settings.DISABLE_GEND:
            st.state, st.reason = "disabled", "Disabled by FYP_DISABLE_GEND=1."
            return
        if settings.REMOTE_STAGE1_URL:
            try:
                health = self._fetch_remote_health(settings.REMOTE_STAGE1_URL)
            except Exception as e:
                st.state = "unavailable"
                st.reason = f"Remote Stage-1 server unreachable at '{settings.REMOTE_STAGE1_URL}' ({type(e).__name__}: {e})."
                return
            s1 = health.get("stage1") or {}
            if not s1.get("available"):
                st.state = "unavailable"
                st.reason = s1.get("error") or f"Remote server at '{settings.REMOTE_STAGE1_URL}' has no Stage-1 GenD model loaded."
                return
            self.remote_stage1_url = settings.REMOTE_STAGE1_URL
            st.details.update({
                "mode": "remote_gpu",
                "endpoint": settings.REMOTE_STAGE1_URL,
                "gpu": health.get("gpu", "unknown"),
                "hf_repo": s1.get("gend_repo"),
                "backbone": s1.get("backbone"),
                "decision_threshold": settings.THRESHOLDS["alteration_decision"],
            })
            st.state = "available"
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

    def _load_temporal_head(self, st: ComponentStatus) -> None:
        if settings.DISABLE_TEMPORAL_HEAD:
            st.state, st.reason = "disabled", "Disabled by FYP_DISABLE_TEMPORAL_HEAD=1."
            return
        if settings.REMOTE_STAGE1_URL:
            try:
                health = self._fetch_remote_health(settings.REMOTE_STAGE1_URL)
            except Exception as e:
                st.state = "unavailable"
                st.reason = f"Remote Stage-1 server unreachable at '{settings.REMOTE_STAGE1_URL}' ({type(e).__name__}: {e})."
                return
            s1 = health.get("stage1") or {}
            if not (s1.get("available") and s1.get("temporal_head")):
                st.state = "unavailable"
                st.reason = s1.get("temporal_error") or "Remote GPU server does not have P3_Temporal_PE loaded."
                return
            t_star = float(s1.get("frozen_threshold", 0.9564))
            settings.THRESHOLDS["stage1_temporal_threshold"] = round(t_star, 4)
            self.remote_stage1_url = settings.REMOTE_STAGE1_URL
            self.remote_stage1_meta = dict(s1)
            st.details.update({
                "mode": "remote_gpu",
                "endpoint": settings.REMOTE_STAGE1_URL,
                "gpu": health.get("gpu", "unknown"),
                "arch": s1.get("arch", "TemporalConsistencyHead"),
                "epoch": s1.get("epoch"),
                "frozen_threshold": round(t_star, 5),
            })
            st.state = "available"
            return
        if settings.GEND_BACKBONE.lower().strip() != "perception_encoder":
            st.state = "unavailable"
            st.reason = (f"P3_Temporal_PE requires FYP_GEND_BACKBONE=perception_encoder "
                         f"(currently '{settings.GEND_BACKBONE}').")
            return
        ckpt_path = settings.TEMPORAL_HEAD_PATH
        if not ckpt_path.exists():
            st.state = "unavailable"
            st.reason = f"Temporal head checkpoint not found at '{ckpt_path}'."
            return
        missing = _missing_modules(["torch"])
        if missing:
            st.state, st.reason = "unavailable", f"Missing Python packages: {', '.join(missing)}"
            return

        import torch
        from pipeline.forensics.stage1_heads import NUM_TEMPORAL_CUES, load_head_checkpoint

        dev = str(self.gend.device) if self.gend is not None else ("cuda" if torch.cuda.is_available() else "cpu")
        head, meta = load_head_checkpoint(str(ckpt_path), device=dev)
        emb_dim = int(meta.get("emb_dim", 1024))
        cue_dim = int(meta.get("cue_dim", NUM_TEMPORAL_CUES))
        num_priors = int(meta.get("num_prior_logits", 1))
        with torch.no_grad():
            smoke = head(
                torch.zeros((1, 4, emb_dim), device=dev),
                torch.zeros((1, 4, emb_dim), device=dev),
                torch.zeros((1, 4, cue_dim), device=dev),
                torch.zeros((1, 4, num_priors), device=dev),
                torch.ones((1, 4), device=dev),
                torch.ones((1, 4), dtype=torch.bool, device=dev),
            )
        if not torch.isfinite(smoke).all():
            raise RuntimeError("TemporalConsistencyHead smoke test produced non-finite output.")

        t_star = float(meta.get("frozen_threshold", 0.9564))
        settings.THRESHOLDS["stage1_temporal_threshold"] = round(t_star, 4)
        st.details.update({
            "checkpoint": _file_info(ckpt_path),
            "arch": meta.get("arch", "TemporalConsistencyHead"),
            "emb_dim": emb_dim,
            "cue_dim": cue_dim,
            "num_prior_logits": num_priors,
            "d_model": meta.get("d_model", 256),
            "epoch": meta.get("epoch"),
            "frozen_threshold": round(t_star, 5),
            "val_clean_auroc": meta.get("val_clean_auroc"),
            "val_deg_auroc": meta.get("val_deg_auroc"),
            "device": dev,
        })
        self.temporal_head = head
        self.temporal_meta = meta
        st.state = "available"

    def _load_skyra(self, st: ComponentStatus) -> None:
        if settings.REMOTE_SKYRA_URL and os.environ.get("FYP_ENABLE_SKYRA") != "0":
            try:
                health = self._fetch_remote_health(settings.REMOTE_SKYRA_URL)
            except Exception as e:
                st.state = "unavailable"
                st.reason = f"Remote Skyra-RL server unreachable at '{settings.REMOTE_SKYRA_URL}' ({type(e).__name__}: {e})."
                return
            s2 = health.get("stage2") or {}
            if not s2.get("available"):
                st.state = "unavailable"
                st.reason = s2.get("error") or f"Remote server at '{settings.REMOTE_SKYRA_URL}' has no Skyra-RL model loaded."
                return
            self.remote_skyra_url = settings.REMOTE_SKYRA_URL
            st.details.update({
                "mode": "remote_gpu",
                "endpoint": settings.REMOTE_SKYRA_URL,
                "gpu": health.get("gpu", "unknown"),
                "hf_repo": s2.get("model_id", "JoeLeelyf/Skyra-RL"),
                "load_in_4bit": s2.get("load_in_4bit"),
                "num_frames": s2.get("num_frames"),
                "max_new_tokens": s2.get("max_new_tokens"),
                "threshold": settings.THRESHOLDS["stage2_skyra_threshold"],
            })
            st.state = "available"
            return
        if not settings.ENABLE_SKYRA:
            st.state = "disabled"
            st.reason = ("Disabled by default (set FYP_ENABLE_SKYRA=1 on a >=12 GB CUDA GPU to enable "
                         "Stage-2 Skyra-RL escalation).")
            return
        missing = _missing_modules(["torch", "transformers", "qwen_vl_utils"])
        if missing:
            st.state, st.reason = "unavailable", f"Missing Python packages: {', '.join(missing)}"
            return

        import torch
        if not torch.cuda.is_available():
            st.state = "unavailable"
            st.reason = "Stage-2 Skyra-RL (7B VLM) requires a CUDA GPU (>=12 GB VRAM); none detected."
            return

        from pipeline.forensics.skyra_detector import SKYRA_RL_MODEL_ID, SkyraVideoDetector
        det = SkyraVideoDetector(
            model_id=SKYRA_RL_MODEL_ID,
            backend="transformers",
            load_in_4bit=settings.SKYRA_4BIT,
            num_frames=settings.SKYRA_FRAMES,
            max_new_tokens=settings.SKYRA_MAX_TOKENS,
        )
        if getattr(det, "model", None) is None:
            st.state, st.reason = "unavailable", "Skyra-RL model failed to load (see server log)."
            return
        st.details.update({
            "hf_repo": SKYRA_RL_MODEL_ID,
            "load_in_4bit": settings.SKYRA_4BIT,
            "num_frames": settings.SKYRA_FRAMES,
            "max_new_tokens": settings.SKYRA_MAX_TOKENS,
            "threshold": settings.THRESHOLDS["stage2_skyra_threshold"],
        })
        self.skyra = det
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

    def gend_embeddings_and_scores(self, crops_bgr: List[np.ndarray], batch_size: int = 8) -> Tuple[np.ndarray, List[float]]:
        """Extract [N, D] penultimate embeddings and per-crop p(Fake) probabilities (never silent zeros)."""
        if not crops_bgr:
            return np.zeros((0, 0), dtype=np.float32), []
        embs, probs = self.gend.extract_embeddings_and_probs(crops_bgr, batch_size=batch_size)
        if len(probs) != len(crops_bgr) or embs.shape[0] != len(crops_bgr):
            raise RuntimeError("GenD backbone returned empty/mismatched embeddings during temporal scoring.")
        return embs, [float(p) for p in probs]

    def score_temporal_sequence(
        self,
        pe_embs: np.ndarray,
        pe_probs: List[float],
        bboxes: np.ndarray,
        timestamps: np.ndarray,
        quality_weights: np.ndarray,
    ) -> Tuple[float, float]:
        """Run TemporalConsistencyHead (`P3_Temporal_PE`) over a track's ordered detections."""
        import torch
        from pipeline.forensics.stage1_heads import (
            compute_masked_emb_deltas_torch,
            compute_temporal_cues,
            prob_to_logit,
        )

        T = len(pe_probs)
        if T == 0:
            raise RuntimeError("Cannot run P3_Temporal_PE on an empty sequence.")
        embs_np = np.asarray(pe_embs, dtype=np.float32)
        probs_np = np.asarray(pe_probs, dtype=np.float32)
        bboxes_np = np.asarray(bboxes, dtype=np.float32)
        ts_np = np.asarray(timestamps, dtype=np.float32)
        qw_np = np.asarray(quality_weights, dtype=np.float32)
        vm_np = np.ones((T,), dtype=bool)

        cues_np, _, _ = compute_temporal_cues(
            embs_np,
            np.zeros((T, 0), dtype=np.float32),
            probs_np,
            np.zeros((T,), dtype=np.float32),
            bboxes_np,
            ts_np,
            qw_np,
            vm_np,
        )
        # Match scripts/train_and_eval_adapted_stage1.py::_forward_head_batch("P3_Temporal_PE"):
        # zero out CLIP-specific temporal cue channels [clip_delta_norm=1, clip_cos=3, logit_clip=5, clip_prob_diff=7].
        cues_np[:, [1, 3, 5, 7]] = 0.0
        num_priors = int(getattr(self.temporal_head, "num_prior_logits", 1))
        priors_np = prob_to_logit(probs_np)[:, None]
        if num_priors > 1:
            priors_np = np.repeat(priors_np, num_priors, axis=1)

        dev = next(self.temporal_head.parameters()).device
        embs_t = torch.from_numpy(embs_np).unsqueeze(0).to(dev)
        vm_t = torch.from_numpy(vm_np).unsqueeze(0).to(dev)
        deltas_t = compute_masked_emb_deltas_torch(embs_t, vm_t)
        cues_t = torch.from_numpy(cues_np).unsqueeze(0).to(dev)
        priors_t = torch.from_numpy(priors_np).unsqueeze(0).to(dev)
        qw_t = torch.from_numpy(qw_np).unsqueeze(0).to(dev)

        with torch.no_grad():
            logit = self.temporal_head(embs_t, deltas_t, cues_t, priors_t, qw_t, vm_t).squeeze()
            prob = float(torch.sigmoid(logit).item())

        t_star = float(self.temporal_meta.get("frozen_threshold", settings.THRESHOLDS["stage1_temporal_threshold"]))
        return prob, t_star

    def remote_stage1_score(
        self,
        crops_bgr: List[np.ndarray],
        bboxes: List[List[float]],
        timestamps: List[float],
        quality_weights: List[float],
        use_temporal: bool = True,
    ) -> Dict[str, Any]:
        """Send JPEG-encoded face crops to the remote GPU server for Stage-1 scoring."""
        import base64
        import cv2
        import requests

        encoded: List[str] = []
        for idx, crop in enumerate(crops_bgr):
            ok, buf = cv2.imencode(".jpg", crop, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
            if not ok:
                raise RuntimeError(f"Failed to JPEG-encode face crop {idx} for remote Stage-1.")
            encoded.append(base64.b64encode(buf.tobytes()).decode("ascii"))

        payload = {
            "crops_jpeg_b64": encoded,
            "bboxes": bboxes,
            "timestamps": timestamps,
            "quality_weights": quality_weights,
            "use_temporal": bool(use_temporal),
        }
        r = requests.post(
            f"{self.remote_stage1_url}/stage1/score",
            json=payload,
            headers=self._remote_headers(),
            timeout=settings.REMOTE_STAGE1_TIMEOUT,
        )
        if r.status_code != 200:
            raise RuntimeError(f"Remote Stage-1 returned HTTP {r.status_code}: {r.text[:300]}")
        data = r.json()
        frame_scores = [float(p) for p in data.get("frame_scores", [])]
        if len(frame_scores) != len(crops_bgr):
            raise RuntimeError(
                f"Remote Stage-1 returned {len(frame_scores)} frame scores for {len(crops_bgr)} crops."
            )
        return {
            "frame_scores": frame_scores,
            "temporal_score": float(data["temporal_score"]) if data.get("temporal_score") is not None else None,
            "threshold": float(data.get("threshold", settings.THRESHOLDS["stage1_temporal_threshold"])),
            "used_temporal": bool(data.get("used_temporal", False)),
            "method": str(data.get("method", "P3_Temporal_PE")),
        }

    def skyra_analyze_video(self, video_path: Path) -> Dict[str, Any]:
        """Run Stage-2 Skyra-RL full-scene VLM verification locally or on the remote GPU server.

        SkyraVideoDetector.predict_video returns score 0.50 with verdict "Error" when inference
        fails. That placeholder is not a model output, so it is raised as SkyraInferenceError
        instead of being shown as a Stage-2 result.
        """
        if self.remote_skyra_url:
            import requests
            with open(video_path, "rb") as fh:
                r = requests.post(
                    f"{self.remote_skyra_url}/stage2/skyra",
                    files={"file": (video_path.name, fh, "application/octet-stream")},
                    headers=self._remote_headers(),
                    timeout=settings.REMOTE_SKYRA_TIMEOUT,
                )
            if r.status_code != 200:
                raise SkyraInferenceError(
                    f"Remote Skyra-RL returned HTTP {r.status_code}: {r.text[:300]}"
                )
            res = r.json()
        else:
            res = self.skyra.predict_video(str(video_path))
        verdict = str(res.get("verdict", ""))
        if verdict not in ("Real", "Fake") or "score" not in res:
            raise SkyraInferenceError(
                f"Skyra-RL returned no usable verdict ({verdict or 'none'}): "
                f"{str(res.get('reasoning', ''))[:300]}")
        return {
            "score": float(res["score"]),
            "verdict": verdict,
            "reasoning": str(res.get("reasoning", "")),
            "artifacts": list(res.get("artifacts", [])),
        }

registry = ModelRegistry()
