"""
Remote GPU Forensics Inference Server for Kaggle T4 / CUDA hosts.

Serves BOTH heavy stages of the hybrid FYP forensic cascade over HTTP so a
CPU-only laptop running `prototype/` (UI + yt-dlp YouTube link intake + local
upload + SCRFD + ArcFace) can offload GPU inference to Kaggle via a
`cloudflared` HTTPS tunnel:

  - GET  /health        Health + loaded Stage-1 / Stage-2 capability summary.
  - POST /stage1/score  Frozen GenD (PE-L) + P3_Temporal_PE (BiGRU) over
                        base64-encoded JPEG face crops.
  - POST /stage2/skyra  Selective Skyra-RL (7B VLM, 4-bit NF4) over an
                        uploaded video file.

Usage (Kaggle T4 interactive session):
  python scripts/remote_forensics_server.py --host 0.0.0.0 --port 8001

Optional API key protection:
  Set FYP_REMOTE_API_KEY=<secret> (or --api-key <secret>). Clients send it in
  the `X-API-Key` header.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import glob
import os
import secrets
import shutil
import sys
import tempfile
import threading
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from fastapi import Depends, FastAPI, File, Header, HTTPException, UploadFile
from pydantic import BaseModel, Field

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

BLOCKED_GEND_BACKBONES = {"dinov3_vitl16", "dinov3"}
DEFAULT_STAGE1_THRESHOLD = 0.9564


def _gpu_summary() -> Dict[str, Any]:
    try:
        import torch
        if torch.cuda.is_available():
            names = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
            return {
                "cuda_available": True,
                "device_count": len(names),
                "gpu": ", ".join(names),
            }
    except Exception:
        pass
    return {"cuda_available": False, "device_count": 0, "gpu": "CPU"}


def discover_temporal_head_path(explicit: Optional[str] = None) -> Optional[Path]:
    """Locate `p3_temporal_pe.pt` locally, inside /kaggle/input, or inside a results zip."""
    candidates: List[Path] = []
    if explicit:
        candidates.append(Path(explicit).expanduser())
    env_p = os.environ.get("FYP_TEMPORAL_HEAD_PATH", "").strip()
    if env_p:
        candidates.append(Path(env_p).expanduser())
    candidates.append(REPO_ROOT / "weights" / "p3_temporal_pe.pt")

    for p in candidates:
        if p.is_file():
            return p

    # Kaggle unpacked dataset lookup
    for m in sorted(glob.glob("/kaggle/input/**/p3_temporal_pe.pt", recursive=True)):
        return Path(m)

    # Kaggle zip lookup (e.g., phase_a_100x_outputs.zip)
    for zpath in sorted(glob.glob("/kaggle/input/**/*.zip", recursive=True)):
        try:
            with zipfile.ZipFile(zpath, "r") as zf:
                for name in zf.namelist():
                    if name.endswith("p3_temporal_pe.pt"):
                        dest = REPO_ROOT / "weights" / "p3_temporal_pe.pt"
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        with zf.open(name) as src, open(dest, "wb") as out:
                            shutil.copyfileobj(src, out)
                        return dest
        except Exception:
            continue
    return None


class ForensicsServerState:
    """Holds loaded Stage-1 and Stage-2 detectors behind a single GPU lock."""

    def __init__(self) -> None:
        self.gpu_lock = threading.Lock()
        self.gpu_info = _gpu_summary()

        self.gend_backbone = "perception_encoder"
        self.gend_repo: Optional[str] = None
        self.gend: Any = None
        self.stage1_error: Optional[str] = None

        self.temporal_head: Any = None
        self.temporal_meta: Dict[str, Any] = {}
        self.temporal_error: Optional[str] = None

        self.skyra: Any = None
        self.skyra_model_id: str = "JoeLeelyf/Skyra-RL"
        self.skyra_load_in_4bit: bool = True
        self.skyra_num_frames: int = 16
        self.skyra_max_tokens: int = 1024
        self.stage2_error: Optional[str] = None

    def load_stage1(
        self,
        backbone: str = "perception_encoder",
        temporal_head_path: Optional[str] = None,
        disable_temporal_head: bool = False,
    ) -> None:
        norm_bb = backbone.lower().strip()
        if norm_bb in BLOCKED_GEND_BACKBONES:
            self.stage1_error = (
                f"Backbone '{backbone}' is explicitly blocked (DINOv3 falls back to "
                "DINOv2 with mismatched tensors). Use 'perception_encoder' or 'clip_vit_l14'."
            )
            return

        import yaml
        from pipeline.forensics.gend_detector import BaseGenDDetector

        with open(REPO_ROOT / "configs" / "gend.yaml", "r", encoding="utf-8") as f:
            gend_cfg = yaml.safe_load(f)["gend"]
        entry = gend_cfg["available_backbones"].get(norm_bb)
        if not entry:
            self.stage1_error = f"Unknown GenD backbone '{backbone}'."
            return

        self.gend_backbone = norm_bb
        self.gend_repo = str(entry["repo_id"])
        print(f"[RemoteServer] Loading Stage-1 GenD '{self.gend_repo}' ...", flush=True)
        det = BaseGenDDetector(repo_id=self.gend_repo, decision_threshold=0.50)
        if getattr(det, "model", None) is None:
            self.stage1_error = f"Failed to load GenD model '{self.gend_repo}'."
            return
        self.gend = det
        print(f"[RemoteServer] GenD '{self.gend_repo}' ready on {det.device}.", flush=True)

        if disable_temporal_head:
            self.temporal_error = "Disabled by flag."
            return
        if norm_bb != "perception_encoder":
            self.temporal_error = f"P3_Temporal_PE requires perception_encoder (got {norm_bb})."
            return

        ckpt_path = discover_temporal_head_path(temporal_head_path)
        if ckpt_path is None:
            self.temporal_error = "p3_temporal_pe.pt not found."
            print("[RemoteServer] WARNING: p3_temporal_pe.pt not found; Stage 1 will fall back to frame scores.", flush=True)
            return

        import torch
        from pipeline.forensics.stage1_heads import NUM_TEMPORAL_CUES, load_head_checkpoint

        dev = str(det.device)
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
            self.temporal_error = "TemporalConsistencyHead smoke test returned non-finite output."
            return
        self.temporal_head = head
        self.temporal_meta = dict(meta)
        t_star = float(meta.get("frozen_threshold", DEFAULT_STAGE1_THRESHOLD))
        print(
            f"[RemoteServer] P3_Temporal_PE loaded from '{ckpt_path}' (T*={t_star:.4f}, epoch={meta.get('epoch')}).",
            flush=True,
        )

    def load_stage2(
        self,
        model_id: str = "JoeLeelyf/Skyra-RL",
        load_in_4bit: bool = True,
        num_frames: int = 16,
        max_new_tokens: int = 1024,
    ) -> None:
        from pipeline.forensics.skyra_detector import SkyraVideoDetector

        self.skyra_model_id = model_id
        self.skyra_load_in_4bit = bool(load_in_4bit)
        self.skyra_num_frames = int(num_frames)
        self.skyra_max_tokens = int(max_new_tokens)

        print(
            f"[RemoteServer] Loading Stage-2 Skyra-RL '{model_id}' "
            f"(4bit={self.skyra_load_in_4bit}, frames={self.skyra_num_frames}, max_tokens={self.skyra_max_tokens}) ...",
            flush=True,
        )
        det = SkyraVideoDetector(
            model_id=model_id,
            backend="transformers",
            load_in_4bit=self.skyra_load_in_4bit,
            num_frames=self.skyra_num_frames,
            max_new_tokens=self.skyra_max_tokens,
        )
        if getattr(det, "model", None) is None:
            self.stage2_error = f"SkyraVideoDetector failed to load '{model_id}'."
            return
        self.skyra = det
        print(f"[RemoteServer] Skyra-RL '{model_id}' ready.", flush=True)

    def health_payload(self) -> Dict[str, Any]:
        t_star = float(self.temporal_meta.get("frozen_threshold", DEFAULT_STAGE1_THRESHOLD))
        return {
            "status": "ok",
            "gpu": self.gpu_info.get("gpu", "CPU"),
            "cuda_available": bool(self.gpu_info.get("cuda_available", False)),
            "stage1": {
                "available": self.gend is not None,
                "backbone": self.gend_backbone,
                "gend_repo": self.gend_repo,
                "temporal_head": self.temporal_head is not None,
                "frozen_threshold": round(t_star, 5),
                "epoch": self.temporal_meta.get("epoch"),
                "arch": self.temporal_meta.get("arch", "TemporalConsistencyHead") if self.temporal_head is not None else None,
                "error": self.stage1_error,
                "temporal_error": self.temporal_error,
            },
            "stage2": {
                "available": self.skyra is not None,
                "model_id": self.skyra_model_id,
                "load_in_4bit": self.skyra_load_in_4bit,
                "num_frames": self.skyra_num_frames,
                "max_new_tokens": self.skyra_max_tokens,
                "error": self.stage2_error,
            },
        }


class Stage1ScoreRequest(BaseModel):
    crops_jpeg_b64: List[str] = Field(..., min_length=1)
    bboxes: List[List[float]] = Field(default_factory=list)
    timestamps: List[float] = Field(default_factory=list)
    quality_weights: List[float] = Field(default_factory=list)
    use_temporal: bool = True


def _decode_b64_crops(crops_b64: List[str]) -> List[np.ndarray]:
    import cv2

    crops: List[np.ndarray] = []
    for idx, b64_str in enumerate(crops_b64):
        try:
            raw = base64.b64decode(b64_str)
            arr = np.frombuffer(raw, dtype=np.uint8)
            img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        except Exception as e:
            raise HTTPException(400, f"Invalid base64 image at index {idx}: {e}")
        if img is None or img.size == 0:
            raise HTTPException(400, f"Could not decode JPEG crop at index {idx}.")
        crops.append(img)
    return crops


def _score_temporal(
    state: ForensicsServerState,
    pe_embs: np.ndarray,
    pe_probs: List[float],
    bboxes: np.ndarray,
    timestamps: np.ndarray,
    quality_weights: np.ndarray,
) -> float:
    import torch
    from pipeline.forensics.stage1_heads import (
        compute_masked_emb_deltas_torch,
        compute_temporal_cues,
        prob_to_logit,
    )

    seq_len = len(pe_probs)
    embs_np = np.asarray(pe_embs, dtype=np.float32)
    probs_np = np.asarray(pe_probs, dtype=np.float32)
    vm_np = np.ones((seq_len,), dtype=bool)
    cues_np, _, _ = compute_temporal_cues(
        embs_np,
        np.zeros((seq_len, 0), dtype=np.float32),
        probs_np,
        np.zeros((seq_len,), dtype=np.float32),
        bboxes,
        timestamps,
        quality_weights,
        vm_np,
    )
    # Match scripts/train_and_eval_adapted_stage1.py::_forward_head_batch("P3_Temporal_PE"):
    # zero out CLIP-specific temporal cue channels [clip_delta_norm=1, clip_cos=3, logit_clip=5, clip_prob_diff=7].
    cues_np[:, [1, 3, 5, 7]] = 0.0
    num_priors = int(getattr(state.temporal_head, "num_prior_logits", 1))
    priors_np = prob_to_logit(probs_np)[:, None]
    if num_priors > 1:
        priors_np = np.repeat(priors_np, num_priors, axis=1)

    dev = next(state.temporal_head.parameters()).device
    embs_t = torch.from_numpy(embs_np).unsqueeze(0).to(dev)
    vm_t = torch.from_numpy(vm_np).unsqueeze(0).to(dev)
    deltas_t = compute_masked_emb_deltas_torch(embs_t, vm_t)
    cues_t = torch.from_numpy(cues_np).unsqueeze(0).to(dev)
    priors_t = torch.from_numpy(priors_np).unsqueeze(0).to(dev)
    qw_t = torch.from_numpy(quality_weights).unsqueeze(0).to(dev)

    with torch.no_grad():
        logit = state.temporal_head(embs_t, deltas_t, cues_t, priors_t, qw_t, vm_t).squeeze()
        return float(torch.sigmoid(logit).item())


def create_app(
    state: Optional[ForensicsServerState] = None,
    api_key: Optional[str] = None,
) -> FastAPI:
    srv_state = state if state is not None else ForensicsServerState()
    expected_key = (api_key if api_key is not None else os.environ.get("FYP_REMOTE_API_KEY", "")).strip()

    app = FastAPI(title="FYP Remote GPU Forensics Server", version="1.0.0")

    def verify_api_key(x_api_key: Optional[str] = Header(default=None, alias="X-API-Key")) -> None:
        if not expected_key:
            return
        if not x_api_key or not secrets.compare_digest(x_api_key.strip(), expected_key):
            raise HTTPException(401, "Invalid or missing X-API-Key header.")

    @app.get("/health")
    def health() -> Dict[str, Any]:
        return srv_state.health_payload()

    @app.post("/stage1/score", dependencies=[Depends(verify_api_key)])
    def stage1_score(req: Stage1ScoreRequest) -> Dict[str, Any]:
        if srv_state.gend is None:
            raise HTTPException(503, srv_state.stage1_error or "Stage-1 GenD model is not loaded.")

        crops = _decode_b64_crops(req.crops_jpeg_b64)
        n = len(crops)
        if req.bboxes and len(req.bboxes) != n:
            raise HTTPException(400, f"Expected {n} bboxes, got {len(req.bboxes)}.")
        if req.timestamps and len(req.timestamps) != n:
            raise HTTPException(400, f"Expected {n} timestamps, got {len(req.timestamps)}.")
        if req.quality_weights and len(req.quality_weights) != n:
            raise HTTPException(400, f"Expected {n} quality_weights, got {len(req.quality_weights)}.")

        bboxes_np = np.asarray(req.bboxes, dtype=np.float32) if req.bboxes else np.zeros((n, 4), dtype=np.float32)
        ts_np = np.asarray(req.timestamps, dtype=np.float32) if req.timestamps else np.arange(n, dtype=np.float32)
        qw_np = np.asarray(req.quality_weights, dtype=np.float32) if req.quality_weights else np.ones((n,), dtype=np.float32)

        with srv_state.gpu_lock:
            embs, probs = srv_state.gend.extract_embeddings_and_probs(crops, batch_size=8)
            if len(probs) != n or embs.shape[0] != n:
                raise HTTPException(500, "GenD backbone returned empty or mismatched embeddings/scores.")
            frame_scores = [float(p) for p in probs]

            use_temp = bool(req.use_temporal and srv_state.temporal_head is not None)
            if use_temp:
                p_s1 = _score_temporal(srv_state, embs, frame_scores, bboxes_np, ts_np, qw_np)
                t_star = float(srv_state.temporal_meta.get("frozen_threshold", DEFAULT_STAGE1_THRESHOLD))
                return {
                    "frame_scores": frame_scores,
                    "temporal_score": p_s1,
                    "threshold": t_star,
                    "method": "P3_Temporal_PE",
                    "used_temporal": True,
                }

        return {
            "frame_scores": frame_scores,
            "temporal_score": None,
            "threshold": 0.50,
            "method": f"GenD ({srv_state.gend_backbone})",
            "used_temporal": False,
        }

    @app.post("/stage2/skyra", dependencies=[Depends(verify_api_key)])
    async def stage2_skyra(file: UploadFile = File(...)) -> Dict[str, Any]:
        if srv_state.skyra is None:
            raise HTTPException(503, srv_state.stage2_error or "Stage-2 Skyra-RL model is not loaded.")

        suffix = Path(file.filename or "video.mp4").suffix.lower() or ".mp4"
        tmp_path = None
        try:
            with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
                tmp_path = tmp.name
                while chunk := await file.read(1 << 20):
                    tmp.write(chunk)
            def _run_skyra() -> Dict[str, Any]:
                with srv_state.gpu_lock:
                    return srv_state.skyra.predict_video(tmp_path)

            res = await asyncio.to_thread(_run_skyra)
        except Exception as e:
            raise HTTPException(502, f"Skyra-RL inference failed: {type(e).__name__}: {e}")
        finally:
            if tmp_path and os.path.exists(tmp_path):
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass

        verdict = str(res.get("verdict", ""))
        if verdict not in ("Real", "Fake") or "score" not in res:
            detail = str(res.get("reasoning", ""))[:300]
            raise HTTPException(
                502,
                f"Skyra-RL returned no usable verdict ({verdict or 'none'}): {detail}",
            )
        return {
            "score": float(res["score"]),
            "verdict": verdict,
            "reasoning": str(res.get("reasoning", "")),
            "artifacts": list(res.get("artifacts", [])),
        }

    return app


def main() -> None:
    import uvicorn

    parser = argparse.ArgumentParser(description="FYP Remote GPU Forensics Server (Stage 1 + Stage 2)")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8001)
    parser.add_argument("--api-key", default=os.environ.get("FYP_REMOTE_API_KEY", ""))
    parser.add_argument("--backbone", default=os.environ.get("FYP_GEND_BACKBONE", "perception_encoder"))
    parser.add_argument("--temporal-head-path", default=os.environ.get("FYP_TEMPORAL_HEAD_PATH", ""))
    parser.add_argument("--disable-temporal-head", action="store_true")
    parser.add_argument("--skip-stage1", action="store_true")
    parser.add_argument("--skip-stage2", action="store_true")
    parser.add_argument("--skyra-model-id", default="JoeLeelyf/Skyra-RL")
    parser.add_argument("--skyra-frames", type=int, default=int(os.environ.get("FYP_SKYRA_FRAMES", "16")))
    parser.add_argument("--skyra-max-tokens", type=int, default=int(os.environ.get("FYP_SKYRA_MAX_TOKENS", "1024")))
    parser.add_argument("--no-4bit", action="store_true")
    args = parser.parse_args()

    state = ForensicsServerState()
    if not args.skip_stage1:
        state.load_stage1(
            backbone=args.backbone,
            temporal_head_path=args.temporal_head_path or None,
            disable_temporal_head=args.disable_temporal_head,
        )
    if not args.skip_stage2:
        state.load_stage2(
            model_id=args.skyra_model_id,
            load_in_4bit=not args.no_4bit,
            num_frames=args.skyra_frames,
            max_new_tokens=args.skyra_max_tokens,
        )

    app = create_app(state=state, api_key=args.api_key)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
