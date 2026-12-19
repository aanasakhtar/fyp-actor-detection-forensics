"""
Tests for the Remote GPU Forensics Server (`scripts/remote_forensics_server.py`)
and remote GPU client integration in `prototype/backend/models.py` + `analysis.py`.
"""

from __future__ import annotations

import base64
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from scripts.remote_forensics_server import ForensicsServerState, create_app  # noqa: E402
from pipeline.forensics.stage1_heads import TemporalConsistencyHead  # noqa: E402


class _StubGenD:
    def __init__(self, probs_per_call):
        self.probs_per_call = probs_per_call
        self.device = torch.device("cpu")
        self.model = object()

    def extract_embeddings_and_probs(self, crops, batch_size=8):
        n = len(crops)
        embs = np.full((n, 16), 0.25, dtype=np.float32)
        probs = [float(self.probs_per_call(i, n)) for i in range(n)]
        return embs, probs


class _StubSkyra:
    def __init__(self, payload):
        self.payload = payload
        self.model = object()
        self.calls = 0

    def predict_video(self, video_path: str):
        self.calls += 1
        assert Path(video_path).exists()
        return dict(self.payload)


def _encode_dummy_jpeg() -> str:
    import cv2

    img = np.full((64, 64, 3), 128, dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    assert ok
    return base64.b64encode(buf.tobytes()).decode("ascii")


def _build_stub_server(
    api_key: str = "test-secret",
    s1_prob: float = 0.20,
    skyra_payload=None,
    high_s1_logit: float | None = None,
):
    state = ForensicsServerState()
    state.gpu_info = {"cuda_available": True, "device_count": 1, "gpu": "Tesla T4 (stub)"}
    state.gend_backbone = "perception_encoder"
    state.gend_repo = "yermandy/GenD_PE_L"
    state.gend = _StubGenD(lambda i, n: s1_prob)

    head = TemporalConsistencyHead(emb_dim=16, cue_dim=11, num_prior_logits=1, d_model=32)
    with torch.no_grad():
        for p in head.parameters():
            p.zero_()
        if high_s1_logit is not None:
            head.prior_skip.bias.fill_(high_s1_logit)
    head.eval()
    state.temporal_head = head
    state.temporal_meta = {"arch": "TemporalConsistencyHead", "frozen_threshold": 0.9564, "epoch": 1}

    skyra = _StubSkyra(
        skyra_payload
        if skyra_payload is not None
        else {
            "score": 0.95,
            "verdict": "Fake",
            "reasoning": "Synthetic hand morphing detected across frames.",
            "artifacts": [{"type": "Shape Distortion", "time": "[1, 3]", "bbox": "[10, 10, 50, 50]"}],
        }
    )
    state.skyra = skyra
    app = create_app(state=state, api_key=api_key)
    return app, state, skyra


def test_remote_server_health_and_api_key_auth():
    app, _, _ = _build_stub_server(api_key="my-secret")
    client = TestClient(app)

    h = client.get("/health")
    assert h.status_code == 200
    body = h.json()
    assert body["stage1"]["available"] is True
    assert body["stage1"]["temporal_head"] is True
    assert body["stage2"]["available"] is True
    assert body["gpu"] == "Tesla T4 (stub)"

    b64 = _encode_dummy_jpeg()
    # Missing key -> 401
    r_missing = client.post("/stage1/score", json={"crops_jpeg_b64": [b64]})
    assert r_missing.status_code == 401
    # Wrong key -> 401
    r_wrong = client.post("/stage1/score", json={"crops_jpeg_b64": [b64]}, headers={"X-API-Key": "nope"})
    assert r_wrong.status_code == 401
    # Valid key -> 200
    r_ok = client.post(
        "/stage1/score",
        json={
            "crops_jpeg_b64": [b64, b64],
            "bboxes": [[0.2, 0.2, 0.4, 0.5], [0.21, 0.2, 0.4, 0.5]],
            "timestamps": [0.0, 0.5],
            "quality_weights": [0.9, 0.85],
            "use_temporal": True,
        },
        headers={"X-API-Key": "my-secret"},
    )
    assert r_ok.status_code == 200
    out = r_ok.json()
    assert len(out["frame_scores"]) == 2
    assert out["used_temporal"] is True
    assert 0.0 <= out["temporal_score"] <= 1.0
    assert out["threshold"] == pytest.approx(0.9564)


def test_remote_server_skyra_upload_and_error_returns_502():
    app, _, skyra = _build_stub_server(api_key="k1")
    client = TestClient(app)

    r_ok = client.post(
        "/stage2/skyra",
        files={"file": ("clip.mp4", b"fake-mp4-bytes", "video/mp4")},
        headers={"X-API-Key": "k1"},
    )
    assert r_ok.status_code == 200
    data = r_ok.json()
    assert data["verdict"] == "Fake"
    assert data["score"] == pytest.approx(0.95)
    assert len(data["artifacts"]) == 1
    assert skyra.calls == 1

    # When Skyra returns Error / 0.50 placeholder, server must return 502
    app_err, _, _ = _build_stub_server(
        api_key="k1",
        skyra_payload={"score": 0.50, "verdict": "Error", "reasoning": "CUDA OOM", "artifacts": []},
    )
    client_err = TestClient(app_err)
    r_err = client_err.post(
        "/stage2/skyra",
        files={"file": ("clip.mp4", b"fake-mp4-bytes", "video/mp4")},
        headers={"X-API-Key": "k1"},
    )
    assert r_err.status_code == 502
    assert "no usable verdict" in r_err.text


def _patch_requests_to_testclient(monkeypatch, client: TestClient, base_url: str):
    import requests as real_requests

    def _route_path(url: str) -> str:
        assert url.startswith(base_url)
        return url[len(base_url):]

    def fake_get(url, headers=None, timeout=None):
        return client.get(_route_path(url), headers=headers)

    def fake_post(url, json=None, files=None, headers=None, timeout=None):
        return client.post(_route_path(url), json=json, files=files, headers=headers)

    monkeypatch.setattr(real_requests, "get", fake_get)
    monkeypatch.setattr(real_requests, "post", fake_post)


def test_prototype_registry_and_cascade_use_remote_gpu_server(monkeypatch, tmp_path):
    from prototype.backend import models, settings

    base_url = "https://mock-kaggle.trycloudflare.com"
    monkeypatch.setattr(settings, "REMOTE_STAGE1_URL", base_url)
    monkeypatch.setattr(settings, "REMOTE_SKYRA_URL", base_url)
    monkeypatch.setattr(settings, "REMOTE_API_KEY", "secret-123")
    monkeypatch.setattr(settings, "GEND_BACKBONE", "perception_encoder")
    monkeypatch.setattr(settings, "DISABLE_GEND", False)
    monkeypatch.setattr(settings, "DISABLE_TEMPORAL_HEAD", False)
    monkeypatch.setattr(settings, "ENABLE_SKYRA", False)  # remote URL should work without local CUDA flag

    app_exit, _, skyra_exit = _build_stub_server(api_key="secret-123", s1_prob=0.99, high_s1_logit=5.0)
    client_exit = TestClient(app_exit)
    _patch_requests_to_testclient(monkeypatch, client_exit, base_url)

    reg = models.ModelRegistry()
    st_g = reg.ensure("gend")
    st_t = reg.ensure("temporal_head")
    st_s = reg.ensure("skyra")

    assert st_g.state == "available" and st_g.details["mode"] == "remote_gpu"
    assert st_t.state == "available" and st_t.details["mode"] == "remote_gpu"
    assert st_s.state == "available" and st_s.details["mode"] == "remote_gpu"

    # Test Stage-1 remote score (early exit >= 0.9564)
    dummy_crop = np.full((64, 64, 3), 120, dtype=np.uint8)
    s1_out = reg.remote_stage1_score([dummy_crop, dummy_crop], [[0.1, 0.1, 0.5, 0.5]] * 2, [0.0, 0.5], [0.9, 0.9])
    assert s1_out["used_temporal"] is True
    assert s1_out["temporal_score"] >= 0.9564
    assert skyra_exit.calls == 0

    # Test Stage-2 remote call (fake clip rescue)
    vid = tmp_path / "sample.mp4"
    vid.write_bytes(b"video-content")
    s2_out = reg.skyra_analyze_video(vid)
    assert s2_out["verdict"] == "Fake"
    assert s2_out["score"] == pytest.approx(0.95)
    assert skyra_exit.calls == 1

    # Test remote 502 raises SkyraInferenceError cleanly
    app_fail, _, _ = _build_stub_server(
        api_key="secret-123",
        skyra_payload={"score": 0.50, "verdict": "Error", "reasoning": "OOM", "artifacts": []},
    )
    _patch_requests_to_testclient(monkeypatch, TestClient(app_fail), base_url)
    with pytest.raises(models.SkyraInferenceError):
        reg.skyra_analyze_video(vid)


def test_remote_server_blocks_dinov3():
    state = ForensicsServerState()
    state.load_stage1(backbone="dinov3_vitl16")
    assert state.gend is None
    assert "explicitly blocked" in (state.stage1_error or "").lower()


def test_temporal_cue_zeroing_matches_training_forward():
    from scripts.remote_forensics_server import _score_temporal
    from scripts.train_and_eval_adapted_stage1 import _forward_head_batch
    from pipeline.forensics.stage1_heads import compute_temporal_cues, prob_to_logit
    from prototype.backend import models

    torch.manual_seed(7)
    rng = np.random.default_rng(7)
    T, D = 6, 16
    embs = rng.normal(size=(T, D)).astype(np.float32)
    probs = np.array([0.99, 0.25, 0.95, 0.12, 0.88, 0.70], dtype=np.float32)
    bboxes = np.tile([0.5, 0.5, 0.2, 0.3], (T, 1)).astype(np.float32)
    ts = np.arange(T, dtype=np.float32) * 0.1
    qw = np.linspace(0.6, 0.95, T, dtype=np.float32)
    vm = np.ones((T,), dtype=bool)

    head = TemporalConsistencyHead(emb_dim=D, cue_dim=11, num_prior_logits=1, d_model=32)
    head.eval()

    # Reference training forward pass (with non-zero dummy CLIP inputs to ensure zeroing is enforced)
    cues_with_clip, _, _ = compute_temporal_cues(embs, embs, probs, probs, bboxes, ts, qw, vm)
    priors = np.stack([prob_to_logit(probs), prob_to_logit(probs)], axis=-1).astype(np.float32)
    with torch.no_grad():
        train_logit = _forward_head_batch(
            "P3_Temporal_PE",
            head,
            torch.from_numpy(embs).unsqueeze(0),
            torch.from_numpy(embs).unsqueeze(0),
            torch.from_numpy(priors).unsqueeze(0),
            torch.from_numpy(cues_with_clip).unsqueeze(0),
            torch.from_numpy(qw).unsqueeze(0),
            torch.from_numpy(vm).unsqueeze(0),
        ).squeeze()
        expected_prob = float(torch.sigmoid(train_logit).item())

    # Remote server helper must match training bit-for-bit
    state = ForensicsServerState()
    state.temporal_head = head
    state.temporal_meta = {"frozen_threshold": 0.9564}
    remote_prob = _score_temporal(state, embs, probs.tolist(), bboxes, ts, qw)
    assert remote_prob == pytest.approx(expected_prob, abs=1e-6)

    # Local ModelRegistry helper must match training bit-for-bit
    reg = models.ModelRegistry()
    reg.temporal_head = head
    reg.temporal_meta = {"frozen_threshold": 0.9564}
    local_prob, _ = reg.score_temporal_sequence(embs, probs.tolist(), bboxes, ts, qw)
    assert local_prob == pytest.approx(expected_prob, abs=1e-6)


def test_nontemporal_gend_escalates_uncertain_to_skyra_and_exits_on_high_score(tmp_path, monkeypatch):
    """When P3_Temporal_PE is disabled, plain GenD still exits on >decision+margin (0.58) and escalates <=0.58 to Skyra-RL."""
    import cv2
    from pipeline.detection.detection_utils import FaceDetection
    from prototype.backend import analysis, models, settings

    vid = tmp_path / "demo.mp4"
    writer = cv2.VideoWriter(str(vid), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (160, 160))
    for _ in range(10):
        writer.write(np.full((160, 160, 3), 120, dtype=np.uint8))
    writer.release()

    kps = np.array([[55, 60], [105, 60], [80, 82], [62, 108], [98, 108]], dtype=np.float32)
    ref_emb = np.zeros(512, dtype=np.float32)
    ref_emb[0] = 1.0
    actors = [{"id": 1, "name": "Demo Actor", "embeddings": [ref_emb.tolist()]}]

    class _FakeSCRFD:
        def detect_frame(self, img, frame_idx=0, timestamp_sec=0.0):
            return [FaceDetection(frame_idx, timestamp_sec, np.array([35, 35, 125, 130], dtype=np.float32), 0.95, kps.copy())]

    class _FakeArcFace:
        def extract_embedding(self, crop):
            return ref_emb.copy()

    def _run(gend_score: float):
        skyra_calls = []
        reg = models.registry
        reg.scrfd = _FakeSCRFD()
        reg.arcface = _FakeArcFace()
        reg.gend = object()
        reg.temporal_head = None
        reg.skyra = object()
        reg.remote_stage1_url = None
        reg.remote_skyra_url = None
        for k in ("scrfd", "arcface", "gend", "skyra"):
            reg.status[k].state = "available"
        reg.status["temporal_head"].state = "disabled"
        reg.status["temporal_head"].reason = "Disabled by FYP_DISABLE_TEMPORAL_HEAD=1."

        monkeypatch.setattr(settings, "GEND_BACKBONE", "perception_encoder")
        monkeypatch.setattr(models.ModelRegistry, "ensure", lambda self, key: self.status[key])
        monkeypatch.setattr(models.ModelRegistry, "gend_scores", lambda self, crops, batch_size=8: [gend_score] * len(crops))

        def _fake_skyra(self, vp):
            skyra_calls.append(str(vp))
            return {"score": 0.95, "verdict": "Fake", "reasoning": "Full-scene artifact.", "artifacts": []}

        monkeypatch.setattr(models.ModelRegistry, "skyra_analyze_video", _fake_skyra)
        return analysis.analyse_video(vid, actors, 1, lambda *a: None), skyra_calls

    # Case A: clear GenD fake (> 0.55) exits at Stage 1 and skips Skyra-RL
    res_hi, calls_hi = _run(0.78)
    assert calls_hi == []
    alt_hi = res_hi["tracks"][0]["alteration"]
    assert alt_hi["status"] == "possible_alteration"
    assert alt_hi["decided_by"] == "Stage1_GenD (perception_encoder)"

    # Case B: low-confidence/uncertain GenD (<= 0.55) escalates to Skyra-RL and rescues fake
    res_lo, calls_lo = _run(0.30)
    assert len(calls_lo) == 1
    alt_lo = res_lo["tracks"][0]["alteration"]
    assert alt_lo["status"] == "possible_alteration"
    assert alt_lo["decided_by"] == "Stage2_Skyra_Rescue"
    assert "-> Skyra-RL" in alt_lo["method"]
    expected_thr_hi = float(settings.THRESHOLDS["alteration_decision"]) + float(settings.THRESHOLDS["alteration_uncertainty_margin"])
    assert alt_lo["stage1_threshold"] == pytest.approx(expected_thr_hi)


def test_overall_outcome_prefers_possible_match_over_uncertain():
    from prototype.backend.analysis import _overall_outcome

    tracks_mixed = [
        {"identity": {"status": "possible_match"}, "alteration": {"status": "no_alteration_indicated"}},
        {"identity": {"status": "uncertain"}, "alteration": {"status": "possible_alteration"}},
        {"identity": {"status": "no_match"}, "alteration": {"status": "not_assessed"}},
    ]
    assert _overall_outcome(tracks_mixed, identity_ok=True) == {
        "identity": "possible_match",
        "alteration": "no_alteration_indicated",
    }

    tracks_uncertain_only = [
        {"identity": {"status": "uncertain"}, "alteration": {"status": "possible_alteration"}},
        {"identity": {"status": "no_match"}, "alteration": {"status": "not_assessed"}},
    ]
    assert _overall_outcome(tracks_uncertain_only, identity_ok=True) == {
        "identity": "uncertain",
        "alteration": "possible_alteration",
    }


def test_video_level_stage1_exit_skips_stage2_for_secondary_tracks(tmp_path, monkeypatch):
    """If a matched actor track already exits Stage 1 as FAKE, do not call Skyra-RL for a leftover 1-frame side track."""
    import cv2
    from pipeline.detection.detection_utils import FaceDetection
    from prototype.backend import analysis, models, settings

    vid = tmp_path / "multi_track.mp4"
    writer = cv2.VideoWriter(str(vid), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (240, 160))
    for _ in range(8):
        writer.write(np.full((160, 240, 3), 120, dtype=np.uint8))
    writer.release()

    kps_l = np.array([[45, 60], [85, 60], [65, 82], [50, 108], [80, 108]], dtype=np.float32)
    kps_r = np.array([[155, 60], [195, 60], [175, 82], [160, 108], [190, 108]], dtype=np.float32)
    ref_emb = np.zeros(512, dtype=np.float32)
    ref_emb[0] = 1.0
    actors = [{"id": 1, "name": "Demo Actor", "embeddings": [ref_emb.tolist()]}]

    class _TwoTrackSCRFD:
        def detect_frame(self, img, frame_idx=0, timestamp_sec=0.0):
            dets = [FaceDetection(frame_idx, timestamp_sec, np.array([25, 35, 105, 130], dtype=np.float32), 0.95, kps_l.copy())]
            if frame_idx == 0:
                dets.append(FaceDetection(frame_idx, timestamp_sec, np.array([135, 35, 215, 130], dtype=np.float32), 0.90, kps_r.copy()))
            return dets

    class _FakeArcFace:
        def extract_embedding(self, crop):
            return ref_emb.copy()

    skyra_calls = []
    reg = models.registry
    reg.scrfd = _TwoTrackSCRFD()
    reg.arcface = _FakeArcFace()
    reg.gend = object()
    reg.temporal_head = None
    reg.skyra = object()
    reg.remote_stage1_url = None
    reg.remote_skyra_url = None
    for k in ("scrfd", "arcface", "gend", "skyra"):
        reg.status[k].state = "available"
    reg.status["temporal_head"].state = "disabled"

    monkeypatch.setattr(settings, "GEND_BACKBONE", "perception_encoder")
    monkeypatch.setattr(models.ModelRegistry, "ensure", lambda self, key: self.status[key])
    # First track (multiple frames) scores 0.85 (FAKE exit); second 1-frame track scores 0.05 (would escalate alone).
    monkeypatch.setattr(
        models.ModelRegistry,
        "gend_scores",
        lambda self, crops, batch_size=8: ([0.85] * len(crops)) if len(crops) > 1 else [0.05],
    )
    monkeypatch.setattr(
        models.ModelRegistry,
        "skyra_analyze_video",
        lambda self, vp: skyra_calls.append(str(vp)) or {"score": 0.004, "verdict": "Real", "reasoning": "", "artifacts": []},
    )

    res = analysis.analyse_video(vid, actors, 1, lambda *a: None)
    assert skyra_calls == []
    assert res["stage2_video_result"] is None
    assert res["outcome"] == {"identity": "possible_match", "alteration": "possible_alteration"}
    assert all(t["alteration"].get("decided_by") != "Pending_Stage2_Skyra" for t in res["tracks"])
