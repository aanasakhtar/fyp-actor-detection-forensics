"""
Prototype tests that do not need model weights.

Run from the repository root:
    PYTHONPATH=. pytest prototype/tests -q
"""

import json
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("FYP_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("FYP_INGEST_ROOTS", str(tmp_path / "incoming"))
    for m in [m for m in sys.modules if m.startswith("prototype")]:
        del sys.modules[m]
    from prototype.backend import models
    # Do not load real models in unit tests.
    monkeypatch.setattr(models.ModelRegistry, "ensure", lambda self, key: self.status[key])
    from fastapi.testclient import TestClient
    from prototype.backend.app import app
    from prototype.backend.worker import worker
    monkeypatch.setattr(worker, "start", lambda: None)
    with TestClient(app) as c:
        yield c, tmp_path


def test_labels_follow_repository_thresholds():
    from prototype.backend import analysis, settings
    T = settings.THRESHOLDS
    assert analysis.identity_label(T["identity_match"]) == "possible_match"
    assert analysis.identity_label(T["identity_uncertain_lower"]) == "uncertain"
    assert analysis.identity_label(T["identity_uncertain_lower"] - 0.01) == "no_match"
    assert analysis.identity_label(None) == "not_assessed"
    thr, m = T["alteration_decision"], T["alteration_uncertainty_margin"]
    assert analysis.alteration_label(thr) == "uncertain"
    assert analysis.alteration_label(thr + m + 0.01) == "possible_alteration"
    assert analysis.alteration_label(thr - m - 0.01) == "no_alteration_indicated"
    assert analysis.alteration_label(None) == "not_assessed"


def test_seeded_marketplace_and_terms(client):
    c, _ = client
    actors = c.get("/api/actors").json()
    assert len(actors) == 3 and all(a["is_sample"] for a in actors)
    a = c.get(f"/api/actors/{actors[0]['id']}").json()
    assert any(l["kind"] == "agreement" for l in a["licences"])
    r = c.post(f"/api/actors/{a['id']}/requests", json={"producer": "P", "production": "X"}).json()
    assert r["requests"][0]["status"] == "submitted"


def test_ingest_refuses_paths_outside_roots(client):
    c, tmp = client
    r = c.post("/api/ingest", json={"media_path": "/etc/hosts"})
    assert r.status_code == 400 and "allowed ingest root" in r.json()["detail"]


def test_ingest_queues_job_with_metadata(client):
    c, tmp = client
    (tmp / "incoming").mkdir(exist_ok=True)
    f = tmp / "incoming" / "clip.mp4"
    f.write_bytes(b"not really a video")
    r = c.post("/api/ingest", json={"media_path": str(f), "source_id": "x:1", "source_url": "https://e.x/1",
                                    "title": "T", "publisher": "Pub", "discovery_query": "q",
                                    "adapter_name": "test", "actor_ids": [1]})
    assert r.status_code == 200, r.text
    job = c.get(f"/api/jobs/{r.json()['job_id']}").json()
    assert job["status"] == "queued"
    assert job["video"]["publisher"] == "Pub" and job["video"]["origin"] == "adapter"
    assert job["result"] is None  # nothing is shown until the pipeline runs


def test_upload_requires_permission_confirmation(client):
    c, _ = client
    r = c.post("/api/videos", files={"file": ("v.mp4", b"x", "video/mp4")}, data={"actor_ids": "1"})
    assert r.status_code == 400


def test_reference_requires_approval(client):
    c, _ = client
    r = c.post("/api/actors/1/references", files={"files": ("a.jpg", b"x", "image/jpeg")})
    assert r.status_code == 400


def test_review_history_recorded(client):
    c, tmp = client
    (tmp / "incoming").mkdir(exist_ok=True)
    f = tmp / "incoming" / "clip.mp4"
    f.write_bytes(b"x")
    jid = c.post("/api/ingest", json={"media_path": str(f)}).json()["job_id"]
    j = c.post(f"/api/jobs/{jid}/review", json={"review_status": "follow_up", "reviewer": "R", "note": "check"}).json()
    assert j["review_status"] == "follow_up" and j["review_events"][0]["note"] == "check"


def test_unavailable_detector_produces_no_findings(tmp_path, monkeypatch):
    """If SCRFD is unavailable the result has no tracks and states the limitation."""
    monkeypatch.setenv("FYP_DATA_DIR", str(tmp_path / "data"))
    for m in [m for m in sys.modules if m.startswith("prototype")]:
        del sys.modules[m]
    import numpy as np
    import cv2
    from prototype.backend import analysis, models
    vid = tmp_path / "v.mp4"
    w = cv2.VideoWriter(str(vid), cv2.VideoWriter_fourcc(*"mp4v"), 10, (64, 64))
    for _ in range(20):
        w.write(np.zeros((64, 64, 3), np.uint8))
    w.release()

    def fake_ensure(self, key):
        st = self.status[key]
        st.state, st.reason = "unavailable", "test: model files missing"
        return st
    monkeypatch.setattr(models.ModelRegistry, "ensure", fake_ensure)
    res = analysis.analyse_video(vid, [], 1, lambda *a: None)
    assert res["tracks"] == [] and res["faces_detected"] is None
    assert "Face detection unavailable" in res["limitations"][0]


def test_dinov3_backbone_is_blocked_without_loading(tmp_path, monkeypatch):
    monkeypatch.setenv("FYP_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("FYP_GEND_BACKBONE", "dinov3_vitl16")
    for m in [m for m in sys.modules if m.startswith("prototype")]:
        del sys.modules[m]
    from prototype.backend import models

    st = models.registry.ensure("gend")
    assert st.state == "disabled"
    assert "dinov3" in (st.reason or "").lower()
    assert models.registry.gend is None


def test_temporal_head_checkpoint_load_and_score(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    import numpy as np
    from pipeline.forensics.stage1_heads import NUM_TEMPORAL_CUES, TemporalConsistencyHead, save_head_checkpoint

    head = TemporalConsistencyHead(emb_dim=16, cue_dim=NUM_TEMPORAL_CUES, num_prior_logits=1, d_model=32, dropout=0.1)
    ckpt = tmp_path / "p3_synth.pt"
    save_head_checkpoint(
        str(ckpt),
        head,
        {
            "arch": "TemporalConsistencyHead",
            "emb_dim": 16,
            "cue_dim": NUM_TEMPORAL_CUES,
            "num_prior_logits": 1,
            "d_model": 32,
            "dropout": 0.1,
            "frozen_threshold": 0.91234,
        },
    )
    monkeypatch.setenv("FYP_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("FYP_TEMPORAL_HEAD_PATH", str(ckpt))
    monkeypatch.setenv("FYP_GEND_BACKBONE", "perception_encoder")
    for m in [m for m in sys.modules if m.startswith("prototype")]:
        del sys.modules[m]
    from prototype.backend import models

    st = models.registry.ensure("temporal_head")
    assert st.state == "available", st.reason
    assert abs(st.details["frozen_threshold"] - 0.91234) < 1e-4

    prob, thr = models.registry.score_temporal_sequence(
        pe_embs=np.random.default_rng(7).normal(size=(5, 16)).astype(np.float32),
        pe_probs=[0.2, 0.4, 0.8, 0.9, 0.95],
        bboxes=np.tile(np.array([[0.5, 0.5, 0.3, 0.3]], dtype=np.float32), (5, 1)),
        timestamps=np.arange(5, dtype=np.float32) * 0.5,
        quality_weights=np.ones((5,), dtype=np.float32),
    )
    assert 0.0 <= prob <= 1.0
    assert abs(thr - 0.91234) < 1e-4

    real_ckpt = ROOT / "weights" / "p3_temporal_pe.pt"
    if real_ckpt.exists():
        monkeypatch.setenv("FYP_TEMPORAL_HEAD_PATH", str(real_ckpt))
        for m in [m for m in sys.modules if m.startswith("prototype")]:
            del sys.modules[m]
        from prototype.backend import models as models_real
        st_real = models_real.registry.ensure("temporal_head")
        assert st_real.state == "available", st_real.reason
        assert st_real.details["emb_dim"] == 1024


def test_reid_track_merge_combines_split_tracks():
    import numpy as np
    from prototype.backend import analysis

    e_actor1 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    e_actor2 = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
    tracks = {
        1: {"track_id": 1, "detections": [{"frame_index": 0, "det_conf": 0.9, "track_id": 1, "embedding": e_actor1}]},
        2: {"track_id": 2, "detections": [{"frame_index": 4, "det_conf": 0.95, "track_id": 2, "embedding": e_actor1}]},
        3: {"track_id": 3, "detections": [{"frame_index": 8, "det_conf": 0.92, "track_id": 3, "embedding": e_actor2}]},
    }
    merges = analysis._merge_reid_tracks(tracks, merge_threshold=0.55)
    assert merges == 1
    assert set(tracks.keys()) == {1, 3}
    assert [d["frame_index"] for d in tracks[1]["detections"]] == [0, 4]


def test_hybrid_cascade_stage1_exit_and_stage2_rescue(tmp_path, monkeypatch):
    import numpy as np
    import cv2
    from pipeline.detection.detection_utils import FaceDetection

    monkeypatch.setenv("FYP_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("FYP_GEND_BACKBONE", "perception_encoder")
    for m in [m for m in sys.modules if m.startswith("prototype")]:
        del sys.modules[m]
    from prototype.backend import analysis, models

    vid = tmp_path / "clip.mp4"
    w = cv2.VideoWriter(str(vid), cv2.VideoWriter_fourcc(*"mp4v"), 4, (160, 160))
    for _ in range(8):
        w.write(np.full((160, 160, 3), 128, dtype=np.uint8))
    w.release()

    kps = np.array([[55, 65], [105, 65], [80, 90], [60, 115], [100, 115]], dtype=np.float32)
    ref_emb = np.ones((512,), dtype=np.float32)
    ref_emb /= np.linalg.norm(ref_emb)
    actors = [{"id": 1, "name": "Test Actor", "embeddings": [ref_emb.tolist()]}]

    class _FakeSCRFD:
        def __init__(self, has_face: bool):
            self.has_face = has_face
        def detect_frame(self, img, fi=0, ts=0.0):
            if not self.has_face:
                return []
            return [FaceDetection(fi, ts, np.array([30.0, 30.0, 130.0, 130.0], dtype=np.float32), 0.99, kps.copy())]

    class _FakeArcFace:
        def extract_embedding(self, crop):
            return ref_emb.copy()

    def _run_case(has_face: bool, s1_prob: float):
        skyra_calls = []
        reg = models.registry
        reg.scrfd = _FakeSCRFD(has_face)
        reg.arcface = _FakeArcFace()
        reg.gend = object()
        reg.temporal_head = object()
        reg.skyra = object()
        for k in ("scrfd", "arcface", "gend", "temporal_head", "skyra"):
            reg.status[k].state = "available"

        monkeypatch.setattr(models.ModelRegistry, "ensure", lambda self, key: self.status[key])
        monkeypatch.setattr(models.ModelRegistry, "gend_embeddings_and_scores", lambda self, crops, batch_size=8: (np.zeros((len(crops), 16), dtype=np.float32), [0.5] * len(crops)))
        monkeypatch.setattr(models.ModelRegistry, "score_temporal_sequence", lambda self, **kw: (s1_prob, 0.9564))

        def _fake_skyra(self, vp):
            skyra_calls.append(str(vp))
            return {"score": 0.94, "verdict": "Fake", "reasoning": "Temporal shimmer detected.", "artifacts": ["temporal warp"]}

        monkeypatch.setattr(models.ModelRegistry, "skyra_analyze_video", _fake_skyra)
        res = analysis.analyse_video(vid, actors if has_face else [], 1, lambda *a: None)
        return res, skyra_calls

    # 1. Stage-1 high confidence exits early and skips Stage-2 Skyra-RL
    res1, calls1 = _run_case(has_face=True, s1_prob=0.98)
    assert calls1 == []
    assert res1["tracks"][0]["alteration"]["decided_by"] == "Stage1_P3_Temporal_PE"
    assert res1["outcome"]["alteration"] == "possible_alteration"

    # 2. Stage-1 uncertain escalates to Stage-2 Skyra-RL and rescues fake
    res2, calls2 = _run_case(has_face=True, s1_prob=0.20)
    assert len(calls2) == 1
    assert res2["tracks"][0]["alteration"]["decided_by"] == "Stage2_Skyra_Rescue"
    assert res2["tracks"][0]["alteration"]["skyra_artifacts"] == ["temporal warp"]
    assert res2["outcome"]["alteration"] == "possible_alteration"

    # 3. No faces detected escalates directly to Stage-2 Skyra-RL
    res3, calls3 = _run_case(has_face=False, s1_prob=0.0)
    assert len(calls3) == 1
    assert res3["outcome"] == {"identity": "no_faces", "alteration": "possible_alteration"}
    assert res3["stage2_video_result"]["triggered_by"] == "no_face"
