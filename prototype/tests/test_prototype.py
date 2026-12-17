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
