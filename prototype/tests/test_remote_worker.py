"""
GPU worker hand-off and database persistence. No model weights needed.

    PYTHONPATH=. pytest prototype/tests -q
"""

import json
import sqlite3
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

TOKEN = "worker-token-for-tests-0123456789"
PASSWORD = "correct horse battery"
JPEG = b"\xff\xd8\xff\xe0" + b"0" * 64


def _client(tmp_path, monkeypatch, **env):
    monkeypatch.setenv("FYP_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("FYP_INGEST_ROOTS", str(tmp_path / "incoming"))
    for k in ("FYP_WORKER_TOKEN", "FYP_ACCESS_PASSWORD", "FYP_MEDIA_DIR", "FYP_DB_BACKUP_PATH"):
        monkeypatch.delenv(k, raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    for m in [m for m in sys.modules if m.startswith("prototype")]:
        del sys.modules[m]
    from prototype.backend import models
    monkeypatch.setattr(models.ModelRegistry, "ensure", lambda self, key: self.status[key])
    from fastapi.testclient import TestClient
    from prototype.backend.app import app
    from prototype.backend.worker import worker
    monkeypatch.setattr(worker, "start", lambda: None)
    return TestClient(app)


def _queue_job(c, tmp_path):
    (tmp_path / "incoming").mkdir(exist_ok=True)
    f = tmp_path / "incoming" / "clip.mp4"
    f.write_bytes(b"not really a video")
    r = c.post("/api/ingest", json={"media_path": str(f), "title": "T", "actor_ids": [1]})
    assert r.status_code == 200, r.text
    return r.json()["job_id"]


H = {"Authorization": f"Bearer {TOKEN}"}


def test_worker_routes_off_without_token(tmp_path, monkeypatch):
    with _client(tmp_path, monkeypatch) as c:
        assert c.post("/api/worker/claim", json={"name": "pc"}, headers=H).status_code == 404
        assert c.get("/api/system/models").json()["gpu_worker"]["enabled"] is False


def test_worker_token_required_and_separate_from_password(tmp_path, monkeypatch):
    with _client(tmp_path, monkeypatch, FYP_WORKER_TOKEN=TOKEN, FYP_ACCESS_PASSWORD=PASSWORD) as c:
        assert c.post("/api/worker/claim", json={"name": "pc"}).status_code == 401
        assert c.post("/api/worker/claim", json={"name": "pc"},
                      headers={"Authorization": "Bearer wrong-token-wrong-token-xx"}).status_code == 401
        # A visitor's session token is not a worker token.
        tok = c.post("/api/auth/login", json={"password": PASSWORD}).json()["token"]
        assert c.post("/api/worker/claim", json={"name": "pc"},
                      headers={"Authorization": f"Bearer {tok}"}).status_code == 401
        # And the worker token does not open the visitor API.
        assert c.get("/api/actors", headers=H).status_code == 401
        assert c.post("/api/worker/claim", json={"name": "pc"}, headers=H).status_code == 204


def test_short_worker_token_refused(tmp_path, monkeypatch):
    with pytest.raises(RuntimeError):
        _client(tmp_path, monkeypatch, FYP_WORKER_TOKEN="short")


def test_claim_progress_complete_round_trip(tmp_path, monkeypatch):
    with _client(tmp_path, monkeypatch, FYP_WORKER_TOKEN=TOKEN) as c:
        from prototype.backend import db
        # Actor 1 with consent and one enrolled embedding; the worker must receive it.
        db.execute("UPDATE actors SET monitoring_consent=1 WHERE id=1")
        db.insert("reference_images", {"actor_id": 1, "filename": "a.jpg", "approved": 1, "status": "enrolled",
                                       "embedding": json.dumps([0.1] * 512), "created_at": time.time()})
        jid = _queue_job(c, tmp_path)
        job = c.post("/api/worker/claim", json={"name": "pc", "models": {"skyra": {"state": "available"}}},
                     headers=H).json()
        assert job["job_id"] == jid and job["actors"][0]["id"] == 1 and len(job["actors"][0]["embeddings"]) == 1
        assert c.get(f"/api/jobs/{jid}").json()["status"] == "running"
        # Nothing else to claim; another worker name cannot touch this job.
        assert c.post("/api/worker/claim", json={"name": "pc"}, headers=H).status_code == 204
        assert c.get(f"/api/worker/jobs/{jid}/video", params={"worker": "other"}, headers=H).status_code == 409
        v = c.get(f"/api/worker/jobs/{jid}/video", params={"worker": "pc"}, headers=H)
        assert v.status_code == 200 and v.content == b"not really a video"

        st = c.get("/api/system/models").json()["gpu_worker"]
        assert st["online"] and st["name"] == "pc" and st["running_job_ids"] == [jid]

        assert c.post(f"/api/worker/jobs/{jid}/progress", headers=H,
                      json={"worker": "pc", "stages": {"read": {"state": "done"}}, "stage": "read",
                            "progress": 0.3}).status_code == 200
        assert c.get(f"/api/jobs/{jid}").json()["progress"] == 0.3

        # Evidence names are checked so a worker cannot write outside the job's folder.
        bad = c.post(f"/api/worker/jobs/{jid}/complete", headers=H,
                     data={"worker": "pc", "result": json.dumps({"tracks": []})},
                     files=[("files", ("../../x.jpg", JPEG, "image/jpeg"))])
        assert bad.status_code == 400
        result = {"tracks": [], "limitations": [], "outcome": {"summary": "no faces"}}
        ok = c.post(f"/api/worker/jobs/{jid}/complete", headers=H,
                    data={"worker": "pc", "result": json.dumps(result)},
                    files=[("files", ("t1_f3_frame.jpg", JPEG, "image/jpeg"))])
        assert ok.status_code == 200, ok.text
        j = c.get(f"/api/jobs/{jid}").json()
        assert j["status"] == "completed"
        assert j["result"]["runner"]["kind"] == "gpu_worker" and j["result"]["runner"]["worker"] == "pc"
        assert (tmp_path / "data" / "evidence" / f"job_{jid}" / "t1_f3_frame.jpg").read_bytes() == JPEG
        # The job is closed: a late second completion is refused.
        assert c.post(f"/api/worker/jobs/{jid}/complete", headers=H,
                      data={"worker": "pc", "result": "{}"}).status_code == 409


def test_worker_failure_is_shown_as_failed_without_findings(tmp_path, monkeypatch):
    with _client(tmp_path, monkeypatch, FYP_WORKER_TOKEN=TOKEN) as c:
        jid = _queue_job(c, tmp_path)
        c.post("/api/worker/claim", json={"name": "pc"}, headers=H)
        r = c.post(f"/api/worker/jobs/{jid}/fail", headers=H, json={"worker": "pc", "error": "CUDA out of memory"})
        assert r.status_code == 200
        j = c.get(f"/api/jobs/{jid}").json()
        assert j["status"] == "failed" and "CUDA out of memory" in j["error"]
        assert "tracks" not in j["result"]


def test_local_worker_waits_while_gpu_online_and_takes_over_when_it_goes(tmp_path, monkeypatch):
    with _client(tmp_path, monkeypatch, FYP_WORKER_TOKEN=TOKEN) as c:
        from prototype.backend import remote_worker
        from prototype.backend import worker as worker_mod
        ran = []
        monkeypatch.setattr(worker_mod.Worker, "run_job", lambda self, jid: ran.append(jid))
        jid = _queue_job(c, tmp_path)
        w = worker_mod.Worker()

        def one_round():
            w._stop = False
            w._event.set()  # don't sleep
            orig = w._event.wait

            def wait(timeout=None):
                w._stop = True
                return orig(0)
            monkeypatch.setattr(w._event, "wait", wait, raising=False)
            w._loop()

        c.post("/api/worker/heartbeat", json={"name": "pc"}, headers=H)
        assert remote_worker.online()
        one_round()
        assert ran == []  # left for the GPU worker

        remote_worker._state["last_seen"] = time.time() - remote_worker.ONLINE_SEC - 1
        assert not remote_worker.online()
        w._stop = False
        monkeypatch.setattr(worker_mod.Worker, "run_job",
                            lambda self, j: (ran.append(j), setattr(self, "_stop", True)))
        w._loop()
        assert ran == [jid]  # the server's CPU took it


def test_stale_claim_is_requeued(tmp_path, monkeypatch):
    with _client(tmp_path, monkeypatch, FYP_WORKER_TOKEN=TOKEN) as c:
        from prototype.backend import remote_worker
        jid = _queue_job(c, tmp_path)
        c.post("/api/worker/claim", json={"name": "pc"}, headers=H)
        assert remote_worker.requeue_stale() == []
        assert remote_worker.requeue_stale(now=time.time() + remote_worker.STALE_SEC + 1) == [jid]
        assert c.get(f"/api/jobs/{jid}").json()["status"] == "queued"
        assert c.post(f"/api/worker/jobs/{jid}/progress", headers=H,
                      json={"worker": "pc", "stages": {}, "progress": 0.5}).status_code == 409


def test_database_copy_restored_and_media_dir_separate(tmp_path, monkeypatch):
    store = tmp_path / "bucket"
    env = {"FYP_MEDIA_DIR": str(store / "media"), "FYP_DB_BACKUP_PATH": str(store / "db" / "prototype.sqlite3")}
    with _client(tmp_path, monkeypatch, **env) as c:
        a = c.post("/api/actors", json={"name": "Persisted Actor"}).json()
        from prototype.backend import persistence, settings
        assert settings.REFERENCE_DIR == (store / "media" / "references").resolve()
        assert persistence.backup(force=True)
    # Shutdown also writes the copy.
    names = [r[0] for r in sqlite3.connect(store / "db" / "prototype.sqlite3").execute("SELECT name FROM actors")]
    assert "Persisted Actor" in names

    # A fresh container: empty local disk, same bucket.
    import shutil
    shutil.rmtree(tmp_path / "data")
    with _client(tmp_path, monkeypatch, **env) as c:
        assert any(x["name"] == "Persisted Actor" for x in c.get("/api/actors").json())
