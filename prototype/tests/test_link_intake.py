"""
Paste-a-link intake: the server downloads a video from a link (direct file or yt-dlp), then analyses it.

These tests serve a small generated video from a local HTTP server, so they need no internet access
and no model weights. Run from the repository root:
    PYTHONPATH=. python -m pytest prototype/tests -q
"""

import functools
import http.server
import json
import sys
import threading
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))


def _reload(monkeypatch, tmp_path, allow_private="1"):
    monkeypatch.setenv("FYP_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("FYP_INGEST_ROOTS", str(tmp_path / "incoming"))
    monkeypatch.setenv("FYP_LINK_ALLOW_PRIVATE", allow_private)
    for m in [m for m in sys.modules if m.startswith("prototype")]:
        del sys.modules[m]


@pytest.fixture()
def served_video(tmp_path):
    """A 2-second black mp4 served at http://127.0.0.1:<port>/clip.mp4"""
    np = pytest.importorskip("numpy")
    cv2 = pytest.importorskip("cv2")
    www = tmp_path / "www"
    www.mkdir()
    w = cv2.VideoWriter(str(www / "clip.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 10, (64, 64))
    for _ in range(20):
        w.write(np.zeros((64, 64, 3), np.uint8))
    w.release()
    (www / "page.html").write_text("<html><body>no video here</body></html>")
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(www))
    handler.log_message = lambda *a, **k: None
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


@pytest.fixture()
def client(tmp_path, monkeypatch):
    _reload(monkeypatch, tmp_path)
    from prototype.backend import models
    monkeypatch.setattr(models.ModelRegistry, "ensure", lambda self, key: self.status[key])
    from fastapi.testclient import TestClient
    from prototype.backend.app import app
    from prototype.backend.worker import worker
    monkeypatch.setattr(worker, "start", lambda: None)
    with TestClient(app) as c:
        yield c


def _models_unavailable(monkeypatch):
    from prototype.backend import models

    def fake_ensure(self, key):
        st = self.status[key]
        st.state, st.reason = "unavailable", "test: model files missing"
        return st
    monkeypatch.setattr(models.ModelRegistry, "ensure", fake_ensure)


def test_link_requires_permission_and_http_url(client):
    r = client.post("/api/videos/link", json={"url": "https://example.com/v.mp4"})
    assert r.status_code == 400 and "permitted" in r.json()["detail"]
    r = client.post("/api/videos/link", json={"url": "file:///etc/passwd", "permitted": True})
    assert r.status_code == 400 and "http" in r.json()["detail"]
    r = client.post("/api/videos/link", json={"url": "https://example.com/v.mp4", "mode": "ftp", "permitted": True})
    assert r.status_code == 422


def test_link_job_is_queued_with_download_stage(client):
    r = client.post("/api/videos/link", json={"url": "https://www.youtube.com/watch?v=abc", "mode": "ytdlp",
                                              "actor_ids": [1], "permitted": True})
    assert r.status_code == 200, r.text
    j = client.get(f"/api/jobs/{r.json()['job_id']}").json()
    assert j["status"] == "queued" and list(j["stages"])[0] == "download"
    assert j["video"]["origin"] == "link" and j["video"]["media_url"] is None
    assert j["video"]["source_url"] == "https://www.youtube.com/watch?v=abc"
    assert j["video"]["extra"]["fetch"] == {"url": "https://www.youtube.com/watch?v=abc", "mode": "ytdlp", "state": "pending"}
    m = client.get("/api/system/models").json()
    assert "ytdlp" in m["link_fetch"] and "ffmpeg" in m["link_fetch"]


def test_ingest_accepts_media_url(client):
    r = client.post("/api/ingest", json={"media_url": "https://www.youtube.com/watch?v=abc", "source_id": "youtube:abc",
                                         "discovery_query": "actor name", "adapter_name": "my-scraper"})
    assert r.status_code == 200, r.text
    j = client.get(f"/api/jobs/{r.json()['job_id']}").json()
    assert j["video"]["origin"] == "adapter" and j["video"]["adapter_name"] == "my-scraper"
    assert "download" in j["stages"]
    r = client.post("/api/ingest", json={"media_url": "https://e.x/a.mp4", "media_path": "/tmp/a.mp4"})
    assert r.status_code == 400
    r = client.post("/api/ingest", json={"title": "nothing to fetch"})
    assert r.status_code == 400


def test_private_hosts_refused_by_default(tmp_path, monkeypatch):
    _reload(monkeypatch, tmp_path, allow_private="0")
    from prototype.backend.fetch import FetchError, fetch_video
    for mode in ("direct", "ytdlp", "auto"):
        with pytest.raises(FetchError, match="private network"):
            fetch_video("http://127.0.0.1:9/clip.mp4", mode, dest_dir=tmp_path)


def _run_link_job(monkeypatch, url, mode, meta=None):
    from prototype.backend import db, settings
    from prototype.backend.ingest import submit_link
    from prototype.backend.worker import worker
    settings.ensure_dirs()
    db.init_db(seed=True)
    monkeypatch.setattr(worker, "wake", lambda: None)
    jid = submit_link(url, mode, [], meta or {})["job_id"]
    worker.run_job(jid)
    job = db.q1("SELECT * FROM jobs WHERE id=?", (jid,))
    video = db.q1("SELECT * FROM videos WHERE id=?", (job["video_id"],))
    return job, video


def test_direct_link_downloads_then_runs_pipeline(tmp_path, monkeypatch, served_video):
    _reload(monkeypatch, tmp_path)
    _models_unavailable(monkeypatch)
    job, video = _run_link_job(monkeypatch, f"{served_video}/clip.mp4", "auto", {"title": "Typed title"})
    stages = json.loads(job["stages"])
    assert stages["download"]["state"] == "done", stages["download"]
    assert stages["read"]["state"] == "done"                # the downloaded file was decoded
    assert stages["detect"]["state"] == "unavailable"       # and no model output was invented
    assert job["status"] == "completed_with_limitations"
    assert Path(video["stored_path"]).is_file() and video["title"] == "Typed title"
    assert json.loads(video["extra"])["fetch"]["method"] == "direct"


def test_ytdlp_link_downloads_and_fills_metadata(tmp_path, monkeypatch, served_video):
    pytest.importorskip("yt_dlp")
    _reload(monkeypatch, tmp_path)
    _models_unavailable(monkeypatch)
    job, video = _run_link_job(monkeypatch, f"{served_video}/clip.mp4", "ytdlp")
    stages = json.loads(job["stages"])
    assert stages["download"]["state"] == "done", stages["download"]
    assert "yt-dlp" in stages["download"]["message"]
    assert stages["read"]["state"] == "done"
    fetch = json.loads(video["extra"])["fetch"]
    assert fetch["method"] == "ytdlp" and fetch["platform"] == "generic"
    assert video["source_id"] == fetch["source_id"] and video["title"]   # blanks filled from yt-dlp


def test_failed_download_marks_job_failed_without_findings(tmp_path, monkeypatch, served_video):
    _reload(monkeypatch, tmp_path)
    _models_unavailable(monkeypatch)
    job, video = _run_link_job(monkeypatch, f"{served_video}/page.html", "direct")
    stages = json.loads(job["stages"])
    assert job["status"] == "failed" and "Could not fetch" in job["error"]
    assert stages["download"]["state"] == "failed"
    assert all(s["state"] == "skipped" for k, s in stages.items() if k != "download")
    assert job["result"] is None and video["stored_path"] == ""


def test_ytdlp_metadata_is_trimmed(tmp_path, monkeypatch):
    """YouTube can pad channel names with spaces; stored metadata is trimmed."""
    yt_dlp = pytest.importorskip("yt_dlp")
    _reload(monkeypatch, tmp_path)
    from prototype.backend import fetch

    class FakeYDL:
        def __init__(self, opts):
            self.opts = opts
        def __enter__(self):
            return self
        def __exit__(self, *a):
            return False
        def extract_info(self, url, download):
            Path(self.opts["outtmpl"].replace("%(ext)s", "mp4")).write_bytes(b"x" * 10)
            return {"id": "abc", "extractor_key": "Youtube", "title": " Clip ", "channel": "RG Music ", "duration": 155}

    monkeypatch.setattr(yt_dlp, "YoutubeDL", FakeYDL)
    monkeypatch.setattr(fetch, "_guard_host", lambda url: None)
    path, meta = fetch.fetch_video("https://www.youtube.com/watch?v=abc", "ytdlp", dest_dir=tmp_path)
    assert meta["publisher"] == "RG Music" and meta["title"] == "Clip" and meta["source_id"] == "youtube:abc"
    assert path.is_file()
