"""
GPU worker: runs analyses for a public prototype server (for example the Cloud Run copy) on this
machine's GPU, including Skyra-RL where it is enabled.

It only makes outgoing HTTPS requests, so this machine needs no open port or tunnel. While it is
running, the server leaves new analyses for it; when it stops, the server goes back to analysing
on its own CPU after FYP_WORKER_ONLINE_SEC seconds (45 by default).

Run from the repository root, with the same Python environment and settings as the local server
(see gpu-setup/windows-gpu-run.ps1), but instead of uvicorn:

    set FYP_WORKER_SERVER=https://<your-service>.run.app
    set FYP_WORKER_TOKEN=<the worker token set on the server>
    python prototype/scripts/gpu_worker.py

Do not run the local prototype server at the same time: both would load the models onto the GPU.
The worker keeps its own scratch data in FYP_WORKER_SCRATCH (a temporary folder by default) and
does not touch prototype/data.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import socket
import sys
import tempfile
import threading
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--server", default=os.environ.get("FYP_WORKER_SERVER"), help="Base URL of the prototype server")
ap.add_argument("--name", default=os.environ.get("FYP_WORKER_NAME") or socket.gethostname())
ap.add_argument("--poll", type=float, default=float(os.environ.get("FYP_WORKER_POLL_SEC", "5")))
ap.add_argument("--once", action="store_true", help="Run at most one job, then exit (for testing)")
args = ap.parse_args()

TOKEN = os.environ.get("FYP_WORKER_TOKEN", "")
if not args.server or not TOKEN:
    sys.exit("Set FYP_WORKER_SERVER (or --server) and FYP_WORKER_TOKEN.")
SERVER = args.server.rstrip("/")

# Scratch data dir must be set before the prototype modules read their settings.
SCRATCH = Path(os.environ.get("FYP_WORKER_SCRATCH") or tempfile.mkdtemp(prefix="fyp-gpu-worker-"))
os.environ["FYP_DATA_DIR"] = str(SCRATCH)
os.environ.pop("FYP_MEDIA_DIR", None)
os.environ.pop("FYP_DB_BACKUP_PATH", None)
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import requests  # noqa: E402

from prototype.backend import settings  # noqa: E402
from prototype.backend.analysis import analyse_video  # noqa: E402
from prototype.backend.models import registry  # noqa: E402

VERSION = "1"
session = requests.Session()
session.headers["Authorization"] = f"Bearer {TOKEN}"
current_job = {"id": None}
connected = [False]
stop = threading.Event()


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


class ServerUnavailable(Exception):
    """The address answered, but not as the prototype (e.g. a stopped codespace or a private port)."""


def _detail(r) -> str:
    try:
        d = r.json()
        return str(d.get("detail", d)) if isinstance(d, dict) else str(d)
    except ValueError:
        return (r.text or "")[:200]


def _prototype_says(r, detail: str) -> bool:
    """True only when the reply is the prototype's own JSON with this exact detail text."""
    if not r.headers.get("content-type", "").startswith("application/json"):
        return False
    try:
        return r.json().get("detail") == detail
    except (ValueError, AttributeError):
        return False


class JobRefused(Exception):
    """The server answered a job request with an error (e.g. its video is missing)."""


def call(method: str, path: str, **kw):
    kw.setdefault("timeout", 60)
    kw.setdefault("allow_redirects", False)  # a private codespace port redirects to a GitHub sign-in page
    r = session.request(method, SERVER + path, **kw)
    if r.status_code == 401 and _prototype_says(r, "Worker token required."):
        sys.exit("The server refused the worker token (401). Check FYP_WORKER_TOKEN.")
    if r.status_code == 404 and path in ("/api/worker/claim", "/api/worker/heartbeat") and _prototype_says(r, "Not Found"):
        sys.exit("The server has no worker hand-off (404). Set FYP_WORKER_TOKEN on the server too.")
    json_reply = r.headers.get("content-type", "").startswith("application/json")
    if r.status_code >= 300 and not json_reply:
        if not kw.get("stream"):
            r.close()
        raise ServerUnavailable(f"HTTP {r.status_code} from {SERVER} (server stopped, port private, or starting up)")
    if r.status_code >= 400 and path.startswith("/api/worker/jobs/"):
        raise JobRefused(f"HTTP {r.status_code}: {_detail(r)}")
    return r


def hello() -> dict:
    return {"name": args.name, "models": registry.snapshot(), "version": VERSION, "job_id": current_job["id"]}


def heartbeat_loop() -> None:
    while not stop.wait(15):
        try:
            call("POST", "/api/worker/heartbeat", json=hello(), timeout=20)
        except SystemExit:
            raise
        except Exception as e:
            log(f"heartbeat failed: {type(e).__name__}: {e}")


def load_models() -> None:
    keys = ["scrfd", "arcface", "gend", "temporal_head", "skyra"]
    for k in keys:
        st = registry.ensure(k)
        log(f"{k}: {st.state}" + (f" ({st.reason})" if st.reason else ""))


def run(job: dict) -> None:
    jid = job["job_id"]
    current_job["id"] = jid
    v = job.get("video") or {}
    log(f"job {jid}: video {v.get('id')} '{v.get('title') or v.get('original_name') or '(untitled)'}' "
        f"against {len(job['actors'])} actor(s)")
    work = SCRATCH / f"job_{jid}"
    work.mkdir(parents=True, exist_ok=True)
    name = job["video"].get("original_name") or "video.mp4"
    video_path = work / ("input" + (Path(name).suffix or ".mp4"))
    try:
        with call("GET", job["video_url"], params={"worker": args.name}, stream=True, timeout=300) as r:
            with open(video_path, "wb") as f:
                shutil.copyfileobj(r.raw, f, length=1 << 20)
    except JobRefused as e:
        # The server has no usable video for this job: record that on the job and carry on.
        log(f"job {jid}: the server refused its video ({e}); marking the job failed")
        current_job["id"] = None
        shutil.rmtree(work, ignore_errors=True)
        try:
            call("POST", f"/api/worker/jobs/{jid}/fail",
                 json={"worker": args.name, "error": f"Could not download the job's video from the server: {e}"})
        except Exception as e2:  # the server re-queues the job after FYP_WORKER_STALE_SEC anyway
            log(f"job {jid}: could not report the failure: {type(e2).__name__}: {e2}")
        return

    last = [0.0]
    stages_seen = [None]

    def on_update(stages, key, progress):
        stages_seen[0] = stages
        now = time.time()
        if now - last[0] < 1.0 and progress < 0.98:
            return
        last[0] = now
        try:
            call("POST", f"/api/worker/jobs/{jid}/progress",
                 json={"worker": args.name, "stages": stages, "stage": key, "progress": progress}, timeout=20)
        except SystemExit:
            raise
        except Exception as e:
            log(f"progress update failed: {type(e).__name__}: {e}")

    try:
        result = analyse_video(video_path, job["actors"], jid, on_update, job.get("stages"))
    except Exception as e:
        log(f"job {jid} failed: {type(e).__name__}: {e}")
        call("POST", f"/api/worker/jobs/{jid}/fail",
             json={"worker": args.name, "error": f"{type(e).__name__}: {e}"[:4000],
                   "traceback": traceback.format_exc(limit=5)[:20000], "stages": stages_seen[0]})
        return
    finally:
        current_job["id"] = None

    result["runner_host"] = {"platform": platform.platform(), "python": platform.python_version()}
    ev_dir = settings.EVIDENCE_DIR / f"job_{jid}"
    files = []
    handles = []
    try:
        for p in sorted(ev_dir.glob("*.jpg")):
            fh = open(p, "rb")
            handles.append(fh)
            files.append(("files", (p.name, fh, "image/jpeg")))
        r = call("POST", f"/api/worker/jobs/{jid}/complete",
                 data={"worker": args.name, "result": json.dumps(result, default=float)}, files=files, timeout=300)
        r.raise_for_status()
        log(f"job {jid}: {r.json().get('status')}, {len(files)} evidence image(s) uploaded")
    finally:
        for fh in handles:
            fh.close()
        shutil.rmtree(work, ignore_errors=True)
        shutil.rmtree(ev_dir, ignore_errors=True)


def main() -> None:
    log(f"GPU worker '{args.name}' for {SERVER}; scratch {SCRATCH}")
    load_models()
    threading.Thread(target=heartbeat_loop, daemon=True).start()
    log("models loaded; polling the server for jobs (Ctrl+C to stop; the server then analyses on its own CPU)")
    try:
        while True:
            try:
                r = call("POST", "/api/worker/claim", json=hello())
                if not connected[0]:
                    connected[0] = True
                    log("connected; waiting for jobs")
                if r.status_code == 204:
                    time.sleep(args.poll)
                    continue
                r.raise_for_status()
                run(r.json())
                if args.once:
                    return
            except SystemExit:
                raise
            except (ServerUnavailable, requests.ConnectionError, requests.Timeout) as e:
                # Keep waiting: a codespace that stopped comes back at the same address.
                connected[0] = False
                log(f"server not reachable, retrying in 30 s: {e}")
                time.sleep(30)
            except Exception as e:
                log(f"error: {type(e).__name__}: {e}")
                time.sleep(max(args.poll, 10))
    except KeyboardInterrupt:
        log("stopped")
    finally:
        stop.set()


if __name__ == "__main__":
    main()
