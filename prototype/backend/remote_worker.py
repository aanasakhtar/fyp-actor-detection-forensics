"""
Remote GPU worker hand-off.

The public server (for example the CPU-only Cloud Run copy) keeps the database, actors, uploads
and evidence. A machine with a GPU can run `prototype/scripts/gpu_worker.py`, which calls this
server over HTTPS, takes queued analysis jobs, runs the same `analyse_video` there (with Skyra-RL
when that machine supports it) and sends back the result and evidence images.

* The worker only makes outgoing requests, so the GPU machine needs no tunnel or open port.
* While a worker has been seen in the last FYP_WORKER_ONLINE_SEC seconds, new jobs wait for it.
  When it has not, the server runs jobs on its own CPU as before, and the case shows which
  machine produced it.
* A job a worker took but stopped reporting on is put back in the queue after
  FYP_WORKER_STALE_SEC seconds, so it can run on the server's CPU instead.
* Every worker call needs `Authorization: Bearer $FYP_WORKER_TOKEN` (24+ characters). With
  FYP_WORKER_TOKEN unset the hand-off is off and every /api/worker route answers 404.

The worker token is separate from the visitors' access password: it allows taking jobs,
downloading their videos and reference embeddings, and writing results, nothing else.
"""

from __future__ import annotations

import hmac
import json
import os
import re
import threading
import time
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, Field

from . import db, settings

MIN_TOKEN_LENGTH = 24
TOKEN = os.environ.get("FYP_WORKER_TOKEN", "")
ENABLED = bool(TOKEN)
if ENABLED and len(TOKEN) < MIN_TOKEN_LENGTH:
    raise RuntimeError(f"FYP_WORKER_TOKEN must be at least {MIN_TOKEN_LENGTH} characters long.")

ONLINE_SEC = float(os.environ.get("FYP_WORKER_ONLINE_SEC", "45"))
STALE_SEC = float(os.environ.get("FYP_WORKER_STALE_SEC", "300"))
_EVIDENCE_NAME = re.compile(r"^t\d+_f\d+_(frame|face|gend)\.jpg$")
MAX_EVIDENCE_BYTES = 8 * 1024 * 1024

_lock = threading.Lock()
_state: Dict[str, Any] = {"name": None, "last_seen": 0.0, "models": None, "version": None, "job_id": None}
# job_id -> {"worker": name, "last_seen": t}; kept in memory: a restart re-queues running jobs anyway.
_claims: Dict[int, Dict[str, Any]] = {}

router = APIRouter(prefix="/api/worker")


# ---------------------------------------------------------------- state used by the local worker
def online(now: Optional[float] = None) -> bool:
    return ENABLED and ((now or time.time()) - _state["last_seen"]) <= ONLINE_SEC


def owns(job_id: int) -> bool:
    with _lock:
        return job_id in _claims


def requeue_stale(now: Optional[float] = None) -> List[int]:
    """Put jobs back in the queue when the worker that took them stopped reporting."""
    now = now or time.time()
    stale = []
    with _lock:
        for jid, c in list(_claims.items()):
            if now - c["last_seen"] > STALE_SEC:
                stale.append(jid)
                del _claims[jid]
    for jid in stale:
        job = db.q1("SELECT status, stages FROM jobs WHERE id=?", (jid,))
        if job and job["status"] == "running":
            stages = json.loads(job["stages"] or "{}")
            for s in stages.values():
                if s.get("state") == "running":
                    s.update(state="pending", message="The GPU worker stopped responding; the job was queued again.")
            db.update("jobs", jid, {"status": "queued", "stage": None, "progress": 0.0, "stages": json.dumps(stages)})
    return stale


def status() -> Dict[str, Any]:
    now = time.time()
    with _lock:
        s = dict(_state)
        jobs = sorted(_claims)
    return {
        "enabled": ENABLED,
        "online": online(now),
        "name": s["name"],
        "last_seen": s["last_seen"] or None,
        "seconds_since_seen": round(now - s["last_seen"], 1) if s["last_seen"] else None,
        "models": s["models"],
        "version": s["version"],
        "running_job_ids": jobs,
        "online_window_sec": ONLINE_SEC,
    }


# ---------------------------------------------------------------- auth
def _check(request: Request) -> None:
    if not ENABLED:
        raise HTTPException(404, "Not Found")
    h = request.headers.get("authorization", "")
    given = h[7:].strip() if h.lower().startswith("bearer ") else ""
    if not hmac.compare_digest(given.encode("utf-8"), TOKEN.encode("utf-8")):
        raise HTTPException(401, "Worker token required.")


def _seen(name: str, models: Optional[dict] = None, version: Optional[str] = None,
          job_id: Optional[int] = None) -> None:
    now = time.time()
    with _lock:
        _state.update(name=name[:80], last_seen=now)
        if models is not None:
            _state["models"] = models
        if version is not None:
            _state["version"] = version[:40]
        _state["job_id"] = job_id
        if job_id is not None and job_id in _claims:
            _claims[job_id]["last_seen"] = now


def _claimed(job_id: int, name: str) -> None:
    with _lock:
        c = _claims.get(job_id)
    if not c or c["worker"] != name:
        raise HTTPException(409, "This job is not assigned to this worker (it may have been re-queued).")


# ---------------------------------------------------------------- routes
class Hello(BaseModel):
    name: str = Field(..., min_length=1, max_length=80)
    models: Optional[Dict[str, Any]] = None
    version: Optional[str] = None
    job_id: Optional[int] = None


@router.post("/heartbeat")
def heartbeat(h: Hello, request: Request):
    _check(request)
    _seen(h.name, h.models, h.version, h.job_id)
    return {"ok": True, "server_time": time.time()}


@router.post("/claim")
def claim(h: Hello, request: Request):
    """Give the worker the oldest queued job whose video is on this server, or 204 if there is none."""
    _check(request)
    _seen(h.name, h.models, h.version)
    with _lock:
        job = db.q1("SELECT j.* FROM jobs j JOIN videos v ON v.id = j.video_id "
                    "WHERE j.status='queued' AND v.stored_path IS NOT NULL ORDER BY j.id LIMIT 1")
        if job is None:
            return Response(status_code=204)
        n = db.execute_count("UPDATE jobs SET status='running', started_at=?, error=NULL WHERE id=? AND status='queued'",
                       (time.time(), job["id"]))
        if not n:
            return Response(status_code=204)
        _claims[job["id"]] = {"worker": h.name, "last_seen": time.time()}

    video = db.q1("SELECT id, original_name, title FROM videos WHERE id=?", (job["video_id"],))
    actors = []
    for aid in json.loads(job["actor_ids"]):
        a = db.q1("SELECT id, name, monitoring_consent FROM actors WHERE id=?", (aid,))
        if not a or not a["monitoring_consent"]:
            continue  # same rule as the local worker: only consenting actors are matched
        refs = db.q("SELECT embedding FROM reference_images WHERE actor_id=? AND approved=1 "
                    "AND status='enrolled' AND embedding IS NOT NULL", (aid,))
        a["embeddings"] = [json.loads(r["embedding"]) for r in refs]
        actors.append(a)
    return {"job_id": job["id"], "video": video, "video_url": f"/api/worker/jobs/{job['id']}/video",
            "actors": actors, "stages": json.loads(job["stages"] or "null")}


@router.get("/jobs/{job_id}/video")
def job_video(job_id: int, request: Request, worker: str = ""):
    _check(request)
    _claimed(job_id, worker)
    row = db.q1("SELECT v.stored_path FROM jobs j JOIN videos v ON v.id = j.video_id WHERE j.id=?", (job_id,))
    if not row or not row["stored_path"]:
        raise HTTPException(404, "This job's video has no stored file on the server.")
    path = settings.MEDIA_DIR / "videos" / os.path.basename(row["stored_path"])
    if not os.path.isfile(row["stored_path"]) and not path.is_file():
        raise HTTPException(404, f"This job's video file is missing on the server ({os.path.basename(row['stored_path'])}).")
    return FileResponse(row["stored_path"] if os.path.isfile(row["stored_path"]) else path)


class Progress(BaseModel):
    worker: str
    stages: Dict[str, Any]
    stage: Optional[str] = None
    progress: float = 0.0


@router.post("/jobs/{job_id}/progress")
def job_progress(job_id: int, p: Progress, request: Request):
    _check(request)
    _claimed(job_id, p.worker)
    _seen(p.worker, job_id=job_id)
    db.update("jobs", job_id, {"stages": json.dumps(p.stages), "stage": p.stage,
                               "progress": max(0.0, min(1.0, float(p.progress)))})
    return {"ok": True}


@router.post("/jobs/{job_id}/complete")
async def job_complete(job_id: int, request: Request, worker: str = Form(...), result: str = Form(...),
                       files: List[UploadFile] = File(default=[])):
    _check(request)
    _claimed(job_id, worker)
    try:
        res = json.loads(result)
        assert isinstance(res, dict)
    except Exception:
        raise HTTPException(400, "result must be a JSON object")
    ev_dir = settings.EVIDENCE_DIR / f"job_{job_id}"
    ev_dir.mkdir(parents=True, exist_ok=True)
    for f in files:
        name = os.path.basename(f.filename or "")
        if not _EVIDENCE_NAME.match(name):
            raise HTTPException(400, f"Unexpected evidence file name: {name!r}")
        data = await f.read(MAX_EVIDENCE_BYTES + 1)
        if len(data) > MAX_EVIDENCE_BYTES or not data.startswith(b"\xff\xd8"):
            raise HTTPException(400, f"{name} is not a JPEG image under {MAX_EVIDENCE_BYTES // 2**20} MB")
        (ev_dir / name).write_bytes(data)
    res["runner"] = {"kind": "gpu_worker", "label": f"GPU worker '{worker}'", "worker": worker,
                     **({"worker_version": _state.get("version")} if _state.get("version") else {})}
    limited = bool(res.get("limitations"))
    db.update("jobs", job_id, {"status": "completed_with_limitations" if limited else "completed",
                               "result": db.dumps(res), "progress": 1.0, "finished_at": time.time()})
    with _lock:
        _claims.pop(job_id, None)
    _seen(worker)
    return {"ok": True, "status": "completed_with_limitations" if limited else "completed"}


class Failure(BaseModel):
    worker: str
    error: str = Field(..., max_length=4000)
    traceback: Optional[str] = Field(None, max_length=20000)
    stages: Optional[Dict[str, Any]] = None


@router.post("/jobs/{job_id}/fail")
def job_fail(job_id: int, f: Failure, request: Request):
    _check(request)
    _claimed(job_id, f.worker)
    upd = {"status": "failed", "error": f"GPU worker '{f.worker}': {f.error}",
           "result": db.dumps({"traceback": f.traceback,
                               "runner": {"kind": "gpu_worker", "label": f"GPU worker '{f.worker}'",
                                          "worker": f.worker}}),
           "finished_at": time.time()}
    if f.stages is not None:
        upd["stages"] = json.dumps(f.stages)
    db.update("jobs", job_id, upd)
    with _lock:
        _claims.pop(job_id, None)
    return {"ok": True}
