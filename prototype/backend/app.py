"""
FastAPI server for the Talent Marketplace and AI Likeness Monitoring prototype.

Run from the repository root:
    uvicorn prototype.backend.app:app --port 8000
then open http://127.0.0.1:8000
"""

from __future__ import annotations

import json
import shutil
import threading
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import auth, db, persistence, remote_worker, settings
from .ingest import (CandidateVideo, IngestError, create_job, register_video, resolve_actor_ids, submit_candidate,
                     submit_link)
from .models import registry
from .worker import worker

@asynccontextmanager
async def lifespan(_app):
    settings.ensure_dirs()
    persistence.restore()
    db.init_db(seed=True)
    persistence.start()
    worker.start()
    # Warm up the light models in the background so the status panel fills in.
    threading.Thread(target=lambda: (registry.ensure("scrfd"), registry.ensure("arcface")), daemon=True).start()
    if not settings.ENABLE_SKYRA:
        registry.ensure("skyra")  # only records why it is off, so the Models page says so straight away
    yield
    worker.stop()
    persistence.stop()


app = FastAPI(title="Likeness Monitoring Prototype", version="0.1.0", lifespan=lifespan)
app.include_router(remote_worker.router)

if auth.ENABLED:
    # Added before CORS so the CORS middleware wraps it: preflights are answered and 401s
    # still carry CORS headers, which lets the GitHub Pages copy show "sign in" instead of a network error.
    @app.middleware("http")
    async def _require_login(request: Request, call_next):
        path = request.url.path
        if request.method != "OPTIONS" and auth.is_protected(path):
            if not auth.token_valid(auth.request_token(request.method, path, request.headers, request.query_params)):
                return JSONResponse({"detail": "Sign in required."}, status_code=401,
                                    headers={"WWW-Authenticate": "Bearer"})
            response = await call_next(request)
            response.headers["Cache-Control"] = "private, no-store"
            response.headers["Referrer-Policy"] = "no-referrer"
            return response
        return await call_next(request)
elif settings.CORS_ORIGINS:
    print("WARNING: FYP_CORS_ORIGINS is set but FYP_ACCESS_PASSWORD is not. Anyone who can reach this server can see "
          "and change actor profiles, reference photos and cases. Set FYP_ACCESS_PASSWORD before exposing it "
          "through a public tunnel.", flush=True)

if settings.CORS_ORIGINS:
    # Lets the static front end (GitHub Pages) use this server when the visitor connects it.
    # Only the origins listed in FYP_CORS_ORIGINS are allowed; nothing is opened by default.
    import inspect

    from fastapi.middleware.cors import CORSMiddleware

    # Chrome asks before a public https page calls a server on 127.0.0.1 (Private Network Access).
    # Newer Starlette answers that itself when allow_private_network=True; older versions need the header added.
    _native_pna = "allow_private_network" in inspect.signature(CORSMiddleware.__init__).parameters
    app.add_middleware(CORSMiddleware, allow_origins=settings.CORS_ORIGINS, allow_methods=["*"], allow_headers=["*"],
                       **({"allow_private_network": True} if _native_pna else {}))

    if not _native_pna:
        @app.middleware("http")
        async def _private_network_access(request, call_next):
            response = await call_next(request)
            if (request.method == "OPTIONS" and request.headers.get("access-control-request-private-network") == "true"
                    and request.headers.get("origin", "").rstrip("/") in settings.CORS_ORIGINS):
                response.headers["Access-Control-Allow-Private-Network"] = "true"
            return response


# ---------------------------------------------------------------- helpers
def _actor_or_404(actor_id: int) -> Dict[str, Any]:
    a = db.q1("SELECT * FROM actors WHERE id=?", (actor_id,))
    if not a:
        raise HTTPException(404, "Actor not found")
    return a


def _ref_public(r: Dict[str, Any]) -> Dict[str, Any]:
    r = dict(r)
    r.pop("embedding", None)
    r["url"] = f"/media/references/{r['filename']}"
    return r


def _actor_summary(a: Dict[str, Any]) -> Dict[str, Any]:
    refs = db.q1("SELECT COUNT(*) n, SUM(status='enrolled' AND approved=1) e FROM reference_images WHERE actor_id=?",
                 (a["id"],))
    a = dict(a)
    a["reference_count"] = refs["n"] or 0
    a["enrolled_reference_count"] = refs["e"] or 0
    a["offers"] = db.q("SELECT id, title, ai_alteration_allowed FROM licences WHERE actor_id=? AND kind='offer'",
                       (a["id"],))
    a["matchable"] = bool(a["monitoring_consent"]) and a["enrolled_reference_count"] > 0
    return a


def _job_public(j: Dict[str, Any], full: bool = False) -> Dict[str, Any]:
    j = dict(j)
    j["actor_ids"] = json.loads(j["actor_ids"])
    j["stages"] = json.loads(j["stages"]) if j.get("stages") else {}
    result = json.loads(j["result"]) if j.get("result") else None
    j["video"] = db.q1("SELECT * FROM videos WHERE id=?", (j["video_id"],))
    if j["video"]:
        j["video"]["extra"] = json.loads(j["video"]["extra"] or "{}")
        fetched = bool(j["video"].pop("stored_path", None))
        j["video"]["media_url"] = f"/api/videos/{j['video_id']}/media" if fetched else None
    j["actors"] = [db.q1("SELECT id, name FROM actors WHERE id=?", (a,)) for a in j["actor_ids"]]
    j["actors"] = [a for a in j["actors"] if a]
    if full:
        j["result"] = result
        j["review_events"] = db.q("SELECT * FROM review_events WHERE job_id=? ORDER BY id DESC", (j["id"],))
        aids = {t["identity"]["actor_id"] for t in (result or {}).get("tracks", []) if t["identity"].get("actor_id")}
        aids |= set(j["actor_ids"]) if len(j["actor_ids"]) == 1 else set()
        j["permission_terms"] = [{"actor": db.q1("SELECT id, name, monitoring_consent, consent_recorded_at FROM actors WHERE id=?", (a,)),
                                  "licences": db.q("SELECT * FROM licences WHERE actor_id=? ORDER BY kind DESC, id", (a,))}
                                 for a in sorted(aids)]
    else:
        j["outcome"] = (result or {}).get("outcome")
        j.pop("result", None)
    return j


# ---------------------------------------------------------------- sign-in
@app.get("/api/auth/status")
def auth_status(request: Request):
    """Public: tells the front end whether it must ask for the access password."""
    signed_in = (not auth.ENABLED) or auth.token_valid(auth.request_token("POST", "", request.headers, {}))
    return {"login_required": auth.ENABLED, "signed_in": signed_in}


class LoginIn(BaseModel):
    password: str = Field(..., max_length=1024)


@app.post("/api/auth/login")
def auth_login(body: LoginIn):
    if not auth.ENABLED:
        return {"token": None, "expires_at": None, "login_required": False}
    try:
        ok = auth.check_password(body.password)
    except auth.TooManyAttempts:
        raise HTTPException(429, "Too many failed sign-in attempts. Wait a few minutes and try again.")
    if not ok:
        raise HTTPException(401, "Wrong password.")
    return {**auth.issue_token(), "login_required": True}


# ---------------------------------------------------------------- system
@app.get("/api/system/models")
def models_status():
    return {"components": registry.snapshot(), "thresholds": settings.THRESHOLDS,
            "threshold_sources": settings.THRESHOLD_SOURCES, "gend_backbone": settings.GEND_BACKBONE,
            "ingest_roots": [str(p) for p in settings.INGEST_ROOTS], "link_fetch": fetch_tools_status(),
            "runner_label": settings.RUNNER_LABEL, "gpu_worker": remote_worker.status()}


def fetch_tools_status():
    from .fetch import tools_status
    return tools_status()


@app.post("/api/system/models/{key}/load")
def load_model(key: str, retry: bool = False):
    if key not in registry.status:
        raise HTTPException(404, "Unknown component")
    if retry:
        registry.reset(key)
    threading.Thread(target=registry.ensure, args=(key,), daemon=True).start()
    return registry.status[key].as_dict()


# ---------------------------------------------------------------- actors
class ActorIn(BaseModel):
    name: str
    headline: Optional[str] = None
    bio: Optional[str] = None
    location: Optional[str] = None
    languages: Optional[str] = None
    skills: Optional[str] = None
    day_rate: Optional[str] = None
    availability: Optional[str] = None
    listed_for_bookings: bool = True
    monitoring_consent: bool = False


@app.get("/api/actors")
def list_actors():
    return [_actor_summary(a) for a in db.q("SELECT * FROM actors ORDER BY id")]


@app.post("/api/actors")
def create_actor(a: ActorIn):
    data = a.model_dump()
    data["listed_for_bookings"] = int(data["listed_for_bookings"])
    data["monitoring_consent"] = int(data["monitoring_consent"])
    data["consent_recorded_at"] = time.time() if a.monitoring_consent else None
    data["created_at"] = time.time()
    return _actor_summary(db.q1("SELECT * FROM actors WHERE id=?", (db.insert("actors", data),)))


@app.get("/api/actors/{actor_id}")
def get_actor(actor_id: int):
    a = _actor_summary(_actor_or_404(actor_id))
    a["references"] = [_ref_public(r) for r in db.q("SELECT * FROM reference_images WHERE actor_id=? ORDER BY id", (actor_id,))]
    a["licences"] = db.q("SELECT * FROM licences WHERE actor_id=? ORDER BY kind DESC, id", (actor_id,))
    a["requests"] = db.q("SELECT * FROM booking_requests WHERE actor_id=? ORDER BY id DESC", (actor_id,))
    a["jobs"] = [_job_public(j) for j in db.q("SELECT * FROM jobs WHERE actor_ids LIKE ? ORDER BY id DESC",
                                                (f"%{actor_id}%",)) if actor_id in json.loads(j["actor_ids"])]
    return a


class ConsentIn(BaseModel):
    monitoring_consent: bool


@app.post("/api/actors/{actor_id}/consent")
def set_consent(actor_id: int, c: ConsentIn):
    _actor_or_404(actor_id)
    db.update("actors", actor_id, {"monitoring_consent": int(c.monitoring_consent),
                                   "consent_recorded_at": time.time()})
    return get_actor(actor_id)


@app.post("/api/actors/{actor_id}/references")
async def add_references(actor_id: int, files: List[UploadFile] = File(...), approved: bool = Form(False),
                         approved_by: str = Form("")):
    from .analysis import embed_reference
    _actor_or_404(actor_id)
    if not approved:
        raise HTTPException(400, "Reference photos must be confirmed as approved by the actor before enrolment.")
    out = []
    for f in files:
        ext = Path(f.filename or "").suffix.lower()
        if ext not in settings.ALLOWED_IMAGE_EXT:
            out.append({"original_name": f.filename, "status": "rejected", "note": f"Unsupported image type '{ext}'."})
            continue
        name = f"a{actor_id}_{uuid.uuid4().hex[:10]}{ext}"
        dest = settings.REFERENCE_DIR / name
        with open(dest, "wb") as fh:
            shutil.copyfileobj(f.file, fh)
        res = embed_reference(dest)
        if res["status"] == "enrolled":
            res = _check_consistency(actor_id, res)
        rid = db.insert("reference_images", {
            "actor_id": actor_id, "filename": name, "original_name": f.filename, "approved": 1,
            "approved_by": approved_by or None, "status": res["status"], "note": res.get("note"),
            "face_confidence": res.get("face_confidence"),
            "embedding": json.dumps(res["embedding"]) if res.get("embedding") else None, "created_at": time.time()})
        out.append(_ref_public(db.q1("SELECT * FROM reference_images WHERE id=?", (rid,))))
    return {"results": out, "actor": get_actor(actor_id)}


def _check_consistency(actor_id: int, res: Dict[str, Any]) -> Dict[str, Any]:
    """Reject a reference whose face does not resemble the actor's existing references,
    so one wrong photo cannot silently change who the actor's prototype represents."""
    import numpy as np
    from .analysis import actor_prototype
    existing = [json.loads(r["embedding"]) for r in db.q(
        "SELECT embedding FROM reference_images WHERE actor_id=? AND status='enrolled' AND embedding IS NOT NULL", (actor_id,))]
    proto = actor_prototype(existing)
    if proto is None:
        return res
    sim = float(np.dot(np.asarray(res["embedding"], dtype=np.float32), proto))
    if sim < settings.THRESHOLDS["identity_uncertain_lower"]:
        return {"status": "rejected", "face_confidence": res.get("face_confidence"),
                "note": f"Face does not resemble this actor's other references (similarity {sim:.2f} < "
                        f"{settings.THRESHOLDS['identity_uncertain_lower']}). Check it is the same person."}
    res["note"] = f"Similarity to existing references {sim:.2f}."
    return res


@app.post("/api/actors/{actor_id}/references/reprocess")
def reprocess_references(actor_id: int):
    """Retry enrolment for photos stored while the models were unavailable."""
    from .analysis import embed_reference
    for r in db.q("SELECT * FROM reference_images WHERE actor_id=? AND status='pending_model'", (actor_id,)):
        res = embed_reference(settings.REFERENCE_DIR / r["filename"])
        db.update("reference_images", r["id"], {"status": res["status"], "note": res.get("note"),
                                                "face_confidence": res.get("face_confidence"),
                                                "embedding": json.dumps(res["embedding"]) if res.get("embedding") else None})
    return get_actor(actor_id)


@app.delete("/api/actors/{actor_id}/references/{ref_id}")
def delete_reference(actor_id: int, ref_id: int):
    r = db.q1("SELECT * FROM reference_images WHERE id=? AND actor_id=?", (ref_id, actor_id))
    if not r:
        raise HTTPException(404, "Reference not found")
    (settings.REFERENCE_DIR / r["filename"]).unlink(missing_ok=True)
    db.execute("DELETE FROM reference_images WHERE id=?", (ref_id,))
    return get_actor(actor_id)


# ---------------------------------------------------------------- marketplace (prototype)
class LicenceIn(BaseModel):
    kind: str = Field("offer", pattern="^(offer|agreement)$")
    status: str = "listed"
    licensee: Optional[str] = None
    title: str
    permitted_uses: Optional[str] = None
    channels: Optional[str] = None
    territories: Optional[str] = None
    start_date: Optional[str] = None
    end_date: Optional[str] = None
    max_uses: Optional[int] = None
    ai_alteration_allowed: bool = False
    voice_cloning_allowed: bool = False
    prohibited_uses: Optional[str] = None
    fee: Optional[str] = None


@app.post("/api/actors/{actor_id}/licences")
def add_licence(actor_id: int, l: LicenceIn):
    _actor_or_404(actor_id)
    data = l.model_dump()
    data.update(actor_id=actor_id, ai_alteration_allowed=int(l.ai_alteration_allowed),
                voice_cloning_allowed=int(l.voice_cloning_allowed), created_at=time.time())
    db.insert("licences", data)
    return get_actor(actor_id)


class RequestIn(BaseModel):
    request_type: str = Field("booking", pattern="^(booking|likeness_licence)$")
    producer: str
    production: str
    role_or_use: Optional[str] = None
    dates: Optional[str] = None
    message: Optional[str] = None


@app.post("/api/actors/{actor_id}/requests")
def add_request(actor_id: int, r: RequestIn):
    _actor_or_404(actor_id)
    data = r.model_dump()
    data.update(actor_id=actor_id, status="submitted", created_at=time.time())
    db.insert("booking_requests", data)
    return get_actor(actor_id)


class RequestStatusIn(BaseModel):
    status: str = Field(..., pattern="^(submitted|accepted|declined|changes_requested|cancelled)$")


@app.post("/api/requests/{req_id}/status")
def set_request_status(req_id: int, s: RequestStatusIn):
    r = db.q1("SELECT * FROM booking_requests WHERE id=?", (req_id,))
    if not r:
        raise HTTPException(404, "Request not found")
    db.update("booking_requests", req_id, {"status": s.status})
    return get_actor(r["actor_id"])


# ---------------------------------------------------------------- videos and jobs
@app.post("/api/videos")
async def upload_video(file: UploadFile = File(...), actor_ids: str = Form(""), source_url: str = Form(""),
                       source_id: str = Form(""), title: str = Form(""), publisher: str = Form(""),
                       discovery_query: str = Form(""), permitted: bool = Form(False)):
    if not permitted:
        raise HTTPException(400, "Confirm that you are permitted to submit this video for analysis.")
    ext = Path(file.filename or "").suffix.lower()
    if ext not in settings.ALLOWED_VIDEO_EXT:
        raise HTTPException(400, f"Unsupported video type '{ext}'.")
    ids = [int(x) for x in actor_ids.split(",") if x.strip()]
    try:
        ids = resolve_actor_ids(ids)
    except IngestError as e:
        raise HTTPException(400, str(e))
    dest = settings.VIDEO_DIR / f"{uuid.uuid4().hex}{ext}"
    size = 0
    with open(dest, "wb") as fh:
        while chunk := await file.read(1 << 20):
            size += len(chunk)
            if size > settings.MAX_UPLOAD_MB * 1e6:
                fh.close()
                dest.unlink(missing_ok=True)
                raise HTTPException(413, f"File larger than {settings.MAX_UPLOAD_MB} MB.")
            fh.write(chunk)
    vid = register_video(dest, "upload", {"original_name": file.filename, "source_url": source_url or None,
                                          "source_id": source_id or None, "title": title or file.filename,
                                          "publisher": publisher or None, "discovery_query": discovery_query or None,
                                          "adapter_name": "manual-upload"})
    job_id = create_job(vid, ids)
    worker.wake()
    return {"job_id": job_id, "video_id": vid, "status": "queued", "status_url": f"/api/jobs/{job_id}"}


class LinkIn(BaseModel):
    url: str
    mode: str = Field("auto", pattern="^(auto|direct|ytdlp)$")
    actor_ids: List[int] = []
    title: Optional[str] = None
    publisher: Optional[str] = None
    source_id: Optional[str] = None
    discovery_query: Optional[str] = None
    permitted: bool = False


@app.post("/api/videos/link")
def submit_video_link(l: LinkIn):
    """Paste-a-link intake: the server downloads the video (direct file link or yt-dlp), then analyses it."""
    if not l.permitted:
        raise HTTPException(400, "Confirm that you are permitted to download and analyse this video.")
    try:
        return submit_link(l.url, l.mode, l.actor_ids,
                           {"title": l.title or None, "publisher": l.publisher or None, "source_id": l.source_id or None,
                            "discovery_query": l.discovery_query or None, "adapter_name": f"paste-a-link ({l.mode})"})
    except IngestError as e:
        raise HTTPException(400, str(e))


class IngestIn(BaseModel):
    media_path: Optional[str] = None      # a local file under FYP_INGEST_ROOTS, or
    media_url: Optional[str] = None       # a link the server fetches itself (direct file or yt-dlp)
    fetch_mode: str = Field("auto", pattern="^(auto|direct|ytdlp)$")
    source_url: Optional[str] = None
    source_id: Optional[str] = None
    title: Optional[str] = None
    publisher: Optional[str] = None
    discovery_query: Optional[str] = None
    discovered_at: Optional[str] = None
    adapter_name: Optional[str] = None
    actor_ids: List[int] = []
    extra: Dict[str, Any] = {}


@app.post("/api/ingest")
def ingest(c: IngestIn):
    """Scraper / adapter boundary. See prototype/docs/SCRAPER_ADAPTER.md."""
    data = c.model_dump()
    media_url, mode = data.pop("media_url"), data.pop("fetch_mode")
    try:
        if data["media_path"] and media_url:
            raise IngestError("Give either media_path or media_url, not both.")
        if media_url:
            data.pop("media_path")
            ids = data.pop("actor_ids")
            data["adapter_name"] = data["adapter_name"] or "adapter (link)"
            return submit_link(media_url, mode, ids, data, origin="adapter")
        if not data["media_path"]:
            raise IngestError("media_path or media_url is required.")
        return submit_candidate(CandidateVideo(**data))
    except IngestError as e:
        raise HTTPException(400, str(e))


@app.get("/api/videos/{video_id}/media")
def video_media(video_id: int):
    v = db.q1("SELECT stored_path FROM videos WHERE id=?", (video_id,))
    if not v or not v["stored_path"] or not Path(v["stored_path"]).is_file():
        raise HTTPException(404, "Video not found")
    return FileResponse(v["stored_path"])


@app.get("/api/jobs")
def list_jobs(review_status: Optional[str] = None):
    if review_status:
        js = db.q("SELECT * FROM jobs WHERE review_status=? ORDER BY id DESC", (review_status,))
    else:
        js = db.q("SELECT * FROM jobs ORDER BY id DESC")
    return [_job_public(j) for j in js]


@app.get("/api/jobs/{job_id}")
def get_job(job_id: int):
    j = db.q1("SELECT * FROM jobs WHERE id=?", (job_id,))
    if not j:
        raise HTTPException(404, "Job not found")
    return _job_public(j, full=True)


@app.post("/api/jobs/{job_id}/retry")
def retry_job(job_id: int):
    j = db.q1("SELECT * FROM jobs WHERE id=?", (job_id,))
    if not j:
        raise HTTPException(404, "Job not found")
    if j["status"] in ("queued", "running"):
        raise HTTPException(409, "Job is already queued or running.")
    v = db.q1("SELECT stored_path FROM videos WHERE id=?", (j["video_id"],))
    new_id = create_job(j["video_id"], json.loads(j["actor_ids"]), with_download=not (v and v["stored_path"]))
    worker.wake()
    return {"job_id": new_id}


class ReviewIn(BaseModel):
    review_status: str = Field(..., pattern="^(unreviewed|follow_up|no_action|escalated)$")
    reviewer: Optional[str] = None
    note: Optional[str] = None


@app.post("/api/jobs/{job_id}/review")
def review_job(job_id: int, r: ReviewIn):
    if not db.q1("SELECT id FROM jobs WHERE id=?", (job_id,)):
        raise HTTPException(404, "Job not found")
    db.update("jobs", job_id, {"review_status": r.review_status})
    db.insert("review_events", {"job_id": job_id, "review_status": r.review_status, "reviewer": r.reviewer,
                                "note": r.note, "created_at": time.time()})
    return get_job(job_id)


# ---------------------------------------------------------------- static
settings.ensure_dirs()
app.mount("/media/references", StaticFiles(directory=settings.REFERENCE_DIR), name="references")
app.mount("/media/evidence", StaticFiles(directory=settings.EVIDENCE_DIR), name="evidence")
app.mount("/", StaticFiles(directory=settings.FRONTEND_DIR, html=True), name="frontend")
