"""REST API for the frontend (marketplace) and the AI pipeline.

Run:   python -m capture.cli serve        (or: uvicorn capture.api:app --port 8000)   docs: /docs

Everything another pipeline needs goes through here: actor registry, captured videos + labels + evidence,
media files, the AI analysis queue, run logs and the dataset export.
"""
import logging
import shutil
import threading
from pathlib import Path
from typing import List, Optional

from fastapi import BackgroundTasks, FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, PlainTextResponse, RedirectResponse
from pydantic import BaseModel, Field

from capture import actors, config, dataset, db, face_verify, pipeline, storage
from capture import statuses as S

logging.basicConfig(level=logging.INFO)
app = FastAPI(title="Actor capture pipeline", version="0.2.0",
              description="YouTube data capture for onboarded actors + hand-off to the deepfake AI pipeline.")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

_conn = None
_conn_lock = threading.Lock()


def conn():
    global _conn
    with _conn_lock:
        if _conn is None:
            _conn = db.connect()
            actors.sync_to_db(_conn)
        return _conn


# ---------------------------------------------------------------- models
class ChannelIn(BaseModel):
    kind: str = Field(default="official", pattern="^(official|trusted)$")
    channel_id: Optional[str] = None      # UC...
    handle: Optional[str] = None          # @name
    name: Optional[str] = None


class ActorIn(BaseModel):
    name: str
    aliases: List[str] = []
    official_channels: List[ChannelIn] = []
    trusted_channels: List[ChannelIn] = []
    keywords: List[str] = []
    real_queries: Optional[List[str]] = None
    fake_queries: Optional[List[str]] = None
    reference_videos: List[dict] = []
    bio: Optional[str] = None


class ActorPatch(BaseModel):
    name: Optional[str] = None
    aliases: Optional[List[str]] = None
    keywords: Optional[List[str]] = None
    real_queries: Optional[List[str]] = None
    fake_queries: Optional[List[str]] = None
    reference_videos: Optional[List[dict]] = None
    bio: Optional[str] = None
    active: Optional[bool] = None


class CaptureIn(BaseModel):
    limit_per_query: int = Field(default=config.RESULTS_PER_QUERY, ge=1, le=50)
    max_downloads: int = Field(default=config.MAX_DOWNLOADS_PER_RUN, ge=0, le=200)


class SubmissionIn(BaseModel):
    actor_id: str
    url: str


class LabelIn(BaseModel):
    label: str = Field(pattern="^(real|fake|unknown)$")
    note: Optional[str] = None
    reviewer: Optional[str] = None


class AnalysisIn(BaseModel):
    verdict: str = Field(pattern="^(real|fake|uncertain)$")
    fake_score: Optional[float] = Field(default=None, ge=0, le=1)
    stage: Optional[str] = None           # e.g. "stage1_p3_temporal_pe", "stage2_skyra"
    model: Optional[str] = None
    details: dict = {}


# ---------------------------------------------------------------- helpers
def _actor_or_404(actor_id):
    a = db.get_actor(conn(), actor_id)
    if not a:
        raise HTTPException(404, f"unknown actor {actor_id}")
    return a


def _has_file(v):
    if v.get("local_path"):
        return Path(v["local_path"]).exists()
    st = storage.get_storage()
    if not v.get("storage_key"):
        return False
    if st.kind == "local":
        return st.exists(v["storage_key"])
    return bool(v.get("storage_ref"))


def _video_out(v, latest_run_id=None):
    v = dict(v)
    v["analysis"] = db.latest_analysis(conn(), v["id"])
    by_kind = db.labels_by_kind(conn(), v["id"])
    v["labels"] = {k: {"label": r["label"], "source": r["source"], "score": r["score"], "at": r["created_at"]}
                   for k, r in by_kind.items()}
    v["has_file"] = _has_file(v)
    v["file_url"] = f"/api/videos/{v['id']}/file" if v["has_file"] else None
    st = storage.get_storage()
    v["drive_url"] = st.web_link(v.get("storage_ref")) if st.kind == "gdrive" else None
    v["evidence_urls"] = [f"/api/videos/{v['id']}/evidence/{i}"
                          for i, e in enumerate(v.get("face_evidence") or []) if e.get("frame_path") or e.get("key")]
    if latest_run_id is not None:
        v["is_new"] = v.get("run_id") == latest_run_id
    v.pop("local_path", None)
    return v


def _run_job(job_id, fn, *args, **kw):
    c = db.connect()

    def progress(p):
        db.update_job(c, job_id, progress=p)
    try:
        db.update_job(c, job_id, status="running")
        if "progress" in kw:
            kw["progress"] = progress
        result = fn(c, *args, **kw)
        db.update_job(c, job_id, status="done", progress={"result": result})
    except Exception as e:
        logging.exception("job %s failed", job_id)
        db.update_job(c, job_id, status="failed", error=e)
    finally:
        c.close()


def _serve_media(key, local_path, media_type, ref=None):
    if local_path and Path(local_path).exists():
        return FileResponse(local_path, media_type=media_type)
    st = storage.get_storage()
    if key and st.kind == "local" and st.exists(key):
        return FileResponse(st.local_copy(key), media_type=media_type)
    if key and st.kind == "s3":
        return RedirectResponse(st.url(key))
    if key and st.kind == "gdrive" and ref:
        return FileResponse(st.local_copy(key, ref), media_type=media_type)   # cached copy, else downloaded
    raise HTTPException(404, "file not available")


# ---------------------------------------------------------------- health / dashboard
@app.get("/", include_in_schema=False)
def dashboard():
    """Small monitoring page for testing / the demo (the real UI is the marketplace frontend)."""
    return FileResponse(config.CAPTURE_DIR / "static" / "index.html")


@app.get("/api/health")
def health():
    last = db.last_finished_run(conn())
    st = storage.get_storage()
    return {"ok": True, "db": conn().dialect, "storage": st.kind,
            "media_folder": st.folder_link() if st.kind == "gdrive" else str(getattr(st, "root", "")),
            "ai_push": bool(config.AI_PIPELINE_URL), "last_run": last}


# ---------------------------------------------------------------- actor registry
@app.get("/api/actors")
def list_actors(include_inactive: bool = True):
    stats = dataset.summary(conn())
    out = []
    for a in db.list_actors(conn(), active_only=not include_inactive):
        p = a.pop("profile")
        a.update(bio=p.get("bio"), photo_url=f"/api/actors/{a['id']}/photo",
                 enrolled=face_verify.load_gallery(a["id"]) is not None, stats=stats.get(a["id"], {}),
                 channels=db.list_channels(conn(), a["id"]))
        out.append(a)
    return out


@app.post("/api/actors", status_code=201)
def create_actor(body: ActorIn):
    data = body.model_dump()
    return actors.create_actor(conn(), **data)


@app.get("/api/actors/{actor_id}")
def get_actor(actor_id: str):
    _actor_or_404(actor_id)
    p = actors.load_profile(conn(), actor_id)
    a = db.get_actor(conn(), actor_id)
    p.update(reference_count=a["reference_count"], enrolled_at=a["enrolled_at"],
             enrolled=face_verify.load_gallery(actor_id) is not None,
             stats=dataset.summary(conn()).get(actor_id, {}),
             reference_images=[x.name for x in actors.reference_images(actor_id)],
             photo_url=f"/api/actors/{actor_id}/photo")
    return p


@app.patch("/api/actors/{actor_id}")
def patch_actor(actor_id: str, body: ActorPatch):
    _actor_or_404(actor_id)
    db.update_actor(conn(), actor_id, **body.model_dump(exclude_none=True))
    return get_actor(actor_id)


@app.get("/api/actors/{actor_id}/channels")
def list_channels(actor_id: str):
    _actor_or_404(actor_id)
    return db.list_channels(conn(), actor_id)


@app.post("/api/actors/{actor_id}/channels", status_code=201)
def add_channel(actor_id: str, body: ChannelIn):
    _actor_or_404(actor_id)
    if not (body.channel_id or body.handle or body.name):
        raise HTTPException(422, "give channel_id, handle or name")
    db.add_channel(conn(), actor_id, body.kind, body.channel_id, body.handle, body.name)
    return db.list_channels(conn(), actor_id)


@app.delete("/api/actors/{actor_id}/channels/{channel_row_id}")
def delete_channel(actor_id: str, channel_row_id: int):
    if not db.delete_channel(conn(), actor_id, channel_row_id):
        raise HTTPException(404, "no such channel")
    return db.list_channels(conn(), actor_id)


@app.get("/api/actors/{actor_id}/photo")
def actor_photo(actor_id: str):
    imgs = actors.reference_images(actor_id)
    if not imgs:
        crops = sorted((config.REFERENCE_CACHE_DIR / actor_id / "crops").glob("*.jpg"))
        if not crops:
            raise HTTPException(404, "no reference images")
        imgs = crops
    return FileResponse(imgs[0])


@app.post("/api/actors/{actor_id}/references")
async def upload_references(actor_id: str, files: List[UploadFile] = File(...)):
    _actor_or_404(actor_id)
    d = actors.actor_dir(actor_id) / "references" / "images"
    d.mkdir(parents=True, exist_ok=True)
    saved = []
    for f in files:
        ext = Path(f.filename or "").suffix.lower()
        if ext not in face_verify.IMAGE_EXTS:
            continue
        name = f"upload_{len(list(d.iterdir())):03d}{ext}"
        with open(d / name, "wb") as out:
            shutil.copyfileobj(f.file, out)
        saved.append(name)
    return {"saved": saved}


@app.post("/api/actors/{actor_id}/enroll", status_code=202)
def enroll_actor(actor_id: str, bg: BackgroundTasks):
    _actor_or_404(actor_id)
    job = db.create_job(conn(), "enroll", actor_id, {})
    bg.add_task(_run_job, job, pipeline.enroll, actor_id)
    return {"job_id": job}


@app.get("/api/actors/{actor_id}/references/contact-sheet")
def contact_sheet(actor_id: str):
    p = config.REFERENCE_CACHE_DIR / actor_id / "contact_sheet.jpg"
    if not p.exists():
        raise HTTPException(404, "not enrolled yet")
    return FileResponse(p)


@app.post("/api/actors/{actor_id}/capture", status_code=202)
def capture(actor_id: str, bg: BackgroundTasks, body: CaptureIn = CaptureIn()):
    _actor_or_404(actor_id)
    job = db.create_job(conn(), "capture", actor_id, body.model_dump())
    bg.add_task(_run_job, job, pipeline.run_capture, actor_id, limit_per_query=body.limit_per_query,
                max_downloads=body.max_downloads, progress=None)
    return {"job_id": job}


@app.get("/api/jobs/{job_id}")
def get_job(job_id: int):
    j = db.get_job(conn(), job_id)
    if not j:
        raise HTTPException(404, "no such job")
    return j


# ---------------------------------------------------------------- runs (scheduler log)
@app.get("/api/runs")
def list_runs(limit: int = Query(20, le=200)):
    return db.list_runs(conn(), limit)


@app.get("/api/runs/latest")
def latest_run():
    r = db.last_finished_run(conn())
    if not r:
        raise HTTPException(404, "no finished run yet")
    return r


@app.post("/api/runs", status_code=202)
def start_run(bg: BackgroundTasks):
    """Trigger the daily crawl now (all active actors)."""
    if db.active_run(conn()):
        raise HTTPException(409, "a run is already in progress")
    job = db.create_job(conn(), "run", None, {})
    bg.add_task(_run_job, job, pipeline.run_daily, kind="manual", progress=None)
    return {"job_id": job}


# ---------------------------------------------------------------- videos
@app.get("/api/videos")
def list_videos(actor_id: Optional[str] = None, status: Optional[str] = None, label: Optional[str] = None,
                face_decision: Optional[str] = None, track: Optional[str] = None,
                new: bool = Query(False, description="only videos first found in the latest finished run"),
                since: Optional[str] = Query(None, description="ISO time: only videos first seen after it"),
                limit: int = Query(200, le=1000)):
    last = db.last_finished_run(conn())
    latest_id = last["id"] if last else None
    run_id = (latest_id if latest_id is not None else -1) if new else None
    rows = db.list_videos(conn(), actor_id, status, label, face_decision, limit, run_id=run_id, since=since,
                          track=track)
    return [_video_out(v, latest_id) for v in rows]


@app.get("/api/actors/{actor_id}/videos")
def actor_videos(actor_id: str, status: Optional[str] = None, label: Optional[str] = None,
                 face_decision: Optional[str] = None, track: Optional[str] = None, new: bool = False,
                 since: Optional[str] = None, limit: int = Query(200, le=1000)):
    _actor_or_404(actor_id)
    return list_videos(actor_id, status, label, face_decision, track, new, since, limit)


@app.get("/api/videos/{video_id}")
def get_video(video_id: int):
    v = db.get_video(conn(), video_id)
    if not v:
        raise HTTPException(404, "no such video")
    return _video_out(v)


@app.get("/api/videos/{video_id}/file")
def video_file(video_id: int):
    v = db.get_video(conn(), video_id)
    if not v:
        raise HTTPException(404, "no such video")
    return _serve_media(v.get("storage_key"), v.get("local_path"), "video/mp4", v.get("storage_ref"))


@app.get("/api/videos/{video_id}/evidence/{n}")
def evidence(video_id: int, n: int):
    v = db.get_video(conn(), video_id)
    ev = (v or {}).get("face_evidence") or []
    if n >= len(ev):
        raise HTTPException(404, "no evidence frame")
    return _serve_media(ev[n].get("key"), ev[n].get("frame_path"), "image/jpeg", ev[n].get("ref"))


@app.get("/api/videos/{video_id}/labels")
def video_labels(video_id: int):
    """Full label history (weak, model, human) and which one is final."""
    if not db.get_video(conn(), video_id):
        raise HTTPException(404, "no such video")
    hist = db.label_history(conn(), video_id)
    final = db.final_label(db.labels_by_kind(conn(), video_id))
    return {"final": final, "history": hist}


@app.patch("/api/videos/{video_id}/label")
def set_label(video_id: int, body: LabelIn):
    """Reviewer (human) label. Always wins over model and weak labels."""
    if not db.get_video(conn(), video_id):
        raise HTTPException(404, "no such video")
    db.add_label(conn(), video_id, "human", body.label, source=body.reviewer or "reviewer",
                 reasons=[body.note or "set by reviewer"])
    return get_video(video_id)


@app.post("/api/submissions", status_code=202)
def submit(body: SubmissionIn, bg: BackgroundTasks):
    _actor_or_404(body.actor_id)
    job = db.create_job(conn(), "submission", body.actor_id, body.model_dump())
    bg.add_task(_run_job, job, pipeline.submit_url, body.actor_id, body.url)
    return {"job_id": job}


# ---------------------------------------------------------------- AI pipeline hand-off
@app.get("/api/analysis/queue")
def analysis_queue(limit: int = Query(20, le=200)):
    """Videos where the actor was confirmed and no AI result exists yet."""
    rows = conn().query(f"""SELECT * FROM videos WHERE status IN ({','.join('?' * len(S.READY_FOR_ANALYSIS))})
                            AND COALESCE(analysis_status,'pending') != 'done' ORDER BY id LIMIT ?""",
                        list(S.READY_FOR_ANALYSIS) + [limit])
    from capture.ai_bridge import payload
    return [payload(r) for r in rows]


@app.post("/api/videos/{video_id}/analysis")
def post_analysis(video_id: int, body: AnalysisIn):
    if not db.get_video(conn(), video_id):
        raise HTTPException(404, "no such video")
    db.add_analysis(conn(), video_id, body.verdict, body.fake_score, body.stage, body.model, body.details)
    db.update_video(conn(), video_id, status=S.ANALYSED)
    return get_video(video_id)


# ---------------------------------------------------------------- dataset
@app.get("/api/dataset/summary")
def dataset_summary():
    return dataset.summary(conn())


@app.get("/api/dataset/export")
def export(actor_id: Optional[str] = None, format: str = Query("json", pattern="^(json|csv)$"),
           only_downloaded: bool = True):
    recs = dataset.rows(conn(), actor_id, only_downloaded)
    if format == "csv":
        return PlainTextResponse(dataset.to_csv(recs), media_type="text/csv")
    return recs
