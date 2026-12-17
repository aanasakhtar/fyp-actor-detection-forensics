"""
Candidate-video intake: the single entry point used by both the upload form
and a future web scraper / discovery adapter.

A scraper does NOT need to know anything about the models. It hands over a
`CandidateVideo` (a local media file it is permitted to process plus source
metadata) and gets back a job id to poll. See prototype/docs/SCRAPER_ADAPTER.md.

    from prototype.backend.ingest import CandidateVideo, submit_candidate
    job = submit_candidate(CandidateVideo(
        media_path="/data/incoming/abc123.mp4",
        source_id="youtube:abc123",
        source_url="https://www.youtube.com/watch?v=abc123",
        title="...", publisher="...", discovery_query="actor name + ai ad",
        adapter_name="youtube-scraper-v0",
    ))
    print(job["job_id"])

Or over HTTP: POST /api/ingest with the same fields as JSON.
"""

from __future__ import annotations

import json
import shutil
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from . import db, settings


class IngestError(ValueError):
    pass


@dataclass
class CandidateVideo:
    media_path: str                       # local file the adapter downloaded / was given; must be under FYP_INGEST_ROOTS
    source_url: Optional[str] = None      # where the video was found
    source_id: Optional[str] = None       # stable id from the source platform, e.g. "youtube:abc123"
    title: Optional[str] = None
    publisher: Optional[str] = None       # channel / page / account that published it
    discovery_query: Optional[str] = None # the search query or watch rule that found it
    discovered_at: Optional[str] = None   # ISO-8601 time the adapter found it
    adapter_name: Optional[str] = None    # which adapter submitted it
    actor_ids: List[int] = field(default_factory=list)  # empty = all consenting actors with enrolled references
    extra: Dict[str, Any] = field(default_factory=dict) # anything else the adapter wants kept (JSON-serialisable)
    copy_into_store: bool = True          # copy the file into prototype/data/videos (recommended)


def _check_ingest_path(p: Path) -> Path:
    rp = p.expanduser().resolve()
    if not any(rp == root or root in rp.parents for root in settings.INGEST_ROOTS):
        roots = ", ".join(str(r) for r in settings.INGEST_ROOTS)
        raise IngestError(f"media_path must be inside an allowed ingest root ({roots}); set FYP_INGEST_ROOTS to change this.")
    if not rp.is_file():
        raise IngestError(f"media_path does not exist or is not a file: {rp}")
    if rp.suffix.lower() not in settings.ALLOWED_VIDEO_EXT:
        raise IngestError(f"Unsupported video type '{rp.suffix}'. Allowed: {sorted(settings.ALLOWED_VIDEO_EXT)}")
    return rp


def resolve_actor_ids(actor_ids: List[int]) -> List[int]:
    if actor_ids:
        found = {r["id"] for r in db.q(f"SELECT id FROM actors WHERE id IN ({','.join('?' * len(actor_ids))})",
                                        tuple(int(a) for a in actor_ids))}
        missing = [a for a in actor_ids if int(a) not in found]
        if missing:
            raise IngestError(f"Unknown actor id(s): {missing}")
        return [int(a) for a in actor_ids]
    return [r["id"] for r in db.q("SELECT id FROM actors WHERE monitoring_consent = 1")]


DOWNLOAD_STAGE = ("download", "Fetch video from link")


def create_job(video_id: int, actor_ids: List[int], with_download: bool = False) -> int:
    from .analysis import STAGES
    stages = {k: {"label": lbl, "state": "pending", "message": None}
              for k, lbl in ([DOWNLOAD_STAGE] if with_download else []) + STAGES}
    return db.insert("jobs", {"video_id": video_id, "actor_ids": json.dumps(actor_ids), "status": "queued",
                              "stage": None, "progress": 0.0, "stages": json.dumps(stages),
                              "created_at": time.time()})


def register_video(stored_path: Optional[Path], origin: str, meta: Dict[str, Any]) -> int:
    """`stored_path` is None for a link whose video has not been downloaded yet."""
    return db.insert("videos", {"stored_path": str(stored_path) if stored_path else "", "origin": origin,
                                "original_name": meta.get("original_name"),
                                "source_id": meta.get("source_id"), "source_url": meta.get("source_url"),
                                "title": meta.get("title"), "publisher": meta.get("publisher"),
                                "discovery_query": meta.get("discovery_query"),
                                "discovered_at": meta.get("discovered_at"),
                                "adapter_name": meta.get("adapter_name"),
                                "extra": json.dumps(meta.get("extra") or {}), "created_at": time.time()})


def submit_link(url: str, mode: str = "auto", actor_ids: Optional[List[int]] = None,
                meta: Optional[Dict[str, Any]] = None, origin: str = "link") -> Dict[str, Any]:
    """Queue a video that the server downloads from `url` (direct file link or yt-dlp) before analysing it.

    The download runs in the analysis worker as the job's first stage ("Fetch video from link"), so the
    request returns at once and the case page shows download progress. Fields left empty in `meta`
    (title, publisher, source_id) are filled from the platform's metadata when yt-dlp provides it.
    """
    from .fetch import MODES, FetchError, check_url
    settings.ensure_dirs()
    try:
        url = check_url(url)
    except FetchError as e:
        raise IngestError(str(e))
    if mode not in MODES:
        raise IngestError(f"Unknown download method '{mode}'. Use one of {', '.join(MODES)}.")
    ids = resolve_actor_ids(list(actor_ids or []))
    meta = dict(meta or {})
    meta.setdefault("source_url", url)
    meta["source_url"] = meta["source_url"] or url
    extra = dict(meta.get("extra") or {})
    extra["fetch"] = {"url": url, "mode": mode, "state": "pending"}
    meta["extra"] = extra
    video_id = register_video(None, origin, meta)
    job_id = create_job(video_id, ids, with_download=True)
    from .worker import worker
    worker.wake()
    return {"job_id": job_id, "video_id": video_id, "status": "queued", "status_url": f"/api/jobs/{job_id}"}


def submit_candidate(c: CandidateVideo) -> Dict[str, Any]:
    """Validate, store and queue a candidate video. Returns {"job_id", "video_id", "status"}."""
    settings.ensure_dirs()
    src = _check_ingest_path(Path(c.media_path))
    actor_ids = resolve_actor_ids(c.actor_ids)
    if c.copy_into_store:
        dest = settings.VIDEO_DIR / f"{uuid.uuid4().hex}{src.suffix.lower()}"
        shutil.copy2(src, dest)
    else:
        dest = src
    meta = asdict(c)
    meta["original_name"] = src.name
    video_id = register_video(dest, "adapter", meta)
    job_id = create_job(video_id, actor_ids)
    from .worker import worker
    worker.wake()
    return {"job_id": job_id, "video_id": video_id, "status": "queued", "status_url": f"/api/jobs/{job_id}"}
