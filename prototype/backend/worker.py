"""
Single background worker thread. Jobs live in SQLite, so queued jobs survive a
restart; a job left 'running' by a crash is re-queued at start-up.
"""

from __future__ import annotations

import json
import threading
import time
import traceback
from pathlib import Path

from . import db, remote_worker, settings
from .analysis import analyse_video


class Worker:
    def __init__(self) -> None:
        self._event = threading.Event()
        self._thread = None
        self._stop = False

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        db.execute("UPDATE jobs SET status='queued', stage=NULL, progress=0 WHERE status='running'")
        self._thread = threading.Thread(target=self._loop, name="analysis-worker", daemon=True)
        self._thread.start()

    def wake(self) -> None:
        self._event.set()

    def stop(self) -> None:
        self._stop = True
        self._event.set()

    def _loop(self) -> None:
        while not self._stop:
            remote_worker.requeue_stale()
            if remote_worker.online():
                # A GPU worker is connected: it takes the analysis. This server only downloads
                # pasted links first, so the worker can fetch the file from here.
                job = db.q1("SELECT j.* FROM jobs j JOIN videos v ON v.id = j.video_id "
                            "WHERE j.status='queued' AND v.stored_path IS NULL ORDER BY j.id LIMIT 1")
                if job is not None:
                    self.fetch_only(job["id"])
                    continue
            else:
                job = db.q1("SELECT * FROM jobs WHERE status='queued' ORDER BY id LIMIT 1")
                if job is not None:
                    self.run_job(job["id"])
                    continue
            self._event.wait(timeout=5)
            self._event.clear()

    def _take(self, job_id: int) -> bool:
        """Mark a queued job as running, unless something else (a GPU worker) took it first."""
        return bool(db.execute_count("UPDATE jobs SET status='running', started_at=?, error=NULL "
                                     "WHERE id=? AND status='queued'", (time.time(), job_id)))

    def fetch_only(self, job_id: int) -> None:
        if not self._take(job_id):
            return
        job = db.q1("SELECT * FROM jobs WHERE id=?", (job_id,))
        video = db.q1("SELECT * FROM videos WHERE id=?", (job["video_id"],))
        video, _ = self._fetch(job_id, job, video)
        if video is not None:  # fetched: back in the queue for the GPU worker (or this CPU if it goes away)
            db.execute("UPDATE jobs SET status='queued' WHERE id=? AND status='running'", (job_id,))

    def run_job(self, job_id: int) -> None:
        if not self._take(job_id):
            return
        job = db.q1("SELECT * FROM jobs WHERE id=?", (job_id,))
        video = db.q1("SELECT * FROM videos WHERE id=?", (job["video_id"],))

        def on_update(stages, key, progress):
            db.update("jobs", job_id, {"stages": json.dumps(stages), "stage": key, "progress": float(progress)})

        try:
            prior_stages = json.loads(job["stages"]) if job["stages"] else None
            if not video["stored_path"]:
                video, prior_stages = self._fetch(job_id, job, video)
                if video is None:
                    return
            actor_ids = json.loads(job["actor_ids"])
            actors = []
            for aid in actor_ids:
                a = db.q1("SELECT id, name, monitoring_consent FROM actors WHERE id=?", (aid,))
                if not a or not a["monitoring_consent"]:
                    continue  # only consenting actors' references are matched
                refs = db.q("SELECT embedding FROM reference_images WHERE actor_id=? AND approved=1 "
                            "AND status='enrolled' AND embedding IS NOT NULL", (aid,))
                a["embeddings"] = [json.loads(r["embedding"]) for r in refs]
                actors.append(a)
            result = analyse_video(Path(video["stored_path"]), actors, job_id, on_update, prior_stages)
            result["runner"] = {"kind": "server", "label": settings.RUNNER_LABEL}
            limited = bool(result.get("limitations"))
            db.update("jobs", job_id, {"status": "completed_with_limitations" if limited else "completed",
                                       "result": db.dumps(result), "progress": 1.0, "finished_at": time.time()})
        except Exception as e:
            db.update("jobs", job_id, {"status": "failed", "error": f"{type(e).__name__}: {e}",
                                       "result": db.dumps({"traceback": traceback.format_exc(limit=5)}),
                                       "finished_at": time.time()})

    def _fetch(self, job_id: int, job: dict, video: dict):
        """First stage of a link job: download the video. Returns (video row, stages) or (None, None) on failure."""
        from .fetch import FetchError, fetch_video
        from .ingest import DOWNLOAD_STAGE

        stages = json.loads(job["stages"] or "{}")
        if "download" not in stages:
            stages = {DOWNLOAD_STAGE[0]: {"label": DOWNLOAD_STAGE[1], "state": "pending", "message": None}, **stages}
        extra = json.loads(video["extra"] or "{}")
        fetch = extra.get("fetch") or {}
        url = fetch.get("url") or video["source_url"]
        last = [0.0]

        def progress(msg, frac):
            now = time.time()
            if now - last[0] < 0.5 and frac not in (None, 1.0):
                return                      # keep database writes to about two a second
            last[0] = now
            stages["download"].update(state="running", message=msg)
            db.update("jobs", job_id, {"stages": json.dumps(stages), "stage": "download",
                                       "progress": 0.05 * (frac if frac is not None else 0.5)})

        progress(f"Fetching {url}", None)
        try:
            path, meta = fetch_video(url, fetch.get("mode") or "auto", progress)
        except Exception as e:
            msg = str(e) if isinstance(e, FetchError) else f"{type(e).__name__}: {e}"
            stages["download"].update(state="failed", message=msg)
            for k, s in stages.items():
                if k != "download":
                    s.update(state="skipped", message="Not run: the video could not be fetched.")
            fetch.update(state="failed", error=msg)
            extra["fetch"] = fetch
            db.update("videos", video["id"], {"extra": json.dumps(extra)})
            db.update("jobs", job_id, {"status": "failed", "error": f"Could not fetch the video: {msg}",
                                       "stages": json.dumps(stages), "stage": "download", "finished_at": time.time()})
            return None, None

        fetch.update(state="done", fetched_at=time.time(), **meta)
        extra["fetch"] = fetch
        upd = {"stored_path": str(path), "original_name": meta.get("original_name"), "extra": json.dumps(extra)}
        # Keep what the submitter typed; fill only the blanks from the platform's metadata.
        for col, key in (("title", "title"), ("publisher", "publisher"), ("source_id", "source_id")):
            if not video[col] and meta.get(key):
                upd[col] = meta[key]
        db.update("videos", video["id"], upd)
        b = meta.get("bytes") or 0
        size = f"{b / 1e6:.1f} MB" if b >= 100_000 else f"{b / 1e3:.0f} KB" if b else "the video"
        how = f"yt-dlp {meta.get('ytdlp_version')}" if meta.get("method") == "ytdlp" else "direct download"
        stages["download"].update(state="done", message=f"Fetched {size} with {how}"
                                  + (f" ({meta['resolution']})" if meta.get("resolution") else "") + ".")
        db.update("jobs", job_id, {"stages": json.dumps(stages), "stage": "download", "progress": 0.05})
        return db.q1("SELECT * FROM videos WHERE id=?", (video["id"],)), stages


worker = Worker()
