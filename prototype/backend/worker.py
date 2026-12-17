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

from . import db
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
            job = db.q1("SELECT * FROM jobs WHERE status='queued' ORDER BY id LIMIT 1")
            if job is None:
                self._event.wait(timeout=5)
                self._event.clear()
                continue
            self.run_job(job["id"])

    def run_job(self, job_id: int) -> None:
        job = db.q1("SELECT * FROM jobs WHERE id=?", (job_id,))
        video = db.q1("SELECT * FROM videos WHERE id=?", (job["video_id"],))
        db.update("jobs", job_id, {"status": "running", "started_at": time.time(), "error": None})

        def on_update(stages, key, progress):
            db.update("jobs", job_id, {"stages": json.dumps(stages), "stage": key, "progress": float(progress)})

        try:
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
            result = analyse_video(Path(video["stored_path"]), actors, job_id, on_update)
            limited = bool(result.get("limitations"))
            db.update("jobs", job_id, {"status": "completed_with_limitations" if limited else "completed",
                                       "result": db.dumps(result), "progress": 1.0, "finished_at": time.time()})
        except Exception as e:
            db.update("jobs", job_id, {"status": "failed", "error": f"{type(e).__name__}: {e}",
                                       "result": db.dumps({"traceback": traceback.format_exc(limit=5)}),
                                       "finished_at": time.time()})


worker = Worker()
