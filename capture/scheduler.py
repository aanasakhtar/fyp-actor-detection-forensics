"""Daily scheduler. Runs the crawl for every active actor once a day and logs each run in `runs`.

    python -m capture.cli scheduler                 # long-running (Docker service / server)
    python -m capture.cli run-daily                 # one run and exit (Windows Task Scheduler / cron)

Self-healing: if the last successful run is older than CAPTURE_CATCH_UP_AFTER_HOURS (machine was off,
crash, Wi-Fi drop) a run starts immediately; a run that died mid-way is closed as 'failed' and its
unfinished downloads simply stay queued for the next run.
"""
import logging
import time
from datetime import datetime, timedelta, timezone

from capture import config, db, pipeline

log = logging.getLogger("capture.scheduler")


def _parse(ts):
    return datetime.fromisoformat(ts) if ts else None


def next_time(at=None, now=None):
    """Next local wall-clock time HH:MM."""
    at = at or config.SCHEDULE_AT
    now = now or datetime.now()
    hh, mm = (int(x) for x in at.split(":"))
    t = now.replace(hour=hh, minute=mm, second=0, microsecond=0)
    return t if t > now else t + timedelta(days=1)


def needs_catch_up(conn):
    last = db.last_finished_run(conn, "daily")
    if not last:
        return True
    age = datetime.now(timezone.utc) - _parse(last["finished_at"])
    return age > timedelta(hours=config.CATCH_UP_AFTER_HOURS)


def run_once(conn=None):
    own = conn is None
    conn = conn or db.connect()
    try:
        run = pipeline.run_daily(conn)
        if run:
            log.info("run %s %s: %s", run["id"], run["status"],
                     {a: c.get("new_videos") for a, c in (run.get("counts") or {}).items()})
        return run
    finally:
        if own:
            conn.close()


def loop(at=None):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    conn = db.connect()
    from capture import actors
    actors.sync_to_db(conn)
    while True:
        try:
            if needs_catch_up(conn):
                log.info("last daily run is missing or too old: running now")
                pipeline.run_daily(conn)
            nt = next_time(at)
            log.info("next run at %s", nt.isoformat(timespec="minutes"))
            while datetime.now() < nt:
                time.sleep(min(300, max(1, (nt - datetime.now()).total_seconds())))
            pipeline.run_daily(conn)
        except Exception:
            log.exception("scheduler iteration failed; retrying in 10 minutes")
            time.sleep(600)
