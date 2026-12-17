"""Hand downloaded videos to the likeness monitoring prototype and record the outcome.

This is the bridge between the collector (discovery + download) and the detection
prototype in ../prototype (face detection, identity matching, alteration analysis).
It uses the prototype's documented intake API: POST /api/ingest
(see prototype/docs/SCRAPER_ADAPTER.md). The prototype must be running, and its
FYP_INGEST_ROOTS must include this collector's STORAGE_FOLDER.

  python -m collector.send_to_analysis send                  # every downloaded video not sent yet
  python -m collector.send_to_analysis send --ids 3 5        # only these
  python -m collector.send_to_analysis send --actor-id 1     # check against one actor (default: all consenting)
  python -m collector.send_to_analysis sync                  # copy finished results back into the videos table
  python -m collector.send_to_analysis run --wait            # send, then wait and sync

Statuses written back (SRS FR-7.6): 'Sent for analysis' while the job runs, then
'Analysed', 'No usable face' or 'Failed'. status_reason keeps the case number and
the model labels (possible match / possible AI alteration), which still need human review.
"""
import argparse
import json
import os
import time
import urllib.error
import urllib.request

import config
from collector import statuses as S
from db import connect, rows_as_dicts

SERVER = os.getenv("MONITORING_SERVER", "http://127.0.0.1:8000")


class AnalysisServerError(RuntimeError):
    pass


def _call(server, path, body=None):
    req = urllib.request.Request(
        server.rstrip("/") + path,
        data=json.dumps(body, default=str).encode() if body is not None else None,
        headers={"Content-Type": "application/json"},
        method="POST" if body is not None else "GET")
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        try:
            detail = json.loads(e.read()).get("detail")
        except Exception:
            detail = e.reason
        raise AnalysisServerError(f"HTTP {e.code}: {detail}")
    except urllib.error.URLError as e:
        raise AnalysisServerError(f"monitoring server not reachable at {server} ({e.reason})")


def candidate_from_row(row, actor_ids=()):
    """Map one collector row onto the prototype's CandidateVideo fields."""
    discovered = row.get("date_discovered")
    published = row.get("published_at")
    return {
        "media_path": os.path.abspath(row["local_path"]),
        "source_url": row["url"],
        "source_id": f"{row['source'].lower()}:{row['video_id']}",
        "title": row.get("title"),
        "publisher": row.get("uploader"),
        "discovery_query": row.get("discovered_via"),
        "discovered_at": discovered.isoformat() if hasattr(discovered, "isoformat") else discovered,
        "adapter_name": f"collector/{row['source'].lower()}",
        "actor_ids": list(actor_ids),
        "extra": {
            "collector_row_id": row["id"],
            "platform": row["source"],
            "channel_id": row.get("channel_id"),
            "channel_url": row.get("channel_url"),
            "channel_status": row.get("channel_status"),
            "published_at": published.isoformat() if hasattr(published, "isoformat") else published,
            "duration_sec": row.get("duration"),
        },
    }


def rows_to_send(conn, ids=None):
    sql = ("SELECT * FROM videos WHERE status = %s AND local_path IS NOT NULL "
           "AND analysis_job_id IS NULL")
    args = [S.QUEUED]
    if ids:
        sql += " AND id = ANY(%s)"
        args.append(list(ids))
    cur = conn.cursor()
    cur.execute(sql + " ORDER BY id", args)
    return rows_as_dicts(cur)


def send(conn, server=SERVER, ids=None, actor_ids=()):
    """Submit downloaded videos. Returns the number accepted by the monitoring server."""
    sent = 0
    for row in rows_to_send(conn, ids):
        if not os.path.exists(row["local_path"]):
            _set(conn, row["id"], S.MEDIA_NOT_AVAILABLE, "downloaded file is missing")
            continue
        try:
            job = _call(server, "/api/ingest", candidate_from_row(row, actor_ids))
        except AnalysisServerError as e:
            print(f"  #{row['id']} not sent: {e}")
            if "not reachable" in str(e):
                break                      # no point trying the rest
            continue
        cur = conn.cursor()
        cur.execute("UPDATE videos SET status=%s, status_reason=%s, analysis_job_id=%s WHERE id=%s",
                    (S.SENT_FOR_ANALYSIS, f"case {job['job_id']} queued", job["job_id"], row["id"]))
        conn.commit()
        sent += 1
        print(f"  #{row['id']} -> case {job['job_id']}  {server}/#/jobs/{job['job_id']}")
    return sent


def describe(job):
    """Short, cautious summary of a finished job for status_reason."""
    r = job.get("result") or {}
    o = r.get("outcome") or {}
    parts = [f"case {job['id']}", f"identity: {o.get('identity', '?')}", f"alteration: {o.get('alteration', '?')}"]
    if r.get("limitations"):
        parts.append("limitations: " + "; ".join(r["limitations"]))
    parts.append("needs human review")
    return " | ".join(parts)[:500]


def sync(conn, server=SERVER):
    """Copy finished job results into the videos table. Returns how many rows changed."""
    cur = conn.cursor()
    cur.execute("SELECT id, analysis_job_id FROM videos WHERE status=%s AND analysis_job_id IS NOT NULL",
                (S.SENT_FOR_ANALYSIS,))
    changed = 0
    for row_id, job_id in cur.fetchall():
        job = _call(server, f"/api/jobs/{job_id}")
        if job["status"] in ("queued", "running"):
            continue
        if job["status"] == "failed":
            _set(conn, row_id, S.FAILED, f"case {job_id}: {job.get('error')}")
        elif (job.get("result") or {}).get("faces_detected") == 0:
            _set(conn, row_id, S.NO_USABLE_FACE, f"case {job_id}: no face detected in sampled frames")
        else:
            _set(conn, row_id, S.ANALYSED, describe(job))
        changed += 1
    return changed


def wait_and_sync(conn, server=SERVER, poll=3, timeout=3600):
    start = time.time()
    while True:
        sync(conn, server)
        cur = conn.cursor()
        cur.execute("SELECT COUNT(*) FROM videos WHERE status=%s", (S.SENT_FOR_ANALYSIS,))
        left = cur.fetchone()[0]
        if not left or time.time() - start > timeout:
            return left
        print(f"  waiting for {left} case(s)...")
        time.sleep(poll)


def _set(conn, row_id, status, reason):
    cur = conn.cursor()
    cur.execute("UPDATE videos SET status=%s, status_reason=%s WHERE id=%s", (status, reason, row_id))
    conn.commit()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["send", "sync", "run"])
    ap.add_argument("--ids", nargs="+", type=int)
    ap.add_argument("--actor-id", type=int, action="append", default=[])
    ap.add_argument("--server", default=SERVER)
    ap.add_argument("--wait", action="store_true", help="with run: wait until every sent video is analysed")
    args = ap.parse_args()

    conn = connect()
    try:
        if args.cmd in ("send", "run"):
            n = send(conn, args.server, args.ids, args.actor_id)
            print(f"{n} video(s) sent for analysis.")
        if args.cmd == "sync" or (args.cmd == "run" and not args.wait):
            print(f"{sync(conn, args.server)} result(s) updated.")
        if args.cmd == "run" and args.wait:
            left = wait_and_sync(conn, args.server)
            print("All sent videos analysed." if not left else f"{left} still running; run 'sync' later.")
    except AnalysisServerError as e:
        raise SystemExit(str(e))
    finally:
        conn.close()


if __name__ == "__main__":
    main()
