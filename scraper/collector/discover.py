"""Discovery: search the platforms and save what is found.

  python -m collector.discover "Fawad Khan" -p youtube instagram facebook
  python -m collector.discover "#drama" -p instagram
  python -m collector.discover "@somepage" -p facebook
  python -m collector.discover --watched          # search every watched source (FR-6.10)
  python -m collector.discover --known            # use known_public_videos.txt (fallback R2)

Found videos are saved as 'Awaiting approval' (default) or 'Queued' (REQUIRE_APPROVAL=0).
Nothing is downloaded here.
"""
import argparse
import time

import config
from collector import statuses as S
from collector.adapters import ADAPTERS, get_adapter
from db import connect


def set_source_status(conn, platform, ok, error=None):
    cur = conn.cursor()
    cur.execute(
        """INSERT INTO source_status (platform, status, last_run, last_success, last_error)
           VALUES (%s, %s, NOW(), CASE WHEN %s THEN NOW() END, %s)
           ON CONFLICT (platform) DO UPDATE SET
             status = EXCLUDED.status, last_run = NOW(),
             last_success = CASE WHEN %s THEN NOW() ELSE source_status.last_success END,
             last_error = EXCLUDED.last_error""",
        (platform, "working" if ok else "failed", ok, None if ok else str(error)[:500], ok))
    conn.commit()


def count_since(conn, where):
    cur = conn.cursor()
    cur.execute(f"SELECT COUNT(*) FROM videos WHERE {where}")
    return cur.fetchone()[0]


def room_left(conn):
    """How many more videos may be saved today / this month (FR-6.12, FR-7.7)."""
    today = count_since(conn, "date_discovered::date = CURRENT_DATE")
    month = count_since(conn, "date_trunc('month', date_discovered) = date_trunc('month', NOW())")
    return max(0, min(config.DAILY_DISCOVERY_LIMIT - today, config.MONTHLY_DISCOVERY_LIMIT - month))


def video_status(rec):
    """Returns (status, reason) for a newly found video."""
    if rec.get("duration") and rec["duration"] > config.MAX_DURATION_SEC:
        return S.TOO_LONG, f"{rec['duration']:.0f}s is over {config.MAX_DURATION_SEC}s"
    if rec.get("filesize") and rec["filesize"] > config.MAX_FILESIZE_MB * 1024 * 1024:
        return S.TOO_LARGE, f"over {config.MAX_FILESIZE_MB} MB"
    if config.REQUIRE_APPROVAL:
        return S.AWAITING_APPROVAL, None
    return S.QUEUED, None


def save(conn, rec, query):
    """Insert one video. Returns True if it is new, False if we already had it."""
    status, reason = video_status(rec)
    cur = conn.cursor()
    cur.execute(
        """INSERT INTO videos (video_id, title, url, source, uploader, duration, channel_id,
               channel_url, channel_status, published_at, status, status_reason,
               discovered_via, media_url)
           VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
           ON CONFLICT (source, video_id) DO NOTHING RETURNING id""",
        (rec["video_id"], rec.get("title"), rec["url"], rec["source"], rec.get("uploader"),
         rec.get("duration"), rec.get("channel_id"), rec.get("channel_url"),
         rec.get("channel_status", "Unverified"), rec.get("published_at"), status, reason,
         query, rec.get("media_url")))
    new = cur.fetchone() is not None
    conn.commit()
    return new


def save_records(conn, records, query):
    """Save records while respecting the limits. Returns (new, duplicates, deferred)."""
    new = dup = deferred = 0
    left = room_left(conn)
    for rec in records:
        if left <= 0:
            deferred += 1               # FR-6.12: limit reached, not saved
            continue
        if save(conn, rec, query):
            new += 1
            left -= 1
        else:
            dup += 1
    return new, dup, deferred


def run_search(conn, adapter, query):
    try:
        records = adapter.search(query)
    except Exception as e:                      # one failed source must not stop the others
        set_source_status(conn, adapter.platform, False, e)
        print(f"  [{adapter.platform}] search failed: {e}")
        return 0
    new, dup, deferred = save_records(conn, records, query)
    set_source_status(conn, adapter.platform, True)
    print(f"  [{adapter.platform}] {len(records)} found: {new} new, {dup} already known"
          + (f", {deferred} not saved (discovery limit)" if deferred else ""))
    return new


def run_known(conn, adapter):
    records = adapter.fetch_known()
    new, dup, deferred = save_records(conn, records, "known list")
    print(f"  [{adapter.platform}] known list: {new} new, {dup} already known")
    return new


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("query", nargs="?", help='actor name, #hashtag, @account, page link or keyword')
    ap.add_argument("-p", "--platforms", nargs="+", default=list(ADAPTERS), help="youtube instagram facebook")
    ap.add_argument("--watched", action="store_true", help="search all watched sources")
    ap.add_argument("--known", action="store_true", help="use collector/known_public_videos.txt")
    args = ap.parse_args()
    if not (args.query or args.watched or args.known):
        ap.error("give a query, or use --watched / --known")

    conn = connect()
    total = 0
    if args.query:
        for name in args.platforms:
            total += run_search(conn, get_adapter(name), args.query)
            time.sleep(config.PAUSE_SECONDS)
    if args.watched:
        cur = conn.cursor()
        cur.execute("SELECT platform, value FROM watched_sources ORDER BY id")
        for platform, value in cur.fetchall():
            total += run_search(conn, get_adapter(platform), value)
            time.sleep(config.PAUSE_SECONDS)
    if args.known:
        for name in args.platforms:
            total += run_known(conn, get_adapter(name))
    conn.close()
    kind = "awaiting approval" if config.REQUIRE_APPROVAL else "queued"
    print(f"Done. {total} new videos ({kind}).")
    if config.REQUIRE_APPROVAL and total:
        print("Next:  python -m collector.admin review      (or: list / download --all)")


if __name__ == "__main__":
    main()
