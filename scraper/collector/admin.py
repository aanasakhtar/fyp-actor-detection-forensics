"""Admin tool: decide which discovered videos are downloaded.

  python -m collector.admin list                      # videos waiting for a decision
  python -m collector.admin download --all            # download everything waiting
  python -m collector.admin download --ids 3 5 8      # download only these
  python -m collector.admin skip --ids 4 6            # do not download these
  python -m collector.admin review                    # go through them one by one (d / s / q)
  python -m collector.admin status                    # counts and source health

Add  --platform instagram  to list/download --all to limit to one platform.
"""
import argparse
import time

import config
from collector import statuses as S
from collector.downloader import download_video
from db import connect, rows_as_dicts


def fetch_rows(conn, ids=None, statuses=(S.AWAITING_APPROVAL,), platform=None):
    sql, args = "SELECT * FROM videos WHERE status = ANY(%s)", [list(statuses)]
    if ids:
        sql += " AND id = ANY(%s)"
        args.append(list(ids))
    if platform:
        sql += " AND lower(source) = %s"
        args.append(platform.lower())
    cur = conn.cursor()
    cur.execute(sql + " ORDER BY id", args)
    return rows_as_dicts(cur)


def show(rows):
    if not rows:
        print("Nothing waiting.")
        return
    print(f"{'ID':>5}  {'Platform':<10} {'Len':>5}  {'Account':<22} Title")
    for r in rows:
        length = f"{r['duration']:.0f}s" if r["duration"] else "?"
        print(f"{r['id']:>5}  {r['source']:<10} {length:>5}  {(r['uploader'] or '-')[:22]:<22} {(r['title'] or '')[:60]!r}")
        print(f"       {r['url']}")


def download_rows(conn, rows):
    ok = 0
    for r in rows:
        print(f"Downloading #{r['id']} ({r['source']}) ...", end=" ", flush=True)
        if download_video(conn, r):
            ok += 1
            print("done")
        else:
            cur = conn.cursor()
            cur.execute("SELECT status, status_reason FROM videos WHERE id=%s", (r["id"],))
            print("not downloaded:", " - ".join(str(x) for x in cur.fetchone() if x))
        if r["source"] != "YouTube":
            time.sleep(config.PAUSE_SECONDS)
    print(f"{ok} of {len(rows)} downloaded.")
    return ok


def skip_rows(conn, ids):
    cur = conn.cursor()
    cur.execute("UPDATE videos SET status=%s WHERE id = ANY(%s) AND status=%s",
                (S.SKIPPED, list(ids), S.AWAITING_APPROVAL))
    conn.commit()
    print(f"{cur.rowcount} skipped.")


def review(conn, platform=None):
    rows = fetch_rows(conn, platform=platform)
    for i, r in enumerate(rows, 1):
        print(f"\n[{i}/{len(rows)}]")
        show([r])
        choice = input("d = download, s = skip, a = download all remaining, q = quit: ").strip().lower()
        if choice == "d":
            download_rows(conn, [r])
        elif choice == "s":
            skip_rows(conn, [r["id"]])
        elif choice == "a":
            download_rows(conn, rows[i - 1:])
            return
        elif choice == "q":
            return


def status(conn):
    cur = conn.cursor()
    cur.execute("SELECT status, COUNT(*) FROM videos GROUP BY status ORDER BY 2 DESC")
    print("Videos by status:")
    for s, n in cur.fetchall():
        print(f"  {s:<20} {n}")
    cur.execute("SELECT platform, status, last_success, last_error FROM source_status ORDER BY platform")
    print("Sources:")
    for p, s, ok, err in cur.fetchall():
        print(f"  {p:<10} {s:<8} last success: {ok or '-'}" + (f"  error: {err}" if err and s == 'failed' else ""))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("list");     p.add_argument("--platform")
    p = sub.add_parser("download"); p.add_argument("--all", action="store_true")
    p.add_argument("--ids", nargs="+", type=int); p.add_argument("--platform")
    p = sub.add_parser("skip");     p.add_argument("--ids", nargs="+", type=int, required=True)
    p = sub.add_parser("review");   p.add_argument("--platform")
    sub.add_parser("status")
    args = ap.parse_args()

    conn = connect()
    if args.cmd == "list":
        show(fetch_rows(conn, platform=args.platform))
    elif args.cmd == "download":
        if not args.all and not args.ids:
            ap.error("use --all or --ids")
        # explicit ids may also retry Failed videos; --all only handles the waiting ones
        statuses = S.DOWNLOADABLE if args.ids else (S.AWAITING_APPROVAL,)
        rows = fetch_rows(conn, ids=args.ids, statuses=statuses, platform=args.platform)
        if args.ids:
            missing = set(args.ids) - {r["id"] for r in rows}
            if missing:
                print("Not downloadable (wrong id or status):", sorted(missing))
        download_rows(conn, rows)
    elif args.cmd == "skip":
        skip_rows(conn, args.ids)
    elif args.cmd == "review":
        review(conn, args.platform)
    elif args.cmd == "status":
        status(conn)
    conn.close()


if __name__ == "__main__":
    main()
