"""Watched sources (FR-6.10): accounts, pages or hashtags that are searched on every run.

  python -m collector.sources add instagram @some_actor
  python -m collector.sources add facebook "#drama"
  python -m collector.sources list
  python -m collector.sources remove 3
"""
import argparse

from collector.adapters import ADAPTERS
from db import connect


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("add"); a.add_argument("platform", choices=list(ADAPTERS)); a.add_argument("value")
    sub.add_parser("list")
    r = sub.add_parser("remove"); r.add_argument("id", type=int)
    args = ap.parse_args()

    conn = connect()
    cur = conn.cursor()
    if args.cmd == "add":
        cur.execute("INSERT INTO watched_sources (platform, value) VALUES (%s,%s) ON CONFLICT DO NOTHING",
                    (args.platform.capitalize(), args.value))
        conn.commit()
        print("Added." if cur.rowcount else "Already in the list.")
    elif args.cmd == "list":
        cur.execute("SELECT id, platform, value FROM watched_sources ORDER BY id")
        for row in cur.fetchall():
            print(*row)
    else:
        cur.execute("DELETE FROM watched_sources WHERE id=%s", (args.id,))
        conn.commit()
        print("Removed." if cur.rowcount else "No such id.")
    conn.close()


if __name__ == "__main__":
    main()
