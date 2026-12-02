"""Auto mode: download every video that is Queued but has no file yet.
Only needed when REQUIRE_APPROVAL=0.   python -m collector.download_videos"""
import config
from collector import statuses as S
from collector.admin import download_rows, fetch_rows
from db import connect


def main():
    conn = connect()
    rows = [r for r in fetch_rows(conn, statuses=(S.QUEUED,)) if not r["local_path"]]
    download_rows(conn, rows)
    conn.close()


if __name__ == "__main__":
    main()
