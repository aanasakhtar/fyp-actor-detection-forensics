"""Bridge to the monitoring prototype. Real PostgreSQL (PG* env vars), fake monitoring server."""
import pytest

from collector import discover, send_to_analysis as bridge
from collector import statuses as S
from database import create_tables
from db import connect


@pytest.fixture()
def conn(tmp_path):
    create_tables.main()
    c = connect()
    cur = c.cursor()
    cur.execute("TRUNCATE videos, source_status, watched_sources RESTART IDENTITY")
    c.commit()
    yield c
    c.close()


def _downloaded(conn, tmp_path, n=2):
    recs = [dict(video_id=f"v{i}", url=f"https://www.youtube.com/watch?v=v{i}", source="YouTube",
                 title=f"Title {i}", uploader="Some Channel", channel_id="UC1", duration=20) for i in range(n)]
    discover.save_records(conn, recs, "actor name ai advert")
    cur = conn.cursor()
    for i in range(1, n + 1):
        f = tmp_path / f"YouTube_v{i}.mp4"
        f.write_bytes(b"x")
        cur.execute("UPDATE videos SET status=%s, local_path=%s WHERE id=%s", (S.QUEUED, str(f), i))
    conn.commit()


class FakeServer:
    def __init__(self):
        self.ingested, self.jobs = [], {}

    def __call__(self, server, path, body=None):
        if path == "/api/ingest":
            self.ingested.append(body)
            jid = len(self.ingested)
            self.jobs[jid] = {"id": jid, "status": "queued"}
            return {"job_id": jid, "status": "queued"}
        jid = int(path.rsplit("/", 1)[1])
        return self.jobs[jid]


def test_candidate_mapping(conn, tmp_path):
    _downloaded(conn, tmp_path, 1)
    row = bridge.rows_to_send(conn)[0]
    c = bridge.candidate_from_row(row, [3])
    assert c["source_id"] == "youtube:v0" and c["publisher"] == "Some Channel"
    assert c["discovery_query"] == "actor name ai advert" and c["actor_ids"] == [3]
    assert c["media_path"].endswith("YouTube_v1.mp4") and c["extra"]["channel_id"] == "UC1"


def test_send_once_then_sync(conn, tmp_path, monkeypatch):
    fake = FakeServer()
    monkeypatch.setattr(bridge, "_call", fake)
    _downloaded(conn, tmp_path, 2)
    assert bridge.send(conn) == 2
    assert bridge.send(conn) == 0                      # not sent twice
    fake.jobs[1] = {"id": 1, "status": "completed", "result": {"faces_detected": 5,
                    "outcome": {"identity": "possible_match", "alteration": "uncertain"}, "limitations": []}}
    fake.jobs[2] = {"id": 2, "status": "completed", "result": {"faces_detected": 0, "outcome": {}}}
    assert bridge.sync(conn) == 2
    cur = conn.cursor()
    cur.execute("SELECT status, status_reason FROM videos ORDER BY id")
    (s1, r1), (s2, _) = cur.fetchall()
    assert s1 == S.ANALYSED and "possible_match" in r1 and "needs human review" in r1
    assert s2 == S.NO_USABLE_FACE


def test_running_job_left_alone_and_failure_recorded(conn, tmp_path, monkeypatch):
    fake = FakeServer()
    monkeypatch.setattr(bridge, "_call", fake)
    _downloaded(conn, tmp_path, 2)
    bridge.send(conn)
    fake.jobs[1] = {"id": 1, "status": "running"}
    fake.jobs[2] = {"id": 2, "status": "failed", "error": "RuntimeError: No frames"}
    assert bridge.sync(conn) == 1
    cur = conn.cursor()
    cur.execute("SELECT status FROM videos ORDER BY id")
    assert [r[0] for r in cur.fetchall()] == [S.SENT_FOR_ANALYSIS, S.FAILED]


def test_server_down_keeps_videos_queued(conn, tmp_path, monkeypatch):
    def down(*a, **k):
        raise bridge.AnalysisServerError("monitoring server not reachable at x (refused)")
    monkeypatch.setattr(bridge, "_call", down)
    _downloaded(conn, tmp_path, 2)
    assert bridge.send(conn) == 0
    cur = conn.cursor()
    cur.execute("SELECT status FROM videos")
    assert {r[0] for r in cur.fetchall()} == {S.QUEUED}
