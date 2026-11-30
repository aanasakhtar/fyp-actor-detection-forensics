"""Tests use a real PostgreSQL (set PG* env vars) but fake Apify and fake downloads."""
import pytest

import config
from collector import adapters, admin, discover, downloader
from collector import statuses as S
from database import create_tables
from db import connect


class FakeActor:
    def __init__(self, store, name): self.store, self.name = store, name
    def call(self, run_input, timeout_secs):
        self.store["calls"].append((self.name, run_input))
        return {"defaultDatasetId": "ds"}


class FakeApify:
    def __init__(self, items): self.items, self.calls = items, []
    def actor(self, name): return FakeActor({"calls": self.calls}, name)
    def dataset(self, _): return type("D", (), {"iterate_items": lambda s: iter(self.items)})()


IG_ITEMS = [
    {"id": "1", "shortCode": "AAA", "url": "https://www.instagram.com/reel/AAA/", "type": "Video",
     "videoUrl": "https://cdn/x.mp4", "videoDuration": 20, "caption": "hello", "ownerUsername": "actor1",
     "ownerId": "99", "timestamp": "2026-11-01T10:00:00.000Z"},
    {"id": "2", "shortCode": "BBB", "url": "https://www.instagram.com/p/BBB/", "type": "Image"},   # photo: ignored
    {"id": "3", "shortCode": "CCC", "url": "https://www.instagram.com/reel/CCC/", "videoDuration": 95},  # too long
    {"id": "1", "shortCode": "AAA", "url": "https://www.instagram.com/reel/AAA/", "videoDuration": 20},  # duplicate
]


@pytest.fixture()
def conn():
    create_tables.main()
    c = connect()
    cur = c.cursor()
    cur.execute("TRUNCATE videos, source_status, watched_sources RESTART IDENTITY")
    c.commit()
    yield c
    c.close()


def test_instagram_search_maps_and_filters():
    ad = adapters.InstagramAdapter(client=FakeApify(IG_ITEMS))
    recs = ad.search("#drama")
    assert [r["video_id"] for r in recs] == ["1", "3"]       # photo dropped, duplicate dropped
    assert recs[0]["channel_status"] == "Verified" and recs[0]["published_at"].year == 2026
    assert ad._client.calls[0][1]["hashtags"] == ["drama"]


def test_query_kinds():
    assert adapters.classify_query("#a b") == ("hashtag", "ab")
    assert adapters.classify_query("@x") == ("account", "x")
    assert adapters.classify_query("Fawad Khan") == ("keyword", "Fawad Khan")


def test_missing_token_gives_clear_error(monkeypatch):
    monkeypatch.setattr(config, "APIFY_TOKEN", None)
    with pytest.raises(RuntimeError, match="APIFY_TOKEN"):
        adapters.InstagramAdapter().search("#x")


def test_discover_saves_awaiting_and_no_duplicates(conn, monkeypatch):
    monkeypatch.setattr(config, "REQUIRE_APPROVAL", True)
    ad = adapters.InstagramAdapter(client=FakeApify(IG_ITEMS))
    discover.run_search(conn, ad, "#drama")
    discover.run_search(conn, ad, "#drama")                  # second run: all known
    cur = conn.cursor()
    cur.execute("SELECT video_id, status FROM videos ORDER BY video_id")
    assert [list(r) for r in cur.fetchall()] == [["1", S.AWAITING_APPROVAL], ["3", S.TOO_LONG]]
    cur.execute("SELECT status FROM source_status WHERE platform='Instagram'")
    assert cur.fetchone()[0] == "working"


def test_auto_mode_saves_queued(conn, monkeypatch):
    monkeypatch.setattr(config, "REQUIRE_APPROVAL", False)
    discover.run_search(conn, adapters.InstagramAdapter(client=FakeApify(IG_ITEMS)), "#d")
    cur = conn.cursor(); cur.execute("SELECT status FROM videos WHERE video_id='1'")
    assert cur.fetchone()[0] == S.QUEUED


def test_failed_source_is_recorded(conn):
    class Bad(adapters.InstagramAdapter):
        def search(self, q, limit=None): raise RuntimeError("boom")
    discover.run_search(conn, Bad(), "x")
    cur = conn.cursor(); cur.execute("SELECT status, last_error FROM source_status")
    assert cur.fetchone() == ["failed", "boom"]


def test_limits(conn, monkeypatch):
    monkeypatch.setattr(config, "DAILY_DISCOVERY_LIMIT", 1)
    recs = [dict(video_id=str(i), url=f"u{i}", source="YouTube", duration=10) for i in range(3)]
    assert discover.save_records(conn, recs, "q") == (1, 0, 2)


def _seed(conn, n=3):
    monkey = [dict(video_id=str(i), url=f"https://x/{i}", source="Instagram", duration=10) for i in range(n)]
    discover.save_records(conn, monkey, "q")


def test_download_selected_only(conn, monkeypatch, tmp_path):
    monkeypatch.setattr(config, "STORAGE_FOLDER", str(tmp_path))
    monkeypatch.setattr(config, "PAUSE_SECONDS", 0)
    monkeypatch.setattr(downloader, "_try_once", lambda row: (str(tmp_path / f"{row['id']}.mp4"), 10))
    _seed(conn)
    rows = admin.fetch_rows(conn, ids=[1, 3])
    assert admin.download_rows(conn, rows) == 2
    cur = conn.cursor(); cur.execute("SELECT id, status FROM videos ORDER BY id")
    assert [list(r) for r in cur.fetchall()] == [[1, S.QUEUED], [2, S.AWAITING_APPROVAL], [3, S.QUEUED]]


def test_download_all_and_skip(conn, monkeypatch, tmp_path):
    monkeypatch.setattr(config, "STORAGE_FOLDER", str(tmp_path))
    monkeypatch.setattr(config, "PAUSE_SECONDS", 0)
    monkeypatch.setattr(downloader, "_try_once", lambda row: (str(tmp_path / "f.mp4"), 10))
    _seed(conn)
    admin.skip_rows(conn, [2])
    assert admin.download_rows(conn, admin.fetch_rows(conn)) == 2     # skipped one not included
    cur = conn.cursor(); cur.execute("SELECT status FROM videos WHERE id=2")
    assert cur.fetchone()[0] == S.SKIPPED


def test_retry_then_fail_and_unavailable(conn, monkeypatch, tmp_path):
    monkeypatch.setattr(config, "STORAGE_FOLDER", str(tmp_path))
    monkeypatch.setattr(downloader.time, "sleep", lambda s: None)
    calls = []
    def flaky(row): calls.append(1); raise RuntimeError("network hiccup")
    monkeypatch.setattr(downloader, "_try_once", flaky)
    _seed(conn, 2)
    r1, r2 = admin.fetch_rows(conn)
    assert not downloader.download_video(conn, r1) and len(calls) == 3      # 1 try + 2 retries
    monkeypatch.setattr(downloader, "_try_once", lambda row: (_ for _ in ()).throw(RuntimeError("Video is private")))
    assert not downloader.download_video(conn, r2)
    cur = conn.cursor(); cur.execute("SELECT status FROM videos ORDER BY id")
    assert [list(r) for r in cur.fetchall()] == [[S.FAILED], [S.MEDIA_NOT_AVAILABLE]]


def test_real_length_checked_after_download(conn, monkeypatch, tmp_path):
    f = tmp_path / "a.mp4"; f.write_bytes(b"x")
    monkeypatch.setattr(config, "STORAGE_FOLDER", str(tmp_path))
    monkeypatch.setattr(downloader, "_try_once", lambda row: (str(f), 120))
    _seed(conn, 1)
    assert not downloader.download_video(conn, admin.fetch_rows(conn)[0])
    cur = conn.cursor(); cur.execute("SELECT status FROM videos"); assert cur.fetchone()[0] == S.TOO_LONG
    assert not f.exists()


def test_direct_media_fallback(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "STORAGE_FOLDER", str(tmp_path))
    def bad(row): raise RuntimeError("yt-dlp failed")
    monkeypatch.setattr(downloader, "_download_with_ytdlp", bad)
    monkeypatch.setattr(downloader, "_download_direct", lambda row: ("direct.mp4", None))
    assert downloader._try_once({"media_url": "http://m"}) == ("direct.mp4", None)
