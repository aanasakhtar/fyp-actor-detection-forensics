"""Offline tests: YouTube and the face models are replaced by fakes, everything else is real
(metadata stage, sqlite, download bookkeeping, face decision logic, API)."""
import importlib
import json

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

ACTOR = {
    "id": "test-actor", "name": "Hania Aamir", "aliases": ["Hania Amir", "ہانیہ عامر"],
    "official_channels": [{"name": "Hania Aamir Official", "channel_id": "UC_OFFICIAL"}],
    "trusted_channels": [{"name": "HUM TV"}], "keywords": ["Mere Humsafar"],
    "real_queries": ["Hania Aamir interview"], "fake_queries": ["Hania Aamir deepfake"],
}

RED, BLUE = (0, 0, 255), (255, 0, 0)   # BGR: red frames = the actor's face, blue = someone else
META = {
    "r1": dict(title="Hania Aamir interview with HUM", channel="HUM TV", duration=40, color=RED),
    "r2": dict(title="Hania Aamir on Mere Humsafar", channel="Hania Aamir Official", channel_id="UC_OFFICIAL", duration=30, color=RED),
    "f1": dict(title="Hania Aamir AI generated video goes viral", channel="random", duration=20, color=RED),
    "f2": dict(title="Hania Aamir reacts to deepfake video", channel="Dunya", duration=50, color=RED),
    "x1": dict(title="Cooking show episode 4", channel="food", duration=30, color=BLUE),
    "u1": dict(title="Hania Aamir leaked video", channel="spam", duration=20, color=RED),
    "l1": dict(title="Hania Aamir full drama", channel="HUM TV", duration=5000, color=RED),
    "c1": dict(title="Hania Aamir real vs fake AI video", channel="tech", duration=30, color=RED),
    "s1": dict(title="Hania Aamir AI video", channel="edits", duration=30, color=(0, 255, 0)),  # split screen
    "w1": dict(title="Hania Aamir fan edit", channel="fan", duration=25, color=BLUE),  # name in title, wrong face
}


def actor_emb():
    v = np.zeros(512, np.float32); v[0] = 1; return v


def other_emb():
    v = np.zeros(512, np.float32); v[1] = 1; return v


class FakeBackend:
    def faces(self, img):
        b, g, r = img[img.shape[0] // 2, img.shape[1] // 2]
        if r > 200 and b < 50:
            return [([10.0, 10.0, 60.0, 60.0], actor_emb() + 0.05 * np.random.rand(512).astype(np.float32), 0.9)]
        if g > 200:   # split screen: the actor twice in one frame
            return [([0.0, 0.0, 30.0, 30.0], actor_emb(), 0.9), ([34.0, 0.0, 64.0, 30.0], actor_emb(), 0.9)]
        if b > 200:
            return [([10.0, 10.0, 60.0, 60.0], other_emb(), 0.9)]
        return []


class FakeSource:
    name = "YouTube"

    def search(self, query, limit=None):
        ids = ["r1", "r2", "x1", "l1", "w1"] if "interview" in query else ["f1", "f2", "u1", "x1", "c1", "s1"]
        return [{"id": i, "title": META[i]["title"], "duration": META[i]["duration"]} for i in ids]

    def fetch_metadata(self, vid):
        vid = vid.split("v=")[-1]
        m = META[vid]
        return {"source": "YouTube", "source_video_id": vid, "url": f"https://www.youtube.com/watch?v={vid}",
                "title": m["title"], "description": "", "tags": [], "channel": m["channel"],
                "channel_id": m.get("channel_id"), "channel_url": None, "duration": m["duration"]}

    fail_downloads = {}          # vid -> exception to raise
    rss = []

    def resolve_channel(self, handle):
        return "UC_OFFICIAL", "Hania Aamir Official"

    def channel_feed(self, channel_id):
        return [{"id": v, "title": META[v]["title"], "published": "2026-12-01T00:00:00+00:00"} for v in self.rss]

    def channel_backfill(self, channel_id, limit=None):
        return [{"id": "r2", "title": META["r2"]["title"]}]

    def download(self, url, out_dir, stem, start=None, end=None):
        vid = url.split("v=")[-1]
        if vid in self.fail_downloads:
            raise self.fail_downloads[vid]
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / f"{stem}.mp4"
        w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (64, 64))
        for _ in range(60):
            w.write(np.full((64, 64, 3), META.get(vid, {"color": RED})["color"], np.uint8))
        w.release()
        return str(path)


import os

DB_URLS = ["sqlite"] + ([os.environ["CAPTURE_TEST_DATABASE_URL"]] if os.getenv("CAPTURE_TEST_DATABASE_URL") else [])


@pytest.fixture(params=DB_URLS)
def env(request, tmp_path, monkeypatch):
    if request.param == "sqlite":
        monkeypatch.delenv("DATABASE_URL", raising=False)
    else:
        import psycopg
        with psycopg.connect(request.param, autocommit=True) as c:
            c.execute("DROP SCHEMA public CASCADE"); c.execute("CREATE SCHEMA public")
        monkeypatch.setenv("DATABASE_URL", request.param)
    monkeypatch.setenv("CAPTURE_REQUEST_PAUSE_SEC", "0")
    monkeypatch.setenv("CAPTURE_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("CAPTURE_ACTORS_DIR", str(tmp_path / "actors"))
    monkeypatch.setenv("CAPTURE_DB", str(tmp_path / "data" / "t.sqlite3"))
    import capture.config as config
    importlib.reload(config)
    import capture.db, capture.actors, capture.face_verify, capture.pipeline, capture.metadata, capture.ai_bridge
    import capture.storage, capture.youtube, capture.dataset
    for m in (capture.db, capture.storage, capture.youtube, capture.metadata, capture.face_verify, capture.actors,
              capture.ai_bridge, capture.dataset, capture.pipeline):
        importlib.reload(m)
    from capture import actors, db, face_verify, pipeline
    face_verify.set_backend(FakeBackend())
    d = tmp_path / "actors" / ACTOR["id"]
    (d / "references" / "images").mkdir(parents=True)
    (d / "profile.json").write_text(json.dumps(ACTOR))
    for i in range(3):
        cv2.imwrite(str(d / "references" / "images" / f"{i}.jpg"), np.full((64, 64, 3), RED, np.uint8))
    conn = db.connect()
    actors.sync_to_db(conn)
    yield dict(conn=conn, db=db, pipeline=pipeline, face_verify=face_verify, source=FakeSource())
    conn.close()


# ---------------------------------------------------------------- metadata stage
def test_labels_and_screening():
    from capture import metadata
    ann = lambda vid, intent="real": metadata.annotate(dict(FakeSource().fetch_metadata(vid), query_intent=intent), ACTOR)
    assert ann("r2")["label"] == "real" and ann("r2")["label_source"] == "official_channel"
    assert ann("r1")["label_source"] == "trusted_channel"
    assert ann("f1", "fake")["label"] == "fake"
    assert ann("f2", "fake")["label"] == "unknown"           # news about a deepfake is not a deepfake
    assert not ann("f2", "fake")["keep"] and "news" in ann("f2", "fake")["status_reason"]
    assert not ann("c1", "fake")["keep"] and "comparison" in ann("c1", "fake")["status_reason"]
    assert ann("f1", "fake")["keep"]
    assert not ann("x1")["keep"]                              # irrelevant
    assert not ann("u1", "fake")["keep"] and "unsafe" in ann("u1", "fake")["status_reason"]
    assert not ann("l1")["keep"]                              # too long
    assert ann("r1")["relevance"] >= 0.6


def test_urdu_alias_matches():
    from capture import metadata
    score, reasons = metadata.relevance({"title": "ہانیہ عامر نئی ویڈیو"}, ACTOR)
    assert score >= 0.6


def test_decide_thresholds():
    from capture import face_verify as fv
    assert fv.decide([], 10)[0] == "no_face"
    assert fv.decide([0.5, 0.48, 0.1], 10)[0] == "confirmed"
    assert fv.decide([0.6], 10)[0] == "confirmed"
    assert fv.decide([0.4, 0.2], 10)[0] == "uncertain"
    assert fv.decide([0.1, 0.2], 10)[0] == "not_present"


def test_gallery_drops_outliers():
    from capture import face_verify as fv
    E, proto, dropped = fv.build_gallery([actor_emb()] * 5 + [other_emb()])
    assert dropped == 1 and float(proto @ actor_emb()) > 0.99


# ---------------------------------------------------------------- full flow
def test_end_to_end(env):
    conn, db, pipeline, src = env["conn"], env["db"], env["pipeline"], env["source"]
    summary = pipeline.enroll(conn, "test-actor", src)
    assert summary["kept"] == 3
    result = pipeline.run_capture(conn, "test-actor", src)
    vids = {v["source_video_id"]: v for v in db.list_videos(conn, "test-actor")}
    assert result["new_videos"] == len(vids) == 9               # x1 seen twice, saved once
    assert vids["r1"]["status"] == "actor_confirmed" and vids["r1"]["face_evidence"]
    assert vids["f1"]["status"] == "actor_confirmed" and vids["f1"]["label"] == "fake"
    assert vids["s1"]["status"] == "split_screen"               # real vs fake side by side
    assert vids["f2"]["status"] == vids["c1"]["status"] == "filtered_out"
    assert vids["w1"]["status"] == "actor_not_present"           # metadata said yes, face said no
    assert vids["u1"]["status"] == "filtered_out" and vids["u1"]["local_path"] is None
    assert vids["x1"]["status"] == "filtered_out"
    # second run finds nothing new (dedup)
    assert pipeline.run_capture(conn, "test-actor", src)["new_videos"] == 0


def test_api_flow(env):
    from fastapi.testclient import TestClient
    import capture.api as api
    importlib.reload(api)
    api._conn = env["conn"]
    env["pipeline"].enroll(env["conn"], "test-actor", env["source"])
    env["pipeline"].run_capture(env["conn"], "test-actor", env["source"])
    c = TestClient(api.app)
    actors = c.get("/api/actors").json()
    assert actors[0]["id"] == "test-actor" and actors[0]["enrolled"]
    queue = c.get("/api/analysis/queue").json()
    assert {q["video_id"] for q in queue} and all(q["file_url"].endswith("/file") for q in queue)
    vid = queue[0]["video_id"]
    assert c.get(f"/api/videos/{vid}/file").status_code == 200
    assert c.get(f"/api/videos/{vid}/evidence/0").status_code == 200
    r = c.post(f"/api/videos/{vid}/analysis", json={"verdict": "fake", "fake_score": 0.93, "stage": "stage2_skyra"})
    assert r.json()["analysis"]["verdict"] == "fake" and r.json()["status"] == "analysed"
    assert vid not in {q["video_id"] for q in c.get("/api/analysis/queue").json()}
    assert r.json()["label"] == "fake" and r.json()["label_source"] == "model:stage2_skyra"
    r = c.patch(f"/api/videos/{vid}/label", json={"label": "real", "note": "checked"})
    assert r.json()["label"] == "real" and r.json()["label_source"] == "human"
    assert set(r.json()["labels"]) == {"weak", "model", "human"}
    assert len(c.get(f"/api/videos/{vid}/labels").json()["history"]) == 3
    assert "test-actor" in c.get("/api/dataset/summary").json()
    assert c.get("/api/dataset/export?format=csv").text.startswith("id,actor_id")


# ---------------------------------------------------------------- v0.2: tracks, retries, runs, labels
def test_track_a_official_channel(env):
    conn, db, pipeline, src = env["conn"], env["db"], env["pipeline"], env["source"]
    db.add_channel(conn, "test-actor", "official", handle="@haniaofficial")
    src.rss = ["r1"]
    new, errors = pipeline.crawl_channels(conn, "test-actor", src)
    assert not errors and len(new) == 2                                   # r1 from RSS + r2 from backfill
    ch = db.list_channels(conn, "test-actor", "official")[-1]
    assert ch["channel_id"] == "UC_OFFICIAL" and ch["backfilled_at"]
    tracks = {v["source_video_id"]: v["track"] for v in db.list_videos(conn, "test-actor")}
    assert tracks == {"r1": "rss", "r2": "backfill"}
    assert pipeline.crawl_channels(conn, "test-actor", src)[0] == []         # dedup, no second backfill


def test_retry_with_backoff(env, monkeypatch):
    conn, db, pipeline, src = env["conn"], env["db"], env["pipeline"], env["source"]
    from capture import config
    from capture.youtube import MediaUnavailable
    pipeline.enroll(conn, "test-actor", src)
    src.fail_downloads = {"r1": RuntimeError("connection reset"), "f1": MediaUnavailable("Private video")}
    pipeline.discover(conn, "test-actor", src)
    pipeline.process_pending(conn, "test-actor", src)
    v = {x["source_video_id"]: x for x in db.list_videos(conn, "test-actor")}
    assert v["r1"]["status"] == "download_failed" and v["r1"]["attempts"] == 1 and v["r1"]["next_attempt_at"]
    assert v["f1"]["status"] == "media_unavailable"
    # not due yet -> not retried
    assert all(r["source_video_id"] != "r1" for r in pipeline.pending_rows(conn, "test-actor"))
    # make it due, network is back -> succeeds
    db.update_video(conn, v["r1"]["id"], next_attempt_at="2000-01-01T00:00:00+00:00")
    src.fail_downloads = {}
    pipeline.process_pending(conn, "test-actor", src)
    assert db.get_video(conn, v["r1"]["id"])["status"] == "actor_confirmed"
    # gives up after MAX_ATTEMPTS
    row = db.get_video(conn, v["r1"]["id"])
    for _ in range(config.MAX_ATTEMPTS):
        pipeline._schedule_retry(conn, row, "boom"); row = db.get_video(conn, row["id"])
    assert row["next_attempt_at"] is None and "gave up" in row["status_reason"]


def test_daily_run_log_and_new_since_last_run(env):
    from fastapi.testclient import TestClient
    import capture.api as api
    importlib.reload(api)
    api._conn = env["conn"]
    conn, db, pipeline, src = env["conn"], env["db"], env["pipeline"], env["source"]
    pipeline.enroll(conn, "test-actor", src)
    run1 = pipeline.run_daily(conn, src)
    assert run1["status"] == "done" and run1["counts"]["test-actor"]["new_videos"] == 9
    META["n1"] = dict(title="Hania Aamir AI video new upload", channel="x", duration=20, color=RED)
    src.search = lambda q, limit=None: [{"id": "n1", "title": META["n1"]["title"]}]
    run2 = pipeline.run_daily(conn, src)
    assert run2["counts"]["test-actor"]["new_videos"] == 1
    c = TestClient(api.app)
    new = c.get("/api/videos?new=true").json()
    assert [v["source_video_id"] for v in new] == ["n1"] and new[0]["is_new"]
    assert c.get("/api/runs").json()[0]["id"] == run2["id"]
    assert db.active_run(conn) is None


def test_blocked_stops_run_and_keeps_queue(env):
    conn, db, pipeline, src = env["conn"], env["db"], env["pipeline"], env["source"]
    from capture.youtube import YouTubeBlocked
    pipeline.enroll(conn, "test-actor", src)
    src.fail_downloads = {v: YouTubeBlocked("Sign in to confirm you're not a bot") for v in META}
    run = pipeline.run_daily(conn, src)
    assert run["status"] == "partial" and "blocked" in run["errors"][0]
    assert db.list_videos(conn, "test-actor", status="discovered")              # still queued for next run


def test_final_label_rule(env):
    conn, db = env["conn"], env["db"]
    vid = db.insert_video(conn, {"actor_id": "test-actor", "source": "YouTube", "source_video_id": "z",
                                 "url": "u", "status": "discovered"})
    db.add_label(conn, vid, "weak", "real", "official_channel")
    db.add_analysis(conn, vid, "uncertain", 0.5, "stage2_skyra")
    assert db.get_video(conn, vid)["label"] == "real"                         # uncertain model keeps weak
    db.add_analysis(conn, vid, "fake", 0.9, "stage2_skyra")
    assert db.get_video(conn, vid)["label"] == "fake"
    db.add_label(conn, vid, "human", "real", "manahil")
    assert db.get_video(conn, vid)["label_source"] == "human"


def test_registry_api(env):
    from fastapi.testclient import TestClient
    import capture.api as api
    importlib.reload(api)
    api._conn = env["conn"]
    c = TestClient(api.app)
    r = c.post("/api/actors", json={"name": "Sajal Aly", "aliases": ["سجل علی"],
                                    "official_channels": [{"handle": "@sajalaly"}]})
    assert r.status_code == 201 and r.json()["official_channels"][0]["handle"] == "@sajalaly"
    assert c.patch("/api/actors/sajal-aly", json={"active": False, "aliases": ["Sajal Ali"]}).json()["active"] is False
    assert c.post("/api/actors/sajal-aly/channels", json={"kind": "trusted", "name": "HUM TV"}).status_code == 201
    assert len(c.get("/api/actors/sajal-aly/channels").json()) == 2
    assert {a["id"] for a in c.get("/api/actors").json()} >= {"test-actor", "sajal-aly"}


def test_rss_parse():
    from capture.youtube import parse_rss
    xml = """<feed xmlns="http://www.w3.org/2005/Atom" xmlns:yt="http://www.youtube.com/xml/schemas/2015"
      xmlns:media="http://search.yahoo.com/mrss/"><entry><yt:videoId>abc</yt:videoId><yt:channelId>UC1</yt:channelId>
      <title>Hello</title><published>2026-12-10T10:00:00+00:00</published><author><name>Chan</name></author>
      <media:group><media:description>desc</media:description></media:group></entry></feed>"""
    e = parse_rss(xml)[0]
    assert e["id"] == "abc" and e["channel_id"] == "UC1" and e["description"] == "desc"


# ---------------------------------------------------------------- Google Drive storage (fake Drive API)
class _Exec:
    def __init__(self, v):
        self.v = v

    def execute(self):
        return self.v


class FakeDrive:
    def __init__(self):
        self.files_by_id, self.n = {}, 0

    def files(self):
        return self

    def list(self, q, **kw):
        import re
        name = re.search(r"name='((?:[^'\\]|\\.)*)'", q).group(1)
        parent = re.search(r"'([^']+)' in parents", q).group(1)
        folder = "mimeType='application/vnd.google-apps.folder'" in q
        hits = [{"id": i, "name": f["name"]} for i, f in self.files_by_id.items()
                if f["name"] == name and parent in f["parents"] and (f["mimeType"] == "folder") == folder]
        return _Exec({"files": hits[:1]})

    def create(self, body, media_body=None, **kw):
        self.n += 1
        fid = f"id{self.n}"
        self.files_by_id[fid] = {"name": body["name"], "parents": body.get("parents", ["root"]),
                                 "mimeType": "folder" if body.get("mimeType", "").endswith("folder") else "file",
                                 "appProperties": body.get("appProperties"),
                                 "size": os.path.getsize(media_body._filename) if media_body else 0}
        return _Exec({"id": fid})

    def update(self, fileId, media_body=None, **kw):
        return _Exec({"id": fileId})

    def path_of(self, fid):
        f, parts = self.files_by_id[fid], []
        while True:
            parts.append(f["name"])
            p = f["parents"][0]
            if p not in self.files_by_id:
                return "/".join(reversed(parts))
            f = self.files_by_id[p]


def test_google_drive_storage(env):
    pytest.importorskip("googleapiclient")
    from fastapi.testclient import TestClient
    import capture.api as api
    from capture import storage
    conn, db, pipeline, src = env["conn"], env["db"], env["pipeline"], env["source"]
    drive = FakeDrive()
    storage.set_storage(storage.GoogleDriveStorage(service=drive))
    pipeline.enroll(conn, "test-actor", src)
    pipeline.run_capture(conn, "test-actor", src)
    v = {x["source_video_id"]: x for x in db.list_videos(conn, "test-actor")}
    ref = v["r1"]["storage_ref"]
    assert ref and drive.path_of(ref) == "FYP Capture Media/videos/test-actor/r1.mp4"
    assert drive.files_by_id[ref]["appProperties"] == {"kind": "videos", "actor_id": "test-actor", "youtube_id": "r1"}
    assert drive.files_by_id[ref]["size"] > 0
    ev = v["r1"]["face_evidence"][0]
    assert drive.path_of(ev["ref"]).startswith("FYP Capture Media/evidence/test-actor/r1/frame_")
    assert v["u1"]["storage_ref"] is None                                   # never downloaded
    importlib.reload(api)
    api._conn = conn
    storage.set_storage(storage.GoogleDriveStorage(service=drive))          # reload reset nothing, keep fake
    c = TestClient(api.app)
    out = c.get(f"/api/videos/{v['r1']['id']}").json()
    assert out["drive_url"] == f"https://drive.google.com/file/d/{ref}/view" and out["has_file"]
    assert c.get(out["file_url"]).status_code == 200                         # served from local cache
    assert c.get(out["evidence_urls"][0]).status_code == 200
    storage.set_storage(None)


# ---------------------------------------------------------------- laptop fixes (Dec 17)
def test_ffmpeg_crash_falls_back_to_single_file(tmp_path, monkeypatch):
    import capture.youtube as yt
    importlib.reload(yt)
    monkeypatch.setattr(yt.shutil, "which", lambda name: "ffmpeg.exe")
    monkeypatch.setattr(yt, "pause", lambda: None)
    tried = []

    class FakeYDL:
        def __init__(self, opts):
            self.o = opts

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def extract_info(self, url, download):
            tried.append("clip" if "download_ranges" in self.o else "full" if "merge_output_format" in self.o else "single")
            if "merge_output_format" in self.o:
                raise Exception("ERROR: ffmpeg exited with code 3436169992")
            open(self.o["outtmpl"].replace("%(ext)s", "mp4"), "wb").write(b"x")
            return {"id": "v", "ext": "mp4"}

        def prepare_filename(self, info):
            return self.o["outtmpl"].replace("%(ext)s", "mp4")

    monkeypatch.setattr(yt, "_ydl", lambda **o: FakeYDL(o))
    p = yt.YouTubeSource().download("https://youtu.be/v", tmp_path, "v")
    assert tried == ["clip", "full", "single"] and p.endswith("v.mp4")
    tried.clear()
    yt.YouTubeSource().download("https://youtu.be/w", tmp_path, "w")
    assert tried == ["single"]                                   # ffmpeg remembered as broken


def test_env_file_is_read(tmp_path, monkeypatch):
    (tmp_path / ".env").write_text("CAPTURE_CLIP_SECONDS=0\n# comment\nCAPTURE_RESULTS_PER_QUERY='5'\n")
    monkeypatch.setenv("CAPTURE_ENV_FILE", str(tmp_path / ".env"))
    monkeypatch.delenv("CAPTURE_CLIP_SECONDS", raising=False)
    monkeypatch.setenv("CAPTURE_RESULTS_PER_QUERY", "9")                 # real env var wins
    import capture.config as config
    importlib.reload(config)
    try:
        assert config.CLIP_SECONDS == 0 and config.RESULTS_PER_QUERY == 9
    finally:
        monkeypatch.delenv("CAPTURE_CLIP_SECONDS", raising=False)
        monkeypatch.delenv("CAPTURE_ENV_FILE", raising=False)
        importlib.reload(config)


def test_submit_existing_video_downloads_and_labels(env):
    conn, db, pipeline, src = env["conn"], env["db"], env["pipeline"], env["source"]
    pipeline.enroll(conn, "test-actor", src)
    pipeline.discover(conn, "test-actor", src)                       # r1 discovered, not downloaded yet
    rid = db.find_video(conn, "test-actor", "r1")["id"]
    assert db.get_video(conn, rid)["status"] == "discovered"
    assert pipeline.submit_url(conn, "test-actor", "https://www.youtube.com/watch?v=r1", src, label="fake") == rid
    v = db.get_video(conn, rid)
    assert v["status"] == "actor_confirmed" and v["label"] == "fake" and v["label_source"] == "human"
    # a filtered-out video is forced through when submitted
    xid = db.find_video(conn, "test-actor", "x1")["id"]
    pipeline.submit_url(conn, "test-actor", "https://www.youtube.com/watch?v=x1", src)
    assert db.get_video(conn, xid)["status"] == "actor_not_present"


def test_retry_command(env):
    conn, db, pipeline, src = env["conn"], env["db"], env["pipeline"], env["source"]
    pipeline.enroll(conn, "test-actor", src)
    src.fail_downloads = {"r1": RuntimeError("boom")}
    pipeline.discover(conn, "test-actor", src)
    pipeline.process_pending(conn, "test-actor", src)
    rid = db.find_video(conn, "test-actor", "r1")["id"]
    assert db.get_video(conn, rid)["status"] == "download_failed"
    src.fail_downloads = {}
    out = pipeline.retry(conn, "test-actor", source=src)
    assert out["requeued"] == 1 and db.get_video(conn, rid)["status"] == "actor_confirmed"
    xid = db.find_video(conn, "test-actor", "x1")["id"]                # filtered_out, forced by id
    pipeline.retry(conn, ids=[xid], source=src)
    assert db.get_video(conn, xid)["status"] == "actor_not_present"


def test_age_restricted_is_skipped_not_blocked(env):
    from capture.youtube import classify_error, MediaUnavailable, YouTubeBlocked
    age = Exception("ERROR: [youtube] 0G2jAT_Wrew: Sign in to confirm your age. This video may be inappropriate")
    bot = Exception("ERROR: [youtube] x: Sign in to confirm you're not a bot. Use --cookies-from-browser")
    assert isinstance(classify_error(age), MediaUnavailable)
    assert isinstance(classify_error(bot), YouTubeBlocked)
    conn, db, pipeline, src = env["conn"], env["db"], env["pipeline"], env["source"]
    real_fetch = src.fetch_metadata

    def fetch(vid):
        if vid == "r1":
            raise classify_error(age)
        return real_fetch(vid)
    src.fetch_metadata = fetch
    new = pipeline.discover(conn, "test-actor", src)          # must not raise
    assert len(new) == 8 and db.find_video(conn, "test-actor", "r1") is None
