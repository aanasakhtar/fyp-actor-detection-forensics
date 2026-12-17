"""Storage for all pipeline METADATA (actors, channels, videos, labels, analyses, runs, jobs).

PostgreSQL in production:  DATABASE_URL=postgresql://user:pass@host:5432/capture
SQLite as the zero-setup local fallback (default when DATABASE_URL is not set).

All SQL in the project is written once with '?' placeholders and ISO-8601 text timestamps; the Database
wrapper below translates it for Postgres. Media files are NOT stored here (see capture/storage.py).
"""
import json
import sqlite3
import threading
from datetime import datetime, timedelta, timezone

from capture import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS actors (
    id TEXT PRIMARY KEY,                  -- slug, e.g. 'hania-aamir'
    name TEXT NOT NULL,
    aliases_json TEXT,                    -- ["Hania Amir", "ہانیہ عامر"]
    active INTEGER DEFAULT 1,             -- 0 = not monitored by the daily run
    profile_json TEXT NOT NULL,           -- queries, keywords, bio, consent, reference videos
    reference_count INTEGER DEFAULT 0,
    enrolled_at TEXT,
    created_at TEXT
);
CREATE TABLE IF NOT EXISTS actor_channels (
    id {pk},
    actor_id TEXT NOT NULL REFERENCES actors(id) ON DELETE CASCADE,
    kind TEXT NOT NULL,                   -- 'official' (actor's own: crawled by Track A) | 'trusted' (broadcaster: label hint only)
    channel_id TEXT, handle TEXT, name TEXT,
    last_checked_at TEXT, last_video_at TEXT, backfilled_at TEXT, last_error TEXT,
    created_at TEXT,
    UNIQUE (actor_id, kind, name)
);
CREATE TABLE IF NOT EXISTS videos (
    id {pk},
    actor_id TEXT NOT NULL REFERENCES actors(id),
    source TEXT NOT NULL DEFAULT 'YouTube',
    source_video_id TEXT NOT NULL,
    url TEXT NOT NULL,
    title TEXT, description TEXT, tags_json TEXT,
    channel TEXT, channel_id TEXT, channel_url TEXT, channel_verified INTEGER,
    duration {float}, published_at TEXT, view_count BIGINT, thumbnail_url TEXT,
    query TEXT, query_intent TEXT,                -- 'real' | 'fake' | 'channel' | 'submitted'
    track TEXT,                                   -- 'search' (B) | 'rss' (A) | 'backfill' (A) | 'submitted'
    run_id INTEGER,                               -- run that first found it ("new since last run")
    relevance {float}, relevance_reasons_json TEXT,
    label TEXT,                                   -- FINAL label: human > model > weak
    label_source TEXT,                            -- e.g. 'weak:official_channel', 'model:stage2_skyra', 'human'
    label_reasons_json TEXT,
    status TEXT NOT NULL,                         -- see capture/statuses.py
    status_reason TEXT,
    attempts INTEGER DEFAULT 0, next_attempt_at TEXT,
    storage_key TEXT, storage_ref TEXT, local_path TEXT, file_size BIGINT,   -- storage_ref = Drive file id / S3 key
    face_decision TEXT,
    face_max_similarity {float}, face_mean_similarity {float},
    face_frames_sampled INTEGER, face_frames_with_face INTEGER, face_frames_matched INTEGER,
    face_evidence_json TEXT,
    analysis_status TEXT,
    discovered_at TEXT, updated_at TEXT,
    UNIQUE (actor_id, source, source_video_id)
);
CREATE INDEX IF NOT EXISTS videos_status_idx ON videos(status);
CREATE INDEX IF NOT EXISTS videos_actor_idx ON videos(actor_id);
CREATE TABLE IF NOT EXISTS labels (
    id {pk},
    video_id INTEGER NOT NULL REFERENCES videos(id) ON DELETE CASCADE,
    kind TEXT NOT NULL,                   -- 'weak' | 'model' | 'human'
    label TEXT NOT NULL,                  -- 'real' | 'fake' | 'unknown'
    score {float},                        -- model p(fake), if any
    source TEXT,                          -- weak: rule name; model: stage; human: reviewer name
    reasons_json TEXT,
    created_at TEXT
);
CREATE INDEX IF NOT EXISTS labels_video_idx ON labels(video_id);
CREATE TABLE IF NOT EXISTS analyses (
    id {pk},
    video_id INTEGER NOT NULL REFERENCES videos(id) ON DELETE CASCADE,
    verdict TEXT, fake_score {float}, stage TEXT, model TEXT, details_json TEXT, created_at TEXT
);
CREATE TABLE IF NOT EXISTS runs (
    id {pk},
    kind TEXT,                            -- 'daily' | 'manual'
    status TEXT,                          -- 'running' | 'done' | 'partial' | 'failed'
    actor_ids_json TEXT, counts_json TEXT, errors_json TEXT,
    started_at TEXT, finished_at TEXT, heartbeat_at TEXT
);
CREATE TABLE IF NOT EXISTS jobs (
    id {pk},
    kind TEXT, actor_id TEXT, params_json TEXT,
    status TEXT, progress_json TEXT, error TEXT,
    created_at TEXT, finished_at TEXT
);
"""

# columns added after the first version: existing databases are upgraded in place
MIGRATIONS = {
    "actors": [("aliases_json", "TEXT"), ("active", "INTEGER DEFAULT 1")],
    "videos": [("track", "TEXT"), ("run_id", "INTEGER"), ("attempts", "INTEGER DEFAULT 0"),
               ("next_attempt_at", "TEXT"), ("storage_key", "TEXT"), ("file_size", "BIGINT"),
               ("storage_ref", "TEXT")],
}

JSON_FIELDS = {"tags_json", "relevance_reasons_json", "label_reasons_json", "face_evidence_json", "profile_json",
               "details_json", "params_json", "progress_json", "aliases_json", "reasons_json", "actor_ids_json",
               "counts_json", "errors_json"}


def now():
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def iso_in(seconds):
    return (datetime.now(timezone.utc) + timedelta(seconds=seconds)).replace(microsecond=0).isoformat()


class Database:
    """Thin wrapper so the same '?' SQL runs on SQLite and PostgreSQL. Safe to share between threads."""

    def __init__(self, url=None):
        self.url = url if url is not None else config.DATABASE_URL
        self.lock = threading.RLock()
        if self.url and self.url.startswith(("postgres://", "postgresql://")):
            import psycopg
            from psycopg.rows import dict_row
            self.dialect = "postgres"
            self.raw = psycopg.connect(self.url, autocommit=True, row_factory=dict_row)
        else:
            path = self.url.replace("sqlite:///", "") if self.url else str(config.DB_PATH)
            if path != ":memory:":
                config.ensure_dirs()
            self.dialect = "sqlite"
            self.raw = sqlite3.connect(path, check_same_thread=False, timeout=30)
            self.raw.row_factory = sqlite3.Row
            self.raw.execute("PRAGMA foreign_keys = ON")
            self.raw.execute("PRAGMA journal_mode = WAL")
        self._create()

    def _sql(self, sql):
        return sql.replace("?", "%s") if self.dialect == "postgres" else sql

    def _create(self):
        pk = "BIGSERIAL PRIMARY KEY" if self.dialect == "postgres" else "INTEGER PRIMARY KEY AUTOINCREMENT"
        fl = "DOUBLE PRECISION" if self.dialect == "postgres" else "REAL"
        import re
        script = re.sub(r"--[^\n]*", "", SCHEMA).replace("{pk}", pk).replace("{float}", fl)
        with self.lock:
            # migrate old tables BEFORE creating indexes that may reference new columns
            for table, cols in MIGRATIONS.items():
                have = self.columns(table)
                for name, typ in cols:
                    if have and name not in have:
                        self.raw.execute(f"ALTER TABLE {table} ADD COLUMN {name} {typ}")
            for stmt in [s.strip() for s in script.split(";") if s.strip()]:
                self.raw.execute(stmt)
            # rows downloaded by v0.1 only had local_path
            self.raw.execute("UPDATE videos SET storage_key=local_path WHERE storage_key IS NULL AND local_path IS NOT NULL")
            if self.dialect == "sqlite":
                self.raw.commit()

    def columns(self, table):
        if self.dialect == "postgres":
            rows = self.raw.execute("SELECT column_name FROM information_schema.columns WHERE table_name=%s",
                                    (table,)).fetchall()
            return {r["column_name"] for r in rows}
        return {r[1] for r in self.raw.execute(f"PRAGMA table_info({table})").fetchall()}

    def execute(self, sql, args=()):
        with self.lock:
            cur = self.raw.execute(self._sql(sql), tuple(args))
            if self.dialect == "sqlite":
                self.raw.commit()
            return cur

    def insert(self, sql, args=()):
        """INSERT ... (may contain ON CONFLICT DO NOTHING). Returns the new id or None."""
        with self.lock:
            if self.dialect == "postgres":
                row = self.raw.execute(self._sql(sql) + " RETURNING id", tuple(args)).fetchone()
                return row["id"] if row else None
            cur = self.raw.execute(sql, tuple(args))
            self.raw.commit()
            return cur.lastrowid if cur.rowcount else None

    def query(self, sql, args=()):
        with self.lock:
            return [to_dict(r) for r in self.raw.execute(self._sql(sql), tuple(args)).fetchall()]

    def query_one(self, sql, args=()):
        rows = self.query(sql, args)
        return rows[0] if rows else None

    def close(self):
        self.raw.close()


def connect(url=None):
    return Database(url)


def to_dict(row):
    if row is None:
        return None
    d = dict(row)
    for k in list(d):
        if k in JSON_FIELDS:
            v = d.pop(k)
            d[k[:-5]] = json.loads(v) if v else None
    return d


def _j(v):
    return json.dumps(v, ensure_ascii=False, default=str) if v is not None else None


# backwards-compatible module helpers -------------------------------------------------------
def execute(conn, sql, args=()):
    return conn.execute(sql, args)


def query(conn, sql, args=()):
    return conn.query(sql, args)


def query_one(conn, sql, args=()):
    return conn.query_one(sql, args)


# ---------------------------------------------------------------- actors + registry
def upsert_actor(conn, profile, overwrite=True):
    """overwrite=False: only insert if missing (seed from profile.json without clobbering API edits)."""
    on_conflict = ("DO UPDATE SET name=excluded.name, profile_json=excluded.profile_json, "
                   "aliases_json=excluded.aliases_json") if overwrite else "DO NOTHING"
    conn.execute(f"""INSERT INTO actors (id, name, aliases_json, active, profile_json, created_at)
                     VALUES (?,?,?,?,?,?) ON CONFLICT(id) {on_conflict}""",
                 (profile["id"], profile["name"], _j(profile.get("aliases", [])), 1 if profile.get("active", True) else 0,
                  _j(profile), now()))
    for kind in ("official", "trusted"):
        for ch in profile.get(f"{kind}_channels", []) or []:
            ch = {"name": ch} if isinstance(ch, str) else ch
            add_channel(conn, profile["id"], kind, ch.get("channel_id"), ch.get("handle"), ch.get("name"))


def mark_enrolled(conn, actor_id, n_refs):
    conn.execute("UPDATE actors SET reference_count=?, enrolled_at=? WHERE id=?", (n_refs, now(), actor_id))


def get_actor(conn, actor_id):
    return conn.query_one("SELECT * FROM actors WHERE id=?", (actor_id,))


def list_actors(conn, active_only=False):
    return conn.query("SELECT * FROM actors" + (" WHERE active=1" if active_only else "") + " ORDER BY name")


def update_actor(conn, actor_id, **fields):
    actor = get_actor(conn, actor_id)
    profile = actor["profile"]
    for k, v in fields.items():
        if v is not None:
            profile[k] = v
    conn.execute("UPDATE actors SET name=?, aliases_json=?, active=?, profile_json=? WHERE id=?",
                 (profile["name"], _j(profile.get("aliases", [])), 1 if profile.get("active", True) else 0,
                  _j(profile), actor_id))
    return get_actor(conn, actor_id)


def add_channel(conn, actor_id, kind, channel_id=None, handle=None, name=None):
    name = name or handle or channel_id
    if handle:
        handle = handle if handle.startswith("@") else "@" + handle
    conn.execute("""INSERT INTO actor_channels (actor_id, kind, channel_id, handle, name, created_at)
                    VALUES (?,?,?,?,?,?) ON CONFLICT (actor_id, kind, name) DO UPDATE SET
                    channel_id=COALESCE(excluded.channel_id, actor_channels.channel_id),
                    handle=COALESCE(excluded.handle, actor_channels.handle)""",
                 (actor_id, kind, channel_id, handle, name, now()))


def list_channels(conn, actor_id=None, kind=None):
    sql, args = "SELECT * FROM actor_channels WHERE 1=1", []
    if actor_id:
        sql += " AND actor_id=?"; args.append(actor_id)
    if kind:
        sql += " AND kind=?"; args.append(kind)
    return conn.query(sql + " ORDER BY id", args)


def update_channel(conn, channel_row_id, **fields):
    if fields:
        conn.execute(f"UPDATE actor_channels SET {', '.join(k + '=?' for k in fields)} WHERE id=?",
                     list(fields.values()) + [channel_row_id])


def delete_channel(conn, actor_id, channel_row_id):
    return conn.execute("DELETE FROM actor_channels WHERE id=? AND actor_id=?", (channel_row_id, actor_id)).rowcount


# ---------------------------------------------------------------- videos
VIDEO_INSERT_COLS = ["actor_id", "source", "source_video_id", "url", "title", "description", "tags_json", "channel",
                     "channel_id", "channel_url", "channel_verified", "duration", "published_at", "view_count",
                     "thumbnail_url", "query", "query_intent", "track", "run_id", "relevance",
                     "relevance_reasons_json", "label", "label_source", "label_reasons_json", "status", "status_reason"]


def insert_video(conn, rec):
    """Insert a discovered video. Returns the new row id, or None if (actor, source, id) already exists."""
    values = []
    for c in VIDEO_INSERT_COLS:
        v = rec.get(c[:-5] if c in JSON_FIELDS else c)
        values.append(_j(v) if c in JSON_FIELDS else v)
    ts = now()
    return conn.insert(f"""INSERT INTO videos ({','.join(VIDEO_INSERT_COLS)}, discovered_at, updated_at)
                           VALUES ({','.join('?' * len(VIDEO_INSERT_COLS))}, ?, ?)
                           ON CONFLICT (actor_id, source, source_video_id) DO NOTHING""", values + [ts, ts])


def find_video(conn, actor_id, source_video_id, source="YouTube"):
    return conn.query_one("SELECT * FROM videos WHERE actor_id=? AND source=? AND source_video_id=?",
                          (actor_id, source, source_video_id))


def update_video(conn, video_id, **fields):
    if not fields:
        return
    sets, values = [], []
    for k, v in fields.items():
        col = k if k in JSON_FIELDS else (k + "_json" if k + "_json" in JSON_FIELDS else k)
        sets.append(f"{col}=?")
        values.append(_j(v) if col in JSON_FIELDS else v)
    sets.append("updated_at=?")
    values += [now(), video_id]
    conn.execute(f"UPDATE videos SET {', '.join(sets)} WHERE id=?", values)


def get_video(conn, video_id):
    return conn.query_one("SELECT * FROM videos WHERE id=?", (video_id,))


def list_videos(conn, actor_id=None, status=None, label=None, face_decision=None, limit=500, run_id=None,
                since=None, track=None):
    sql, args = "SELECT * FROM videos WHERE 1=1", []
    for col, val in (("actor_id", actor_id), ("status", status), ("label", label),
                     ("face_decision", face_decision), ("run_id", run_id), ("track", track)):
        if val is not None and val != "":
            sql += f" AND {col}=?"
            args.append(val)
    if since:
        sql += " AND discovered_at > ?"
        args.append(since)
    sql += " ORDER BY id DESC LIMIT ?"
    args.append(limit)
    return conn.query(sql, args)


# ---------------------------------------------------------------- labels (history + final rule)
LABEL_PRIORITY = ("human", "model", "weak")


def add_label(conn, video_id, kind, label, source=None, score=None, reasons=None):
    assert kind in LABEL_PRIORITY and label in ("real", "fake", "unknown")
    conn.execute("""INSERT INTO labels (video_id, kind, label, score, source, reasons_json, created_at)
                    VALUES (?,?,?,?,?,?,?)""", (video_id, kind, label, score, source, _j(reasons or []), now()))
    return refresh_final_label(conn, video_id)


def label_history(conn, video_id):
    return conn.query("SELECT * FROM labels WHERE video_id=? ORDER BY id", (video_id,))


def labels_by_kind(conn, video_id):
    """Latest label of each kind: {'weak': {...}, 'model': {...}, 'human': {...}}."""
    out = {}
    for row in label_history(conn, video_id):
        out[row["kind"]] = row
    return out


def final_label(by_kind):
    """human > model > weak. A model 'unknown' (uncertain verdict) does not override the weak label."""
    for kind in LABEL_PRIORITY:
        row = by_kind.get(kind)
        if row and (kind != "model" or row["label"] != "unknown"):
            return row
    return None


def refresh_final_label(conn, video_id):
    row = final_label(labels_by_kind(conn, video_id))
    if row:
        source = row["kind"] if row["kind"] == "human" else f"{row['kind']}:{row['source']}"
        update_video(conn, video_id, label=row["label"], label_source=source, label_reasons=row["reasons"])
    return row


# ---------------------------------------------------------------- analyses
def add_analysis(conn, video_id, verdict, fake_score, stage=None, model=None, details=None):
    conn.execute("""INSERT INTO analyses (video_id, verdict, fake_score, stage, model, details_json, created_at)
                    VALUES (?,?,?,?,?,?,?)""",
                 (video_id, verdict, fake_score, stage, model, _j(details or {}), now()))
    update_video(conn, video_id, analysis_status="done")
    if stage != "placeholder":
        add_label(conn, video_id, "model", {"fake": "fake", "real": "real"}.get(verdict, "unknown"),
                  source=stage or model or "ai", score=fake_score,
                  reasons=[f"AI verdict {verdict}" + (f" p(fake)={fake_score:.2f}" if fake_score is not None else "")])


def latest_analysis(conn, video_id):
    return conn.query_one("SELECT * FROM analyses WHERE video_id=? ORDER BY id DESC LIMIT 1", (video_id,))


# ---------------------------------------------------------------- runs (scheduler log)
def start_run(conn, kind, actor_ids):
    ts = now()
    return conn.insert("""INSERT INTO runs (kind, status, actor_ids_json, counts_json, errors_json, started_at, heartbeat_at)
                          VALUES (?,?,?,?,?,?,?)""", (kind, "running", _j(actor_ids), _j({}), _j([]), ts, ts))


def update_run(conn, run_id, status=None, counts=None, errors=None):
    sets, vals = ["heartbeat_at=?"], [now()]
    if status:
        sets.append("status=?"); vals.append(status)
        if status != "running":
            sets.append("finished_at=?"); vals.append(now())
    if counts is not None:
        sets.append("counts_json=?"); vals.append(_j(counts))
    if errors is not None:
        sets.append("errors_json=?"); vals.append(_j(errors))
    conn.execute(f"UPDATE runs SET {', '.join(sets)} WHERE id=?", vals + [run_id])


def get_run(conn, run_id):
    return conn.query_one("SELECT * FROM runs WHERE id=?", (run_id,))


def list_runs(conn, limit=20):
    return conn.query("SELECT * FROM runs ORDER BY id DESC LIMIT ?", (limit,))


def last_finished_run(conn, kind=None):
    sql = "SELECT * FROM runs WHERE status IN ('done','partial')" + (" AND kind=?" if kind else "")
    return conn.query_one(sql + " ORDER BY id DESC LIMIT 1", (kind,) if kind else ())


def active_run(conn, stale_after_sec=3 * 3600):
    """A run still heart-beating recently. Older 'running' rows are from a crash and are closed."""
    for r in conn.query("SELECT * FROM runs WHERE status='running'"):
        if r["heartbeat_at"] and r["heartbeat_at"] > iso_in(-stale_after_sec):
            return r
        update_run(conn, r["id"], status="failed", errors=(r.get("errors") or []) + ["stale: process died"])
    return None


# ---------------------------------------------------------------- jobs (API background tasks)
def create_job(conn, kind, actor_id, params):
    return conn.insert("""INSERT INTO jobs (kind, actor_id, params_json, status, created_at)
                          VALUES (?,?,?,?,?)""", (kind, actor_id, _j(params), "queued", now()))


def update_job(conn, job_id, status=None, progress=None, error=None):
    fields, values = [], []
    if status:
        fields.append("status=?"); values.append(status)
        if status in ("done", "failed"):
            fields.append("finished_at=?"); values.append(now())
    if progress is not None:
        fields.append("progress_json=?"); values.append(_j(progress))
    if error is not None:
        fields.append("error=?"); values.append(str(error)[:1000])
    if fields:
        conn.execute(f"UPDATE jobs SET {', '.join(fields)} WHERE id=?", values + [job_id])


def get_job(conn, job_id):
    return conn.query_one("SELECT * FROM jobs WHERE id=?", (job_id,))
