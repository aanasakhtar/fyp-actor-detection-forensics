"""
SQLite storage for the prototype (stdlib sqlite3, one file under prototype/data/).

The marketplace tables (profiles, booking requests, licence terms) are a
prototype: there is no marketplace backend in the detection repository, so
these are simple records to demonstrate the flow.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from typing import Any, Dict, Iterable, List, Optional

from . import settings

_local = threading.local()

SCHEMA = """
CREATE TABLE IF NOT EXISTS actors (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    headline TEXT,
    bio TEXT,
    location TEXT,
    languages TEXT,
    skills TEXT,
    day_rate TEXT,
    availability TEXT,
    listed_for_bookings INTEGER NOT NULL DEFAULT 1,
    monitoring_consent INTEGER NOT NULL DEFAULT 0,
    consent_recorded_at REAL,
    is_sample INTEGER NOT NULL DEFAULT 0,
    created_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS reference_images (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    actor_id INTEGER NOT NULL REFERENCES actors(id) ON DELETE CASCADE,
    filename TEXT NOT NULL,
    original_name TEXT,
    approved INTEGER NOT NULL DEFAULT 0,
    approved_by TEXT,
    status TEXT NOT NULL,              -- enrolled | rejected | pending_model
    note TEXT,
    face_confidence REAL,
    embedding TEXT,                    -- JSON list of 512 floats (ArcFace)
    created_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS licences (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    actor_id INTEGER NOT NULL REFERENCES actors(id) ON DELETE CASCADE,
    kind TEXT NOT NULL,                -- offer (actor's listed terms) | agreement (agreed with a licensee)
    status TEXT NOT NULL,              -- listed | proposed | active | expired | cancelled
    licensee TEXT,
    title TEXT NOT NULL,
    permitted_uses TEXT,
    channels TEXT,
    territories TEXT,
    start_date TEXT,
    end_date TEXT,
    max_uses INTEGER,
    ai_alteration_allowed INTEGER NOT NULL DEFAULT 0,
    voice_cloning_allowed INTEGER NOT NULL DEFAULT 0,
    prohibited_uses TEXT,
    fee TEXT,
    version INTEGER NOT NULL DEFAULT 1,
    created_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS booking_requests (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    actor_id INTEGER NOT NULL REFERENCES actors(id) ON DELETE CASCADE,
    request_type TEXT NOT NULL,        -- booking | likeness_licence
    producer TEXT NOT NULL,
    production TEXT NOT NULL,
    role_or_use TEXT,
    dates TEXT,
    message TEXT,
    status TEXT NOT NULL DEFAULT 'submitted',
    created_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS videos (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    stored_path TEXT NOT NULL,
    original_name TEXT,
    origin TEXT NOT NULL,              -- upload | adapter
    source_id TEXT,
    source_url TEXT,
    title TEXT,
    publisher TEXT,
    discovery_query TEXT,
    discovered_at TEXT,
    adapter_name TEXT,
    extra TEXT,                        -- JSON
    created_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS jobs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    video_id INTEGER NOT NULL REFERENCES videos(id),
    actor_ids TEXT NOT NULL,           -- JSON list; the actors this video is checked against
    status TEXT NOT NULL,              -- queued | running | completed | completed_with_limitations | failed
    stage TEXT,
    progress REAL NOT NULL DEFAULT 0,
    stages TEXT,                       -- JSON {stage_key: {state, message}}
    result TEXT,                       -- JSON
    error TEXT,
    review_status TEXT NOT NULL DEFAULT 'unreviewed',
    created_at REAL NOT NULL,
    started_at REAL,
    finished_at REAL
);

CREATE TABLE IF NOT EXISTS review_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id INTEGER NOT NULL REFERENCES jobs(id) ON DELETE CASCADE,
    review_status TEXT NOT NULL,
    reviewer TEXT,
    note TEXT,
    created_at REAL NOT NULL
);
"""


def conn() -> sqlite3.Connection:
    c = getattr(_local, "conn", None)
    if c is None:
        settings.ensure_dirs()
        c = sqlite3.connect(settings.DB_PATH, timeout=30, check_same_thread=False)
        c.row_factory = sqlite3.Row
        c.execute("PRAGMA foreign_keys = ON")
        c.execute("PRAGMA journal_mode = WAL")
        _local.conn = c
    return c


def init_db(seed: bool = True) -> None:
    c = conn()
    c.executescript(SCHEMA)
    c.commit()
    if seed and c.execute("SELECT COUNT(*) FROM actors").fetchone()[0] == 0:
        _seed(c)


def row(r: Optional[sqlite3.Row]) -> Optional[Dict[str, Any]]:
    return dict(r) if r is not None else None


def rows(rs: Iterable[sqlite3.Row]) -> List[Dict[str, Any]]:
    return [dict(r) for r in rs]


def q(sql: str, params: tuple = ()) -> List[Dict[str, Any]]:
    return rows(conn().execute(sql, params).fetchall())


def q1(sql: str, params: tuple = ()) -> Optional[Dict[str, Any]]:
    return row(conn().execute(sql, params).fetchone())


def execute(sql: str, params: tuple = ()) -> int:
    c = conn()
    cur = c.execute(sql, params)
    c.commit()
    return cur.lastrowid


def execute_count(sql: str, params: tuple = ()) -> int:
    """Like execute(), but returns the number of rows changed (for compare-and-set updates)."""
    c = conn()
    cur = c.execute(sql, params)
    c.commit()
    return cur.rowcount


def insert(table: str, data: Dict[str, Any]) -> int:
    cols = ", ".join(data.keys())
    ph = ", ".join("?" for _ in data)
    return execute(f"INSERT INTO {table} ({cols}) VALUES ({ph})", tuple(data.values()))


def update(table: str, id_: int, data: Dict[str, Any]) -> None:
    sets = ", ".join(f"{k} = ?" for k in data)
    execute(f"UPDATE {table} SET {sets} WHERE id = ?", (*data.values(), id_))


def dumps(v: Any) -> str:
    return json.dumps(v, default=float)


def _seed(c: sqlite3.Connection) -> None:
    """Fictional sample profiles so the marketplace screens are not empty.

    They have no reference photographs: identity matching needs approved photos
    of a consenting person, which must be enrolled through the interface.
    """
    now = time.time()
    actors = [
        dict(name="Sample Actor: Ayesha Rahman", headline="Drama and commercial actor",
             bio="Fictional sample profile for demonstrating the marketplace. Replace with a real, consenting actor.",
             location="Lahore", languages="Urdu, English, Punjabi", skills="Drama, commercials, voice-over",
             day_rate="PKR 60,000 / shoot day", availability="Available from February 2027",
             monitoring_consent=1),
        dict(name="Sample Actor: Bilal Qureshi", headline="Film and stage actor",
             bio="Fictional sample profile for demonstrating the marketplace.",
             location="Karachi", languages="Urdu, English, Sindhi", skills="Film, stage, stunts",
             day_rate="PKR 85,000 / shoot day", availability="Booked until March 2027",
             monitoring_consent=1),
        dict(name="Sample Actor: Sana Malik", headline="Presenter and brand ambassador",
             bio="Fictional sample profile for demonstrating the marketplace.",
             location="Islamabad", languages="Urdu, English", skills="Hosting, digital campaigns",
             day_rate="PKR 50,000 / shoot day", availability="Weekends only",
             monitoring_consent=0),
    ]
    ids = []
    for a in actors:
        cur = c.execute(
            "INSERT INTO actors (name, headline, bio, location, languages, skills, day_rate, availability,"
            " listed_for_bookings, monitoring_consent, consent_recorded_at, is_sample, created_at)"
            " VALUES (?,?,?,?,?,?,?,?,1,?,?,1,?)",
            (a["name"], a["headline"], a["bio"], a["location"], a["languages"], a["skills"], a["day_rate"],
             a["availability"], a["monitoring_consent"], now if a["monitoring_consent"] else None, now))
        ids.append(cur.lastrowid)

    lic = [
        (ids[0], "offer", "listed", None, "Standard AI likeness licence (offer)",
         "Digital advertising using approved AI-generated likeness", "Instagram, YouTube, Facebook", "Pakistan",
         None, None, 3, 1, 0, "Political content, adult content, gambling, impersonation of real statements",
         "PKR 150,000 per campaign"),
        (ids[0], "agreement", "active", "Sample Studio (Pvt) Ltd", "Winter campaign likeness agreement",
         "Two 30-second AI-altered adverts for a clothing brand", "Instagram, YouTube", "Pakistan",
         "2026-11-01", "2027-01-31", 2, 1, 0, "No use outside the named brand; no voice cloning",
         "PKR 300,000"),
        (ids[1], "offer", "listed", None, "Production bookings only",
         "Live-action bookings; no AI likeness use offered", "-", "-", None, None, None, 0, 0,
         "Any AI-generated or AI-altered likeness", "-"),
        (ids[2], "offer", "listed", None, "Limited digital double licence (offer)",
         "Background digital double in post-production", "Television, streaming", "Worldwide",
         None, None, 1, 1, 0, "Speaking roles, endorsements", "Negotiable"),
    ]
    for l in lic:
        c.execute(
            "INSERT INTO licences (actor_id, kind, status, licensee, title, permitted_uses, channels, territories,"
            " start_date, end_date, max_uses, ai_alteration_allowed, voice_cloning_allowed, prohibited_uses, fee,"
            " version, created_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,1,?)", (*l, now))
    c.commit()
