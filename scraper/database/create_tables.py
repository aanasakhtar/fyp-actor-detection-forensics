"""Creates (or upgrades) the tables. Safe to run many times:  python -m database.create_tables"""
from db import connect

STEPS = [
    """CREATE TABLE IF NOT EXISTS videos (
        id SERIAL PRIMARY KEY,
        video_id TEXT NOT NULL,
        title TEXT,
        url TEXT NOT NULL,
        source TEXT NOT NULL,
        uploader TEXT,
        duration REAL,
        date_discovered TIMESTAMP DEFAULT NOW()
    )""",
    "ALTER TABLE videos ADD COLUMN IF NOT EXISTS channel_id TEXT",
    "ALTER TABLE videos ADD COLUMN IF NOT EXISTS channel_url TEXT",
    "ALTER TABLE videos ADD COLUMN IF NOT EXISTS channel_status TEXT DEFAULT 'Unverified'",
    "ALTER TABLE videos ADD COLUMN IF NOT EXISTS published_at TIMESTAMP",
    "ALTER TABLE videos ADD COLUMN IF NOT EXISTS status TEXT DEFAULT 'Queued'",
    "ALTER TABLE videos ADD COLUMN IF NOT EXISTS status_reason TEXT",
    "ALTER TABLE videos ADD COLUMN IF NOT EXISTS listed_url TEXT",
    "ALTER TABLE videos ADD COLUMN IF NOT EXISTS discovered_via TEXT",
    "ALTER TABLE videos ADD COLUMN IF NOT EXISTS local_path TEXT",
    "ALTER TABLE videos ADD COLUMN IF NOT EXISTS media_url TEXT",
    "ALTER TABLE videos DROP CONSTRAINT IF EXISTS videos_video_id_key",
    # link to the monitoring prototype's analysis job (collector.send_to_analysis)
    "ALTER TABLE videos ADD COLUMN IF NOT EXISTS analysis_job_id INTEGER",
    "CREATE UNIQUE INDEX IF NOT EXISTS videos_source_video_uq ON videos (source, video_id)",
    "CREATE INDEX IF NOT EXISTS videos_status_idx ON videos (status)",
    """CREATE TABLE IF NOT EXISTS source_status (
        platform TEXT PRIMARY KEY,
        status TEXT,
        last_run TIMESTAMP,
        last_success TIMESTAMP,
        last_error TEXT
    )""",
    # FR-6.10: public pages / accounts / hashtags the Admin or Reviewer wants searched regularly
    """CREATE TABLE IF NOT EXISTS watched_sources (
        id SERIAL PRIMARY KEY,
        platform TEXT NOT NULL,
        value TEXT NOT NULL,
        added_at TIMESTAMP DEFAULT NOW(),
        UNIQUE (platform, value)
    )""",
    "UPDATE videos SET status='Too long' WHERE duration > 60 AND status='Queued' AND local_path IS NULL",
]


def main():
    conn = connect()
    cur = conn.cursor()
    for sql in STEPS:
        cur.execute(sql)
    conn.commit()
    conn.close()
    print("Tables are ready.")


if __name__ == "__main__":
    main()
