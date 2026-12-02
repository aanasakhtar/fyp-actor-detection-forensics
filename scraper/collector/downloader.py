"""Downloads one video. Used by the admin tool and by download_videos.py."""
import os
import time

import requests
import yt_dlp

import config
from collector import statuses as S
from collector.adapters import ydl_options

BLOCKED_WORDS = ("private", "unavailable", "login", "log in", "removed", "cookies",
                 "403", "404", "not available", "deleted", "age")


class MediaNotAvailable(Exception):
    pass


def _download_with_ytdlp(row):
    opts = ydl_options(
        skip_download=False,
        format="bv*[height<=1080]+ba/b[height<=1080]/b",
        merge_output_format="mp4",
        max_filesize=config.MAX_FILESIZE_MB * 1024 * 1024,
        outtmpl=os.path.join(config.STORAGE_FOLDER, f"{row['source']}_%(id)s.%(ext)s"),
    )
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(row["url"], download=True)
        if not info:
            raise RuntimeError("nothing downloaded")
        path = ydl.prepare_filename(info)
        if not os.path.exists(path):                 # merged file may have .mp4 extension
            path = os.path.splitext(path)[0] + ".mp4"
    return path, info.get("duration")


def _download_direct(row):
    """Fallback: the Apify result gave a direct video link."""
    path = os.path.join(config.STORAGE_FOLDER, f"{row['source']}_{row['video_id']}.mp4")
    limit = config.MAX_FILESIZE_MB * 1024 * 1024
    size = 0
    with requests.get(row["media_url"], stream=True, timeout=30) as r:
        r.raise_for_status()
        with open(path, "wb") as f:
            for chunk in r.iter_content(1024 * 256):
                size += len(chunk)
                if size > limit:
                    f.close()
                    os.remove(path)
                    raise MediaNotAvailable(f"file is over {config.MAX_FILESIZE_MB} MB")
                f.write(chunk)
    return path, None


def _try_once(row):
    try:
        return _download_with_ytdlp(row)
    except Exception as first:
        if row.get("media_url"):
            return _download_direct(row)
        raise first


def download_video(conn, row, retry_delays=None):
    """Download one video row (a dict) and update its record. Returns True on success."""
    retry_delays = config.DOWNLOAD_RETRY_DELAYS if retry_delays is None else retry_delays
    os.makedirs(config.STORAGE_FOLDER, exist_ok=True)
    if row.get("local_path") and os.path.exists(row["local_path"]):
        _set(conn, row["id"], S.QUEUED, None, row["local_path"])
        return True

    attempt = 0
    while True:
        try:
            path, duration = _try_once(row)
            if duration and duration > config.MAX_DURATION_SEC:   # real length is now known
                os.remove(path)
                _set(conn, row["id"], S.TOO_LONG, f"{duration:.0f}s is over {config.MAX_DURATION_SEC}s")
                return False
            _set(conn, row["id"], S.QUEUED, None, path)
            return True
        except Exception as e:
            message = str(e)
            if isinstance(e, MediaNotAvailable) or any(w in message.lower() for w in BLOCKED_WORDS):
                _set(conn, row["id"], S.MEDIA_NOT_AVAILABLE, message[:300])
                return False                       # retrying will not help
            if attempt < len(retry_delays):
                time.sleep(retry_delays[attempt])
                attempt += 1
                continue
            _set(conn, row["id"], S.FAILED, message[:300])
            return False


def _set(conn, video_id, status, reason, local_path=None):
    cur = conn.cursor()
    cur.execute("UPDATE videos SET status=%s, status_reason=%s, local_path=COALESCE(%s, local_path) WHERE id=%s",
                (status, reason, local_path, video_id))
    conn.commit()
