"""YouTube source adapter (yt-dlp). Search -> full metadata -> download.

yt-dlp is used both for search ("ytsearchN:query") and download, so no API key is needed.
"""
import logging
import os
import shutil
import time
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

from capture import config

log = logging.getLogger("capture.youtube")


# ---------------------------------------------------------------- error classes
class YouTubeBlocked(RuntimeError):
    """YouTube asks to sign in / confirm you're not a bot. Retrying now will not help: stop this run."""


class MediaUnavailable(RuntimeError):
    """Private, removed, members-only, region/age locked ... permanent for this video."""


BLOCKED_MARKERS = ("confirm you're not a bot", "confirm you’re not a bot", "confirm that you're not a bot",
                   "http error 429", "too many requests")
UNAVAILABLE_MARKERS = ("private video", "video unavailable", "has been removed", "account associated",
                       "terminated", "members-only", "join this channel", "copyright", "not available in your country",
                       "confirm your age", "age-restricted", "this live event", "premieres in", "is not a valid url",
                       "does not exist", "file is larger than max-filesize")


def classify_error(e):
    msg = str(e).lower()
    if any(m in msg for m in UNAVAILABLE_MARKERS):      # per-video problems first (e.g. "confirm your age")
        return MediaUnavailable(str(e)[:300])
    if any(m in msg for m in BLOCKED_MARKERS):
        return YouTubeBlocked(str(e)[:300])
    return e


def with_retries(fn, *args, tries=3, base=5, **kw):
    """Retry transient failures (network blips) with exponential backoff; blocked/unavailable are raised at once."""
    for attempt in range(tries):
        try:
            return fn(*args, **kw)
        except Exception as e:
            err = classify_error(e)
            if isinstance(err, (YouTubeBlocked, MediaUnavailable)) or attempt == tries - 1:
                raise err from e
            time.sleep(base * (3 ** attempt))


_FFMPEG_BROKEN = False
_CLIP_BROKEN = False


def pause():
    if config.REQUEST_PAUSE_SEC:
        time.sleep(config.REQUEST_PAUSE_SEC)


class _YtdlpLogger:
    """Keep yt-dlp's own ERROR/WARNING lines out of the console; the pipeline reports problems itself."""
    def debug(self, msg):
        pass

    def info(self, msg):
        pass

    def warning(self, msg):
        log.debug("yt-dlp: %s", msg)

    def error(self, msg):
        log.debug("yt-dlp: %s", msg)


def _ydl_opts(**extra):
    opts = {"quiet": True, "no_warnings": True, "skip_download": True, "retries": 3, "logger": _YtdlpLogger(),
            "socket_timeout": 30, "noplaylist": True, "ignoreerrors": False}
    if config.COOKIES_FILE:
        opts["cookiefile"] = config.COOKIES_FILE
    elif config.COOKIES_BROWSER:
        opts["cookiesfrombrowser"] = (config.COOKIES_BROWSER,)
    opts.update(extra)
    return opts


def _ydl(**extra):
    import yt_dlp
    return yt_dlp.YoutubeDL(_ydl_opts(**extra))


def normalise_info(info):
    """yt-dlp info dict -> our flat metadata record."""
    ts = info.get("timestamp")
    published = None
    if ts:
        from datetime import datetime, timezone
        published = datetime.fromtimestamp(ts, timezone.utc).date().isoformat()
    elif info.get("upload_date"):
        d = info["upload_date"]
        published = f"{d[:4]}-{d[4:6]}-{d[6:]}"
    return {
        "source": "YouTube",
        "source_video_id": str(info["id"]),
        "url": info.get("webpage_url") or f"https://www.youtube.com/watch?v={info['id']}",
        "title": info.get("title"),
        "description": (info.get("description") or "")[:2000],
        "tags": (info.get("tags") or [])[:40],
        "channel": info.get("channel") or info.get("uploader"),
        "channel_id": info.get("channel_id"),
        "channel_url": info.get("channel_url") or info.get("uploader_url"),
        "uploader_id": info.get("uploader_id"),
        "channel_verified": 1 if info.get("channel_is_verified") else 0,
        "duration": info.get("duration"),
        "published_at": published,
        "view_count": info.get("view_count"),
        "thumbnail_url": info.get("thumbnail"),
        "live_status": info.get("live_status"),
    }


RSS_URL = "https://www.youtube.com/feeds/videos.xml?channel_id={}"
NS = {"a": "http://www.w3.org/2005/Atom", "yt": "http://www.youtube.com/xml/schemas/2015",
      "media": "http://search.yahoo.com/mrss/"}


def parse_rss(xml_text):
    """Channel Atom feed -> [{id, title, published, channel, channel_id, description}] (newest ~15 uploads)."""
    root = ET.fromstring(xml_text)
    out = []
    for e in root.findall("a:entry", NS):
        vid = e.findtext("yt:videoId", namespaces=NS)
        if not vid:
            continue
        out.append({"id": vid, "title": e.findtext("a:title", namespaces=NS),
                    "published": e.findtext("a:published", namespaces=NS),
                    "channel": e.findtext("a:author/a:name", namespaces=NS),
                    "channel_id": e.findtext("yt:channelId", namespaces=NS),
                    "description": e.findtext("media:group/media:description", namespaces=NS)})
    return out


class YouTubeSource:
    name = "YouTube"

    # ---- Track B: search
    def search(self, query, limit=None):
        """Flat search: cheap list of ids + titles (one request)."""
        limit = limit or config.RESULTS_PER_QUERY

        def _do():
            with _ydl(extract_flat=True) as ydl:
                return ydl.extract_info(f"ytsearch{limit}:{query}", download=False) or {}
        res = with_retries(_do)
        pause()
        return [e for e in (res.get("entries") or []) if e and e.get("id")]

    def fetch_metadata(self, video_id_or_url):
        url = video_id_or_url if "://" in video_id_or_url else f"https://www.youtube.com/watch?v={video_id_or_url}"

        def _do():
            with _ydl() as ydl:
                return ydl.extract_info(url, download=False)
        info = with_retries(_do, tries=2)
        pause()
        return normalise_info(info)

    # ---- Track A: official channels
    def resolve_channel(self, handle_or_url):
        """'@handle' or channel URL -> (channel_id, channel_name)."""
        url = handle_or_url
        if not url.startswith("http"):
            url = f"https://www.youtube.com/{url if url.startswith('@') else '@' + url}"

        def _do():
            with _ydl(extract_flat=True, playlistend=1) as ydl:
                return ydl.extract_info(url, download=False) or {}
        info = with_retries(_do)
        pause()
        return info.get("channel_id") or info.get("id"), info.get("channel") or info.get("title")

    def channel_feed(self, channel_id):
        """Newest uploads from the free RSS feed (no quota, rarely blocked)."""
        def _do():
            req = urllib.request.Request(RSS_URL.format(channel_id), headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=30) as r:
                return r.read().decode("utf-8")
        return parse_rss(with_retries(_do))

    def channel_backfill(self, channel_id, limit=None):
        """One-time: recent videos, shorts and live archives of a channel (flat entries)."""
        limit = limit or config.BACKFILL_LIMIT
        out, seen = [], set()
        for tab in ("videos", "shorts", "streams"):
            url = f"https://www.youtube.com/channel/{channel_id}/{tab}"
            try:
                def _do():
                    with _ydl(extract_flat=True, playlistend=limit) as ydl:
                        return ydl.extract_info(url, download=False) or {}
                res = with_retries(_do)
            except YouTubeBlocked:
                raise
            except Exception as e:                 # a channel without a shorts/streams tab is normal
                log.info("backfill %s/%s: %s", channel_id, tab, e)
                continue
            finally:
                pause()
            for e in res.get("entries") or []:
                if e and e.get("id") and e["id"] not in seen:
                    seen.add(e["id"])
                    out.append(dict(e, tab=tab))
        return out

    def download(self, url, out_dir, stem, start=None, end=None):
        """Download (optionally only [start, end] seconds) as mp4. Returns the file path.

        Tries, in order: cut clip (needs ffmpeg) -> full video merged (needs ffmpeg) -> single progressive
        mp4 (no ffmpeg at all). If ffmpeg crashes (seen on some Windows builds) the next way is used, and
        ffmpeg is skipped for the rest of the session."""
        global _FFMPEG_BROKEN, _CLIP_BROKEN
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        h = config.MAX_HEIGHT
        base = dict(skip_download=False, max_filesize=config.MAX_FILESIZE_MB * 1024 * 1024,
                    outtmpl=str(out_dir / f"{stem}.%(ext)s"), overwrites=True)
        merged_fmt = (f"bv*[height<={h}][ext=mp4]+ba[ext=m4a]/b[height<={h}][ext=mp4]/"
                      f"bv*[height<={h}]+ba/b[height<={h}]/b")
        single_fmt = f"b[height<={h}][ext=mp4]/b[ext=mp4]/b[height<={h}]/b"
        have_ffmpeg = shutil.which("ffmpeg") is not None and not _FFMPEG_BROKEN
        if end is None and config.CLIP_SECONDS:
            end = config.CLIP_SECONDS
        plans = []
        if have_ffmpeg and (start or end) and not _CLIP_BROKEN:
            from yt_dlp.utils import download_range_func
            plans.append(("clip", dict(format=merged_fmt, merge_output_format="mp4", force_keyframes_at_cuts=True,
                                       download_ranges=download_range_func(None, [(start or 0, end or float("inf"))]))))
        if have_ffmpeg:
            plans.append(("full", dict(format=merged_fmt, merge_output_format="mp4")))
        plans.append(("single-file", dict(format=single_fmt)))

        last = None
        try:
            for name, extra in plans:
                for old in out_dir.glob(f"{stem}.*"):          # leftovers of a failed attempt
                    old.unlink(missing_ok=True)
                try:
                    with _ydl(**base, **extra) as ydl:
                        info = ydl.extract_info(url, download=True)
                        path = Path(ydl.prepare_filename(info))
                    break
                except Exception as e:
                    err = classify_error(e)
                    if isinstance(err, (YouTubeBlocked, MediaUnavailable)):
                        raise err from e
                    msg = str(e).lower()
                    if "ffmpeg" in msg or "postprocess" in msg or "merg" in msg:
                        log.warning("download (%s) failed because of ffmpeg, trying without it: %s", name, str(e)[:120])
                        if name == "full":
                            _FFMPEG_BROKEN = True
                        elif name == "clip":
                            _CLIP_BROKEN = True          # don't try cutting again this session
                        last = e
                        continue
                    raise err from e
            else:
                raise RuntimeError(f"all download methods failed: {last}")
        finally:
            pause()
        if not path.exists():
            alt = path.with_suffix(".mp4")
            if alt.exists():
                path = alt
            else:
                matches = sorted(p for p in out_dir.glob(f"{stem}.*") if not p.name.endswith((".part", ".ytdl")))
                if not matches:
                    raise RuntimeError("download finished but no file was found")
                path = matches[0]
        return str(path)
