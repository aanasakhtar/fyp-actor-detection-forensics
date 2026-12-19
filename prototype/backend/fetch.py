"""
Fetch a video from a link so it can be analysed like an uploaded file.

Two methods:

* ``direct``: the link points straight at a media file (``https://.../clip.mp4``).
  It is downloaded over HTTP(S) as is.
* ``ytdlp``: the link is a page on a video platform (YouTube, Vimeo, Instagram,
  TikTok, X, ...). yt-dlp resolves it and downloads the video.

``auto`` (the default) uses ``direct`` when the link ends in a video extension or
the server answers with a ``video/*`` content type, and yt-dlp otherwise.

The models need a local file (frames are sampled with random access, and the case
page plays the video and shows evidence frames), so both methods save the video
into ``prototype/data/videos`` before analysis starts.

Only fetch media you are permitted to process. No cookies or account credentials
are passed to yt-dlp.
"""

from __future__ import annotations

import ipaddress
import shutil
import socket
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple
from urllib.parse import urlparse

from . import settings

MODES = ("auto", "direct", "ytdlp")
_CT_EXT = {"video/mp4": ".mp4", "video/webm": ".webm", "video/quicktime": ".mov", "video/x-matroska": ".mkv",
           "video/x-msvideo": ".avi", "video/x-m4v": ".m4v"}

ProgressFn = Callable[[str, Optional[float]], None]   # (message, fraction 0..1 or None)


class FetchError(RuntimeError):
    pass


# --------------------------------------------------------------------------- checks
def check_url(url: str) -> str:
    url = (url or "").strip()
    p = urlparse(url)
    if p.scheme not in ("http", "https") or not p.netloc:
        raise FetchError("Enter a full http(s) link, for example https://www.youtube.com/watch?v=...")
    return url


def _host_is_private(host: str) -> bool:
    try:
        infos = socket.getaddrinfo(host, None)
    except socket.gaierror as e:
        raise FetchError(f"Could not resolve {host}: {e}")
    for info in infos:
        ip = ipaddress.ip_address(info[4][0].split("%")[0])
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast:
            return True
    return False


def _guard_host(url: str) -> None:
    """The server fetches the link itself, so by default it refuses links to its own machine or local network."""
    if settings.LINK_ALLOW_PRIVATE:
        return
    host = urlparse(url).hostname or ""
    if _host_is_private(host):
        raise FetchError(f"{host} is a local or private network address. Set FYP_LINK_ALLOW_PRIVATE=1 to allow it.")


def tools_status() -> Dict[str, Any]:
    """What the Models page shows about link fetching on this machine."""
    try:
        import yt_dlp
        ytdlp = {"available": True, "version": yt_dlp.version.__version__}
    except Exception as e:  # noqa: BLE001 - any import failure means unavailable
        ytdlp = {"available": False, "version": None, "reason": f"yt-dlp is not installed ({type(e).__name__}). "
                                                              "Run: pip install -U yt-dlp"}
    ff = shutil.which("ffmpeg")
    rts = list(js_runtimes())
    ejs = ejs_installed()
    js_note = None
    if not rts:
        js_note = "No JavaScript runtime found. yt-dlp needs one for YouTube: install Deno (https://deno.com)."
    elif not ejs:
        js_note = 'yt-dlp-ejs is not installed: run pip install -U "yt-dlp[default]".'
    return {"ytdlp": ytdlp,
            "js_runtime": {"available": bool(rts) and ejs, "runtimes": rts, "ejs": ejs, "note": js_note},
            "ffmpeg": {"available": bool(ff), "path": ff,
                       "note": None if ff else "Without ffmpeg, yt-dlp can only fetch single-file formats "
                                               "(on YouTube usually 360p). Install ffmpeg for up to 1080p."},
            "max_mb": settings.MAX_UPLOAD_MB, "max_duration_sec": settings.LINK_MAX_DURATION_SEC,
            "allow_private": settings.LINK_ALLOW_PRIVATE}


_JS_RUNTIMES = (("deno", "deno"), ("node", "node"), ("bun", "bun"), ("quickjs", "qjs"))


def js_runtimes() -> Dict[str, Dict[str, Any]]:
    """JavaScript runtimes on PATH, in yt-dlp's preferred order. YouTube downloads need one (Deno is recommended)."""
    return {key: {} for key, exe in _JS_RUNTIMES if shutil.which(exe)}


def ejs_installed() -> bool:
    try:
        import yt_dlp_ejs  # noqa: F401
        return True
    except ImportError:
        return False


def looks_direct(url: str) -> bool:
    return Path(urlparse(url).path).suffix.lower() in settings.ALLOWED_VIDEO_EXT


# --------------------------------------------------------------------------- direct
def _direct(url: str, dest_dir: Path, progress: ProgressFn) -> Tuple[Path, Dict[str, Any]]:
    import requests

    _guard_host(url)
    limit = settings.MAX_UPLOAD_MB * 1_000_000
    with requests.get(url, stream=True, timeout=30, allow_redirects=True,
                      headers={"User-Agent": "likeness-monitoring-prototype/0.1"}) as r:
        if r.url != url:
            _guard_host(r.url)
        r.raise_for_status()
        ctype = (r.headers.get("Content-Type") or "").split(";")[0].strip().lower()
        ext = Path(urlparse(r.url).path).suffix.lower()
        if ext not in settings.ALLOWED_VIDEO_EXT:
            ext = _CT_EXT.get(ctype, "")
        if not ext:
            raise FetchError(f"The link did not return a video file (content type '{ctype or 'unknown'}'). "
                             "For a page on a video platform, choose yt-dlp.")
        total = int(r.headers.get("Content-Length") or 0) or None
        if total and total > limit:
            raise FetchError(f"The video is {total / 1e6:.0f} MB, over the {settings.MAX_UPLOAD_MB} MB limit.")
        dest = dest_dir / f"{uuid.uuid4().hex}{ext}"
        size = 0
        try:
            with open(dest, "wb") as fh:
                for chunk in r.iter_content(1 << 20):
                    size += len(chunk)
                    if size > limit:
                        raise FetchError(f"The video is over the {settings.MAX_UPLOAD_MB} MB limit.")
                    fh.write(chunk)
                    progress(f"Downloaded {size / 1e6:.1f} MB" + (f" of {total / 1e6:.1f} MB" if total else ""),
                             size / total if total else None)
        except BaseException:
            dest.unlink(missing_ok=True)
            raise
    name = Path(urlparse(r.url).path).name or dest.name
    return dest, {"method": "direct", "final_url": r.url, "content_type": ctype, "bytes": size, "original_name": name}


# --------------------------------------------------------------------------- yt-dlp
def _ytdlp(url: str, dest_dir: Path, progress: ProgressFn) -> Tuple[Path, Dict[str, Any]]:
    try:
        import yt_dlp
    except ImportError:
        raise FetchError("yt-dlp is not installed on the analysis server. Run: pip install -U yt-dlp")

    _guard_host(url)
    has_ffmpeg = bool(shutil.which("ffmpeg"))
    stem = uuid.uuid4().hex
    limit = settings.MAX_UPLOAD_MB * 1_000_000

    def hook(d: Dict[str, Any]) -> None:
        if d.get("status") == "downloading":
            done, total = d.get("downloaded_bytes") or 0, d.get("total_bytes") or d.get("total_bytes_estimate")
            progress(f"Downloading with yt-dlp: {done / 1e6:.1f} MB" + (f" of {total / 1e6:.1f} MB" if total else ""),
                     done / total if total else None)
        elif d.get("status") == "finished":
            progress("Download finished" + (", merging audio and video" if has_ffmpeg else ""), 1.0)

    def too_long(info: Dict[str, Any], *, incomplete: bool) -> Optional[str]:
        dur = info.get("duration")
        if dur and dur > settings.LINK_MAX_DURATION_SEC:
            return f"The video is {dur:.0f} s long, over the {settings.LINK_MAX_DURATION_SEC} s limit (FYP_LINK_MAX_DURATION_SEC)."
        if info.get("is_live"):
            return "Live streams cannot be analysed. Try again once the stream has ended."
        return None

    opts: Dict[str, Any] = {
        "outtmpl": str(dest_dir / f"{stem}.%(ext)s"),
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "noprogress": True,
        "progress_hooks": [hook],
        "match_filter": too_long,
        "max_filesize": limit,
        "restrictfilenames": True,
        "retries": 3,
        # Merge separate video and audio streams when ffmpeg is present, otherwise take the best single file
        # (falling back to H.264 MP4 video-only, since the forensic pipeline reads frames only).
        "format": ("bv*[height<=1080][ext=mp4]+ba[ext=m4a]/bv*[height<=1080]+ba/b[height<=1080]/b/bv*[height<=1080][ext=mp4][vcodec^=avc1]/bv*[height<=1080][ext=mp4]/bv*"
                   if has_ffmpeg
                   else "b[height<=1080][ext=mp4]/b[height<=1080]/b/bv*[height<=1080][ext=mp4][vcodec^=avc1]/bv*[height<=1080][ext=mp4]/bv*[height<=1080]/bv*"),
    }
    if has_ffmpeg:
        opts["merge_output_format"] = "mp4"
    if rts := js_runtimes():
        opts["js_runtimes"] = rts     # YouTube's player challenges are solved with an external JS runtime
        opts["remote_components"] = ["ejs:github"]

    progress("Resolving the link with yt-dlp", None)
    try:
        try:
            with yt_dlp.YoutubeDL(opts) as ydl:
                info = ydl.extract_info(url, download=True)
        except yt_dlp.utils.DownloadError as first_err:
            err_txt = str(first_err)
            if "403" in err_txt or "Requested format" in err_txt:
                _cleanup(dest_dir, stem)
                progress("Retrying with HLS/m3u8 fallback format", None)
                fallback_opts = dict(opts)
                fallback_opts["format"] = (
                    "bv*[height<=720][ext=mp4][vcodec^=avc1][protocol^=m3u8]/"
                    "bv*[height<=720][protocol^=m3u8]/"
                    "bv*[height<=480][ext=mp4]/b"
                )
                with yt_dlp.YoutubeDL(fallback_opts) as ydl:
                    info = ydl.extract_info(url, download=True)
            else:
                raise
    except yt_dlp.utils.DownloadError as e:
        _cleanup(dest_dir, stem)
        msg = str(e).replace("ERROR: ", "").strip()
        raise FetchError(f"yt-dlp could not download this link: {msg}")
    except BaseException:
        _cleanup(dest_dir, stem)
        raise
    if not info:
        raise FetchError("yt-dlp returned nothing for this link.")
    if info.get("_type") == "playlist":
        raise FetchError("This link is a playlist. Paste the link of one video.")
    if reason := too_long(info, incomplete=False):
        _cleanup(dest_dir, stem)
        raise FetchError(reason)

    files = [p for p in dest_dir.glob(f"{stem}.*") if p.suffix.lower() in settings.ALLOWED_VIDEO_EXT]
    if not files:
        _cleanup(dest_dir, stem)
        raise FetchError("yt-dlp finished but no video file was written (the file may be over the size limit "
                         f"of {settings.MAX_UPLOAD_MB} MB, or its format is not supported).")
    path = max(files, key=lambda p: p.stat().st_size)
    for other in dest_dir.glob(f"{stem}.*"):
        if other != path:
            other.unlink(missing_ok=True)

    def text(*keys: str) -> Optional[str]:
        """First non-empty metadata value, trimmed (platforms sometimes pad channel names with spaces)."""
        for k in keys:
            v = info.get(k)
            if isinstance(v, str) and v.strip():
                return v.strip()
        return None

    extractor = (info.get("extractor_key") or info.get("extractor") or "web").lower()
    meta = {
        "method": "ytdlp",
        "ytdlp_version": yt_dlp.version.__version__,
        "ffmpeg": has_ffmpeg,
        "platform": extractor,
        "platform_id": info.get("id"),
        "source_id": f"{extractor}:{info['id']}" if info.get("id") else None,
        "webpage_url": info.get("webpage_url") or url,
        "title": text("title"),
        "publisher": text("channel", "uploader", "uploader_id"),
        "publisher_url": info.get("channel_url") or info.get("uploader_url"),
        "upload_date": info.get("upload_date"),
        "duration_sec": info.get("duration"),
        "view_count": info.get("view_count"),
        "format": info.get("format"),
        "resolution": info.get("resolution") or (f"{info.get('width')}x{info.get('height')}" if info.get("height") else None),
        "bytes": path.stat().st_size,
        "original_name": f"{extractor}_{info.get('id') or stem}{path.suffix}",
    }
    return path, meta


def _cleanup(dest_dir: Path, stem: str) -> None:
    for p in dest_dir.glob(f"{stem}*"):
        p.unlink(missing_ok=True)


# --------------------------------------------------------------------------- entry point
def fetch_video(url: str, mode: str = "auto", progress: Optional[ProgressFn] = None,
                dest_dir: Optional[Path] = None) -> Tuple[Path, Dict[str, Any]]:
    """Download the video behind `url` into the prototype's video store. Returns (path, metadata)."""
    url = check_url(url)
    if mode not in MODES:
        raise FetchError(f"Unknown download method '{mode}'. Use one of {', '.join(MODES)}.")
    progress = progress or (lambda msg, frac: None)
    dest_dir = dest_dir or settings.VIDEO_DIR
    dest_dir.mkdir(parents=True, exist_ok=True)
    if mode == "direct" or (mode == "auto" and looks_direct(url)):
        return _direct(url, dest_dir, progress)
    if mode == "auto":
        # Not obviously a file: ask the server what it is before handing the link to yt-dlp.
        try:
            import requests
            _guard_host(url)
            h = requests.head(url, allow_redirects=True, timeout=10)
            if (h.headers.get("Content-Type") or "").lower().startswith("video/"):
                return _direct(url, dest_dir, progress)
        except FetchError:
            raise
        except Exception:  # noqa: BLE001 - HEAD is only a hint; yt-dlp gets the link either way
            pass
    return _ytdlp(url, dest_dir, progress)
