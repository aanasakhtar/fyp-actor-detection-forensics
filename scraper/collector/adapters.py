"""One adapter per platform (SRS FR-6.3).

  YouTube              -> yt-dlp search (public search, no key needed)
  Instagram, Facebook  -> Apify actors (SRS: approved route for these platforms)

Every adapter has  search(query, limit)  and returns a list of normalised records:
  video_id, title, url, source, uploader, channel_id, channel_url, channel_status,
  duration, published_at, filesize, media_url
"""
import datetime
import os

import yt_dlp

import config

PUBLISHER_VERIFIED = "Verified"
PUBLISHER_UNVERIFIED = "Unverified"


# ---------------------------------------------------------------- helpers
def ydl_options(**extra):
    opts = {"quiet": True, "no_warnings": True, "skip_download": True,
            "retries": 2, "socket_timeout": 30}
    if config.COOKIES_FILE:
        opts["cookiefile"] = config.COOKIES_FILE
    elif config.COOKIES_BROWSER:
        opts["cookiesfrombrowser"] = (config.COOKIES_BROWSER,)
    opts.update(extra)
    return opts


def to_datetime(value):
    """Accepts epoch seconds, 'YYYYMMDD' or ISO text. Returns a datetime or None."""
    if value in (None, ""):
        return None
    try:
        if isinstance(value, (int, float)):
            if value > 1e11:                      # milliseconds
                value /= 1000
            return datetime.datetime.fromtimestamp(value, datetime.timezone.utc).replace(tzinfo=None)
        text = str(value).strip()
        if len(text) == 8 and text.isdigit():
            return datetime.datetime.strptime(text, "%Y%m%d")
        return datetime.datetime.fromisoformat(text.replace("Z", "+00:00")).replace(tzinfo=None)
    except (ValueError, OSError, OverflowError):
        return None


def read_known_urls():
    """Fallback list of known public videos (risk R2). One URL per line, # = comment."""
    if not os.path.exists(config.KNOWN_VIDEOS_FILE):
        return []
    with open(config.KNOWN_VIDEOS_FILE, encoding="utf-8") as f:
        return [l.strip() for l in f if l.strip() and not l.startswith("#")]


def classify_query(query):
    """'#tag' -> hashtag, '@name' or a link -> account/page, anything else -> keyword."""
    q = query.strip()
    if q.startswith("#"):
        return "hashtag", q.lstrip("#").replace(" ", "")
    if q.startswith("@"):
        return "account", q.lstrip("@")
    if q.lower().startswith("http"):
        return "account", q
    return "keyword", q


# ---------------------------------------------------------------- base
class Adapter:
    platform = ""

    def search(self, query, limit=None):
        raise NotImplementedError

    def fetch_known(self):
        """Records for the fallback list (only links that belong to this platform)."""
        return []


# ---------------------------------------------------------------- YouTube
class YouTubeAdapter(Adapter):
    platform = "YouTube"
    pause = 0

    def search(self, query, limit=None):
        limit = limit or config.RESULTS_PER_SEARCH
        kind, value = classify_query(query)
        term = ("#" + value) if kind == "hashtag" else value.lstrip("@")
        with yt_dlp.YoutubeDL(ydl_options(extract_flat=True)) as ydl:
            found = ydl.extract_info(f"ytsearch{limit}:{term}", download=False) or {}
        records = []
        for entry in found.get("entries") or []:
            if not entry or not entry.get("id"):
                continue
            url = entry.get("url") or f"https://www.youtube.com/watch?v={entry['id']}"
            try:
                records.append(self.fetch(url))
            except Exception:
                continue            # one broken result must not stop the search
        return records

    def fetch(self, url):
        with yt_dlp.YoutubeDL(ydl_options()) as ydl:
            info = ydl.extract_info(url, download=False)
        return {
            "video_id": str(info["id"]),
            "title": info.get("title"),
            "url": info.get("webpage_url") or url,
            "source": self.platform,
            "uploader": info.get("uploader") or info.get("channel"),
            "channel_id": info.get("channel_id") or info.get("uploader_id"),
            "channel_url": info.get("channel_url") or info.get("uploader_url"),
            "channel_status": PUBLISHER_VERIFIED if info.get("channel_id") else PUBLISHER_UNVERIFIED,
            "duration": info.get("duration"),
            "published_at": to_datetime(info.get("timestamp") or info.get("upload_date")),
            "filesize": info.get("filesize") or info.get("filesize_approx"),
            "media_url": None,
        }

    def fetch_known(self):
        out = []
        for url in read_known_urls():
            if "youtube.com" in url or "youtu.be" in url:
                try:
                    out.append(self.fetch(url))
                except Exception:
                    pass
        return out


# ---------------------------------------------------------------- Apify (Instagram, Facebook)
def _first(item, *keys):
    """First non-empty value among several possible field names (actors differ)."""
    for k in keys:
        v = item.get(k)
        if v not in (None, "", []):
            return v
    return None


class ApifyAdapter(Adapter):
    base_url = ""
    video_markers = ()          # url pieces that mean 'this post is a video'
    pause = config.PAUSE_SECONDS

    def __init__(self, client=None):
        self._client = client

    # --- the Apify client is created only when a search is really run
    def client(self):
        if self._client is None:
            if not config.APIFY_TOKEN:
                raise RuntimeError("APIFY_TOKEN is not set. Create a token in Apify and "
                                   "export it:  export APIFY_TOKEN=...")
            from apify_client import ApifyClient
            self._client = ApifyClient(config.APIFY_TOKEN)
        return self._client

    # --- subclasses say which actor and which input to use
    def actor_and_input(self, kind, value, limit):
        raise NotImplementedError

    def search(self, query, limit=None):
        limit = limit or config.RESULTS_PER_SEARCH
        kind, value = classify_query(query)
        actor, run_input = self.actor_and_input(kind, value, limit)
        client = self.client()
        run = client.actor(actor).call(run_input=run_input, timeout_secs=config.APIFY_TIMEOUT_SEC)
        if not run or not run.get("defaultDatasetId"):
            raise RuntimeError(f"Apify actor {actor} returned no dataset")
        items = client.dataset(run["defaultDatasetId"]).iterate_items()
        records, seen = [], set()
        for item in items:
            rec = self.normalise(item)
            if rec and rec["video_id"] not in seen:
                seen.add(rec["video_id"])
                records.append(rec)
            if len(records) >= limit:
                break
        return records

    def is_video(self, item, url, media_url):
        kind = str(_first(item, "type", "productType", "mediaType") or "").lower()
        if kind in ("image", "sidecar", "photo", "carousel"):
            return False
        return bool(media_url) or "video" in kind or any(m in (url or "") for m in self.video_markers) \
            or _first(item, "videoDuration", "duration") is not None

    def normalise(self, item):
        url = _first(item, "url", "postUrl", "permalink", "topLevelUrl")
        code = _first(item, "shortCode", "shortcode")
        if not url and code:
            url = f"{self.base_url}/p/{code}/"
        media_url = _first(item, "videoUrl", "videoUrlHd", "video_url", "videoSdUrl", "videoHdUrl", "media_url")
        if not url or not self.is_video(item, url, media_url):
            return None
        video_id = str(_first(item, "id", "postId", "videoId") or code or url.rstrip("/").split("/")[-1])
        owner = item.get("user") if isinstance(item.get("user"), dict) else {}
        channel_id = _first(item, "ownerId", "pageId", "authorId") or owner.get("id")
        uploader = _first(item, "ownerUsername", "pageName", "authorName") or owner.get("name") or owner.get("username")
        channel_url = _first(item, "ownerUrl", "pageUrl", "authorUrl")
        if not channel_url and uploader and self.platform == "Instagram":
            channel_url = f"https://www.instagram.com/{uploader}/"
        duration = _first(item, "videoDuration", "duration", "lengthSeconds")
        try:
            duration = float(duration) if duration is not None else None
        except (TypeError, ValueError):
            duration = None
        return {
            "video_id": video_id,
            "title": (_first(item, "caption", "text", "title", "message") or "")[:300] or None,
            "url": url,
            "source": self.platform,
            "uploader": uploader,
            "channel_id": str(channel_id) if channel_id else None,
            "channel_url": channel_url,
            "channel_status": PUBLISHER_VERIFIED if channel_id else PUBLISHER_UNVERIFIED,
            "duration": duration,
            "published_at": to_datetime(_first(item, "timestamp", "time", "date", "publishedAt", "createdAt")),
            "filesize": None,
            "media_url": media_url,
        }

    def fetch_known(self):
        """The fallback list has only links, no metadata, so records are built with yt-dlp."""
        out = []
        for url in read_known_urls():
            if self.base_url.split("//")[-1].replace("www.", "") not in url:
                continue
            try:
                with yt_dlp.YoutubeDL(ydl_options()) as ydl:
                    info = ydl.extract_info(url, download=False)
                out.append({
                    "video_id": str(info["id"]), "title": info.get("title"),
                    "url": info.get("webpage_url") or url, "source": self.platform,
                    "uploader": info.get("uploader"), "channel_id": info.get("channel_id") or info.get("uploader_id"),
                    "channel_url": info.get("uploader_url"),
                    "channel_status": PUBLISHER_VERIFIED if (info.get("channel_id") or info.get("uploader_id")) else PUBLISHER_UNVERIFIED,
                    "duration": info.get("duration"),
                    "published_at": to_datetime(info.get("timestamp") or info.get("upload_date")),
                    "filesize": info.get("filesize") or info.get("filesize_approx"), "media_url": None,
                })
            except Exception:
                pass
        return out


class InstagramAdapter(ApifyAdapter):
    platform = "Instagram"
    base_url = "https://www.instagram.com"
    video_markers = ("/reel/", "/reels/", "/tv/")

    def actor_and_input(self, kind, value, limit):
        if kind in ("hashtag", "keyword"):
            tag = value.replace(" ", "")
            return config.APIFY_ACTORS["instagram_hashtag"], {
                "hashtags": [tag], "resultsType": "reels", "resultsLimit": limit}
        url = value if value.startswith("http") else f"{self.base_url}/{value}/"
        return config.APIFY_ACTORS["instagram_account"], {
            "directUrls": [url], "resultsType": "posts", "resultsLimit": limit}


class FacebookAdapter(ApifyAdapter):
    platform = "Facebook"
    base_url = "https://www.facebook.com"
    video_markers = ("/videos/", "/reel/", "/watch")

    def actor_and_input(self, kind, value, limit):
        if kind in ("hashtag", "keyword"):
            tag = value.replace(" ", "")
            return config.APIFY_ACTORS["facebook_hashtag"], {
                "keywordList": [tag], "resultsLimit": limit}
        url = value if value.startswith("http") else f"{self.base_url}/{value}"
        return config.APIFY_ACTORS["facebook_account"], {
            "startUrls": [{"url": url}], "resultsLimit": limit}


ADAPTERS = {"youtube": YouTubeAdapter, "instagram": InstagramAdapter, "facebook": FacebookAdapter}


def get_adapter(name, **kw):
    try:
        return ADAPTERS[name.lower()](**kw)
    except KeyError:
        raise ValueError(f"Unknown platform '{name}'. Choose from: {', '.join(ADAPTERS)}")
