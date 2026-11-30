"""All settings in one place. Override any of them with environment variables."""
import os

DB = dict(
    host=os.getenv("PGHOST", "localhost"),
    database=os.getenv("PGDATABASE", "talent_monitoring"),
    user=os.getenv("PGUSER", "postgres"),
    password=os.getenv("PGPASSWORD", "1234"),
    port=int(os.getenv("PGPORT", "5432")),
)

STORAGE_FOLDER = os.getenv("STORAGE_FOLDER", "video_storage")
KNOWN_VIDEOS_FILE = os.path.join("collector", "known_public_videos.txt")

# ---- Limits taken from the SRS / SDS -------------------------------------
MAX_DURATION_SEC = 60         # NFR-S18  videos are at most 60 s
MAX_FILESIZE_MB = 200         # SRS 1, Section 3.1
DAILY_DISCOVERY_LIMIT = 100   # FR-6.12  (SDS 3.4: 100 a day)
MONTHLY_DISCOVERY_LIMIT = 1000  # FR-7.7  (SDS 3.4: 1000 a month)

# ---- Search size (cost control, NFR-K6) ---------------------------------
RESULTS_PER_SEARCH = int(os.getenv("RESULTS_PER_SEARCH", "20"))
PAUSE_SECONDS = 3             # pause between requests to the same platform (NFR-C3)

# ---- Admin approval ------------------------------------------------------
# 1 = discovered videos wait for an admin to choose what to download.
# 0 = fully automatic: every accepted video is downloaded straight away.
REQUIRE_APPROVAL = os.getenv("REQUIRE_APPROVAL", "1") == "1"

# ---- Download retries (SDS 3.4: 2 retries, after 1 and 5 minutes) --------
DOWNLOAD_RETRY_DELAYS = (60, 300)

# ---- Apify (approved route for Instagram and Facebook, SRS FR-6) ---------
APIFY_TOKEN = os.getenv("APIFY_TOKEN")
APIFY_TIMEOUT_SEC = int(os.getenv("APIFY_TIMEOUT_SEC", "300"))
# Actor names can be changed here if you prefer different Apify actors.
APIFY_ACTORS = {
    "instagram_hashtag": os.getenv("APIFY_IG_HASHTAG_ACTOR", "apify/instagram-hashtag-scraper"),
    "instagram_account": os.getenv("APIFY_IG_ACCOUNT_ACTOR", "apify/instagram-scraper"),
    "facebook_hashtag": os.getenv("APIFY_FB_HASHTAG_ACTOR", "apify/facebook-hashtag-scraper"),
    "facebook_account": os.getenv("APIFY_FB_ACCOUNT_ACTOR", "apify/facebook-posts-scraper"),
}

# ---- yt-dlp login (only needed when yt-dlp itself must fetch/download
# from Instagram or Facebook). Set ONE of these.
COOKIES_FILE = os.getenv("YTDLP_COOKIES")      # e.g. cookies.txt
COOKIES_BROWSER = os.getenv("YTDLP_BROWSER")   # e.g. firefox
