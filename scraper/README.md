# Talent monitoring – video collector

Search → admin chooses → download.

## Setup (once)
    pip install -r requirements.txt
    export APIFY_TOKEN=your_apify_token        # needed for Instagram and Facebook search
    export PGPASSWORD=...                       # (and PGHOST/PGUSER/PGPORT if different)
    python -m database.create_tables            # safe to re-run, upgrades old tables

## Daily use
    # 1. Search (nothing is downloaded yet)
    python -m collector.discover "Fawad Khan" -p youtube instagram facebook
    python -m collector.discover "#pakistanidrama" -p instagram
    python -m collector.discover "@somepage" -p facebook

    # 2. Admin decides
    python -m collector.admin list
    python -m collector.admin download --all             # everything waiting
    python -m collector.admin download --ids 3 5 8       # only these
    python -m collector.admin skip --ids 4 6
    python -m collector.admin review                     # one by one: d / s / a / q
    python -m collector.admin status                     # counts + source health

Watched sources (searched on every run, FR-6.10):
    python -m collector.sources add instagram @some_actor
    python -m collector.discover --watched

Fully automatic instead of approval: `export REQUIRE_APPROVAL=0`, then
`python -m collector.discover ...` followed by `python -m collector.download_videos`.

Fallback (risk R2): put public links in `collector/known_public_videos.txt`, run `discover --known`.

Tests: `PGDATABASE=... python -m pytest` (needs a PostgreSQL; Apify and downloads are faked).

## How it matches the SRS / SDS
- One adapter per platform (FR-6.3); YouTube via yt-dlp search, Instagram/Facebook via Apify (approved route).
- Saves link, title, account, date, channel id/url/platform; channel "Unverified" if no id (FR-6.7, 6.9).
- Unique (source, video_id) – no duplicates (FR-6.8). Per-source working/failed + last success (FR-6.11).
- Limits: 60 s, 200 MB, 100/day, 1000/month (FR-6.12, FR-7.7). Download retries: 2, after 1 and 5 min.
- Statuses from FR-7.6, plus two new ones for approval: `Awaiting approval`, `Skipped`.
- yt-dlp is used only to download (and to read the known-links list).

## Things to know
- Apify actor names and input/output fields are in `config.py` / `collector/adapters.py`. Actors change
  their output sometimes; the mapping accepts several field names, but check one real run.
- Instagram/Facebook keyword search is turned into a hashtag (spaces removed). Use `@account` for a person's page.
- Each Apify run costs Apify credit; `RESULTS_PER_SEARCH` (default 20) controls size.

## Sending downloads to the monitoring prototype

`collector.send_to_analysis` hands every downloaded video (`Queued` with a file) to the likeness monitoring
prototype in `../prototype` through its intake API (`POST /api/ingest`, see `prototype/docs/SCRAPER_ADAPTER.md`).
Face detection, identity matching and alteration analysis then run there, and the result comes back into the
`videos` table.

    # terminal 1, repository root: start the prototype and let it read this folder's downloads
    FYP_INGEST_ROOTS="$PWD/scraper/video_storage" ./prototype/run.sh

    # terminal 2, scraper/: the full chain
    python -m database.create_tables                         # adds the analysis_job_id column
    python -m collector.discover "Fawad Khan" -p youtube
    python -m collector.admin download --all
    python -m collector.send_to_analysis run --wait          # or --actor-id N to check one actor

Statuses written back: `Sent for analysis`, then `Analysed`, `No usable face` or `Failed`. `status_reason`
keeps the case number and the model labels; open `http://127.0.0.1:8000/#/jobs/<case>` to review. The labels
are possible matches and possible AI alteration that need a reviewer, not confirmed violations.
Use `MONITORING_SERVER` (default `http://127.0.0.1:8000`) if the prototype runs elsewhere.
