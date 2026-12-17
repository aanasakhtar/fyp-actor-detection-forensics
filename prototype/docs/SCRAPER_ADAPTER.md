# Scraper / discovery adapter interface

This page defines how a scraper plugs in. A scraper delivers **a video it is permitted to process**, either as a
local file or as a link the server downloads itself, plus **where it came from**; it does not touch the models. Its videos join the same queue, status tracking and review screens as manual uploads.

## Contract

| Field | Required | Description |
|---|---|---|
| `media_path` | one of these two | Absolute path to a local video file (`.mp4 .mov .mkv .webm .avi .m4v`). Must be inside one of the folders in `FYP_INGEST_ROOTS` (default `prototype/data/incoming`). |
| `media_url` | one of these two | A link the server downloads before analysis: a direct video file link, or a page on YouTube or another site yt-dlp supports. The download is the job's first stage ("Fetch video from link"). |
| `fetch_mode` | optional | With `media_url`: `auto` (default; direct for file links, yt-dlp otherwise), `ytdlp` or `direct`. |
| `source_url` | recommended | Page where the video was found. |
| `source_id` | recommended | Stable platform id, e.g. `youtube:abc123`. Use it to avoid submitting the same video twice. |
| `title` | recommended | Video title as published. |
| `publisher` | recommended | Channel, page or account that published it. |
| `discovery_query` | recommended | Search query or watch rule that found it. |
| `discovered_at` | optional | ISO-8601 time of discovery. |
| `adapter_name` | optional | Name/version of the adapter, shown on the case page. |
| `actor_ids` | optional | Actors to check against. Empty means every actor with monitoring consent. |
| `extra` | optional | Any other JSON metadata to keep with the video (views, upload date, ...). |

The file is copied into the prototype's own store (`prototype/data/videos`), so the adapter may delete its copy
after the call returns.

## HTTP

```http
POST /api/ingest
Content-Type: application/json

{
  "media_path": "/path/to/prototype/data/incoming/abc123.mp4",
  "source_url": "https://www.example.com/watch?v=abc123",
  "source_id": "example:abc123",
  "title": "New campaign",
  "publisher": "Example Channel",
  "discovery_query": "actor name ai advert",
  "discovered_at": "2027-01-05T10:00:00Z",
  "adapter_name": "example-scraper/0.1",
  "actor_ids": [1]
}
```

Response `200`:

```json
{"job_id": 7, "video_id": 7, "status": "queued", "status_url": "/api/jobs/7"}
```

Errors are `400` with `{"detail": "..."}`: path outside the ingest roots, missing file, unsupported type,
unknown actor id, neither or both of `media_path` / `media_url`, a link that is not http(s).

### Submitting a link instead of a file

```http
POST /api/ingest
Content-Type: application/json

{
  "media_url": "https://www.youtube.com/watch?v=abc123",
  "fetch_mode": "auto",
  "source_id": "youtube:abc123",
  "discovery_query": "actor name ai advert",
  "adapter_name": "example-scraper/0.1",
  "actor_ids": [1]
}
```

The response is the same. A download failure (private or removed video, over `FYP_MAX_UPLOAD_MB` or
`FYP_LINK_MAX_DURATION_SEC`, yt-dlp not installed) shows up when polling: `status` becomes `failed`, `error`
starts with `Could not fetch the video:` and `stages.download.message` gives the reason. Fields you leave empty
(`title`, `publisher`, `source_id`) are filled from yt-dlp's metadata, and the rest of it (platform, upload date,
length, view count, resolution, yt-dlp version) is kept in `video.extra.fetch`. Links to `localhost` or private
network addresses are refused unless `FYP_LINK_ALLOW_PRIVATE=1`. The interface's **Paste a link** option uses
the same code (`POST /api/videos/link`).

Poll `GET /api/jobs/{job_id}`. `status` moves `queued → running → completed | completed_with_limitations | failed`.
`stage` and `progress` show where it is; `stages` gives each stage's state and message. When finished,
`result.outcome` summarises the strongest identity and alteration labels, `result.tracks` holds the findings,
and `result.limitations` lists stages that could not run.

## Python

```python
from prototype.backend.ingest import CandidateVideo, submit_candidate

job = submit_candidate(CandidateVideo(
    media_path="/path/to/prototype/data/incoming/abc123.mp4",
    source_url="https://www.example.com/watch?v=abc123",
    source_id="example:abc123",
    title="New campaign",
    publisher="Example Channel",
    discovery_query="actor name ai advert",
    adapter_name="example-scraper/0.1",
))
```

`submit_candidate` must run in the same process as the server (it wakes the worker thread). From another
process, use HTTP. `prototype/scripts/submit_candidate.py` is a working command-line example.

## Rules for the adapter

* Only download (or submit links to) media you are permitted to process (platform terms, robots rules, rate limits).
* Do not pass cookies, tokens or account credentials through this interface.
* Keep `source_id` stable so duplicates can be detected later.
* Results are possible matches for human review; the adapter should not act on them automatically.
