# Scraper / discovery adapter interface

The prototype does not include a scraper. This page defines how one plugs in later. A scraper only has to
deliver **a local video file it is permitted to process** plus **where it came from**; it does not touch the
models. Its videos join the same queue, status tracking and review screens as manual uploads.

## Contract

| Field | Required | Description |
|---|---|---|
| `media_path` | yes | Absolute path to a local video file (`.mp4 .mov .mkv .webm .avi .m4v`). Must be inside one of the folders in `FYP_INGEST_ROOTS` (default `prototype/data/incoming`). URLs are not fetched by the prototype: the adapter downloads first. |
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
unknown actor id.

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

* Only download media you are permitted to process (platform terms, robots rules, rate limits).
* Do not pass cookies, tokens or account credentials through this interface.
* Keep `source_id` stable so duplicates can be detected later.
* Results are possible matches for human review; the adapter should not act on them automatically.
