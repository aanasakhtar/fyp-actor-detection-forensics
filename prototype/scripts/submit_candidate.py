"""
Example adapter: submit a candidate video to a running prototype over HTTP.

This is the shape a future scraper should follow: download a video it is
permitted to process into an allowed ingest folder, then POST its metadata.

    python prototype/scripts/submit_candidate.py \
        --media-path prototype/data/incoming/clip.mp4 \
        --source-url https://example.com/watch?v=abc --source-id example:abc \
        --title "Clip title" --publisher "Channel name" --query "actor name ai advert" \
        --actor-id 1 --wait

Or let the server download the video from a link (direct file link or yt-dlp):

    python prototype/scripts/submit_candidate.py \
        --media-url "https://www.youtube.com/watch?v=abc" --query "actor name ai advert" --actor-id 1 --wait
"""

import argparse
import json
import os
import sys
import time
import urllib.request


def call(base, path, data=None):
    req = urllib.request.Request(base + path, data=json.dumps(data).encode() if data is not None else None,
                                 headers={"Content-Type": "application/json"}, method="POST" if data is not None else "GET")
    try:
        with urllib.request.urlopen(req) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        sys.exit(f"HTTP {e.code}: {e.read().decode()}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--server", default="http://127.0.0.1:8000")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--media-path", help="local file under FYP_INGEST_ROOTS")
    src.add_argument("--media-url", help="link the server downloads (direct file or yt-dlp)")
    p.add_argument("--fetch-mode", choices=["auto", "ytdlp", "direct"], default="auto")
    p.add_argument("--source-url")
    p.add_argument("--source-id")
    p.add_argument("--title")
    p.add_argument("--publisher")
    p.add_argument("--query", dest="discovery_query")
    p.add_argument("--adapter-name", default="example-cli-adapter")
    p.add_argument("--actor-id", type=int, action="append", default=[])
    p.add_argument("--wait", action="store_true", help="Poll until the job finishes and print the outcome.")
    a = p.parse_args()

    media = ({"media_path": os.path.abspath(a.media_path)} if a.media_path
             else {"media_url": a.media_url, "fetch_mode": a.fetch_mode})
    body = {**media, "source_url": a.source_url, "source_id": a.source_id,
            "title": a.title, "publisher": a.publisher, "discovery_query": a.discovery_query,
            "adapter_name": a.adapter_name, "actor_ids": a.actor_id,
            "discovered_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    job = call(a.server, "/api/ingest", body)
    print(f"Queued job {job['job_id']}: {a.server}/#/jobs/{job['job_id']}")
    if not a.wait:
        return
    while True:
        j = call(a.server, f"/api/jobs/{job['job_id']}")
        if j["status"] not in ("queued", "running"):
            break
        print(f"  {j['status']} {j.get('stage') or ''} {round(j['progress'] * 100)}%")
        time.sleep(2)
    r = j.get("result") or {}
    print(f"Finished: {j['status']}; outcome {r.get('outcome')}; limitations {r.get('limitations')}")
    if j.get("error"):
        print("Error:", j["error"])


if __name__ == "__main__":
    main()
