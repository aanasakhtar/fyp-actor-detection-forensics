"""Example GPU worker that connects the capture pipeline to the deepfake cascade (PULL mode).

    python -m capture.ai_worker --api http://localhost:8000            # loop forever
    python -m capture.ai_worker --api http://localhost:8000 --once

The only thing the AI team needs to fill in is classify_video(path) -> dict. Until then a
placeholder is used (clearly marked as 'placeholder' in the stored result) so the frontend flow
can be demoed end to end.
"""
import argparse
import json
import os
import tempfile
import time
import urllib.request


def classify_video(path):
    """Replace with the real cascade: Stage-1 P3_Temporal_PE (GenD PE-L + GRU) -> Stage-2 Skyra-RL.

    Must return: {"verdict": "fake"|"real"|"uncertain", "fake_score": float 0..1,
                  "stage": "stage1_p3_temporal_pe" | "stage2_skyra", "model": str, "details": {...}}
    """
    hook = os.getenv("AI_CLASSIFIER")          # e.g. "my_module:predict" provided by the AI team
    if hook:
        import importlib
        mod, fn = hook.split(":")
        return getattr(importlib.import_module(mod), fn)(path)
    return {"verdict": "uncertain", "fake_score": None, "stage": "placeholder", "model": "none",
            "details": {"note": "AI_CLASSIFIER not configured; placeholder result"}}


def _get(url):
    with urllib.request.urlopen(url, timeout=60) as r:
        return json.loads(r.read())


def _post(url, body):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read())


def run_once(api):
    jobs = _get(f"{api}/api/analysis/queue?limit=10")
    for job in jobs:
        path = job.get("local_path")
        tmp = None
        if not path or not os.path.exists(path):          # worker on another machine: fetch the file
            tmp = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False)
            file_url = f"{api}/api/videos/{job['video_id']}/file"
            with urllib.request.urlopen(file_url, timeout=300) as r:
                tmp.write(r.read())
            tmp.close()
            path = tmp.name
        try:
            result = classify_video(path)
            _post(f"{api}/api/videos/{job['video_id']}/analysis", result)
            print(f"video {job['video_id']}: {result['verdict']} ({result.get('fake_score')})")
        finally:
            if tmp:
                os.unlink(tmp.name)
    return len(jobs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--api", default="http://localhost:8000")
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--interval", type=int, default=30)
    a = ap.parse_args()
    while True:
        n = run_once(a.api.rstrip("/"))
        if a.once:
            break
        if not n:
            time.sleep(a.interval)


if __name__ == "__main__":
    main()
