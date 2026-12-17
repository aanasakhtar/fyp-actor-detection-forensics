"""Hand-off between the capture pipeline and the AI deepfake pipeline (Anas's cascade).

Two ways to integrate, both supported:
  PULL (default): the GPU worker calls GET /api/analysis/queue, downloads /api/videos/{id}/file,
                  runs the cascade, then POST /api/videos/{id}/analysis with the result.
  PUSH:           set AI_PIPELINE_URL; each verified video is POSTed there as JSON (see payload()).
"""
import json
import logging
import urllib.request

from capture import config, db

log = logging.getLogger("capture.ai_bridge")


def payload(video):
    return {
        "video_id": video["id"],
        "actor_id": video["actor_id"],
        "source_url": video["url"],
        "file_url": f"{config.PUBLIC_BASE_URL}/api/videos/{video['id']}/file",
        "local_path": video.get("local_path"),         # only valid on the same machine
        "storage_key": video.get("storage_key"),
        "storage_ref": video.get("storage_ref"),       # Drive file id when CAPTURE_STORAGE=gdrive
        "callback_url": f"{config.PUBLIC_BASE_URL}/api/videos/{video['id']}/analysis",
        "face_evidence": video.get("face_evidence"),
        "metadata_label": video.get("label"),
    }


def notify(conn, video_id):
    if not config.AI_PIPELINE_URL:
        return False
    video = db.get_video(conn, video_id)
    req = urllib.request.Request(config.AI_PIPELINE_URL, data=json.dumps(payload(video)).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    try:
        urllib.request.urlopen(req, timeout=10).read()
        db.update_video(conn, video_id, analysis_status="sent")
        return True
    except Exception as e:
        log.warning("could not push video %s to AI pipeline: %s", video_id, e)
        return False
