"""Export the captured, labelled data as a manifest (CSV or JSON) for evaluation / the AI team.

Each row carries the FINAL label plus every label kind separately (weak / model / human) so the AI
team can evaluate the model against human or weak labels without circularity."""
import csv
import io

from capture import db

FIELDS = ["id", "actor_id", "source", "source_video_id", "url", "title", "channel", "duration", "published_at",
          "track", "query", "query_intent", "relevance", "label", "label_source", "weak_label", "model_label",
          "human_label", "status", "face_decision", "face_max_similarity", "face_frames_matched", "storage_key", "storage_ref",
          "local_path", "ai_verdict", "ai_fake_score", "ai_stage", "discovered_at", "run_id"]


def rows(conn, actor_id=None, only_downloaded=True):
    sql = """SELECT v.*, a.verdict AS ai_verdict, a.fake_score AS ai_fake_score, a.stage AS ai_stage
             FROM videos v LEFT JOIN analyses a ON a.id = (SELECT MAX(id) FROM analyses WHERE video_id=v.id)
             WHERE 1=1"""
    args = []
    if actor_id:
        sql += " AND v.actor_id=?"; args.append(actor_id)
    if only_downloaded:
        sql += " AND v.storage_key IS NOT NULL"
    out = conn.query(sql + " ORDER BY v.actor_id, v.id", args)
    for r in out:
        for kind, row in db.labels_by_kind(conn, r["id"]).items():
            r[f"{kind}_label"] = row["label"]
    return out


def to_csv(records):
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=FIELDS, extrasaction="ignore")
    w.writeheader()
    for r in records:
        w.writerow(r)
    return buf.getvalue()


def summary(conn):
    out = {}
    for r in conn.query("""SELECT actor_id, label, status, COUNT(*) AS n FROM videos
                           GROUP BY actor_id, label, status"""):
        a = out.setdefault(r["actor_id"], {"by_label": {}, "by_status": {}, "total": 0})
        a["by_label"][r["label"] or "none"] = a["by_label"].get(r["label"] or "none", 0) + r["n"]
        a["by_status"][r["status"]] = a["by_status"].get(r["status"], 0) + r["n"]
        a["total"] += r["n"]
    return out
