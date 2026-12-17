"""Orchestration of the crawler.

Per actor:
  Track A  official channels  -> RSS feed every run + one-time yt-dlp backfill (videos / shorts / streams)
  Track B  appearance search  -> yt-dlp search for name/alias x (real | fake) queries
  both     -> metadata screen + weak label -> dedup on YouTube id -> download queue (rate limited,
              retried with backoff) -> face verification -> confirmed videos to the AI queue

    run_daily(conn)                    the scheduled job (all active actors, logged in `runs`)
    run_capture(conn, actor_id)        one actor, on demand
    enroll(conn, actor_id)             reference face gallery
    submit_url(conn, actor_id, url)    user-submitted link
"""
import logging
import time
from pathlib import Path

from capture import actors, ai_bridge, config, db, face_verify, metadata, storage
from capture import statuses as S
from capture.youtube import MediaUnavailable, YouTubeBlocked, YouTubeSource

log = logging.getLogger("capture")


def _progress(cb, **kw):
    if cb:
        cb(kw)


# ---------------------------------------------------------------- enrollment
def enroll(conn, actor_id, source=None):
    """Reference gallery from hand-picked images + hand-picked reference video segments."""
    source = source or YouTubeSource()
    profile = actors.load_profile(conn, actor_id)
    images = actors.reference_images(actor_id)
    videos = []
    ref_dir = config.REFERENCE_CACHE_DIR / actor_id / "videos"
    for i, rv in enumerate(profile.get("reference_videos", [])):
        rv = {"url": rv} if isinstance(rv, str) else rv
        try:
            stem = f"ref_{i:02d}"
            existing = sorted(ref_dir.glob(f"{stem}.*"))
            path = str(existing[0]) if existing else source.download(rv["url"], ref_dir, stem, rv.get("start"), rv.get("end"))
            videos.append(path)
        except Exception as e:
            log.warning("reference video %s failed: %s", rv.get("url"), e)
    auto = []
    if not images and not videos:
        auto = auto_reference_videos(profile, source, ref_dir)
        videos = auto
        log.warning("no hand-picked references for %s: bootstrapped from %d interview clips; "
                    "CHECK the contact sheet and replace with hand-picked references", actor_id, len(auto))
    summary = face_verify.enroll_actor(actor_id, image_paths=images, video_paths=videos)
    db.mark_enrolled(conn, actor_id, summary["kept"])
    summary.update(images=len(images), reference_videos=len(videos), auto_bootstrapped=bool(auto))
    return summary


def auto_reference_videos(profile, source, ref_dir, n=4, seconds=45):
    """Fallback when nobody hand-picked references: short segments of top interview results with the
    actor's name in the title. Outlier rejection in build_gallery removes interviewers."""
    paths, seen = [], set()
    for q in (f"{profile['name']} interview", f"{profile['name']} solo interview"):
        try:
            hits = source.search(q, 8)
        except Exception as e:
            log.warning("reference search failed: %s", e)
            continue
        for h in hits:
            if len(paths) >= n or h["id"] in seen:
                continue
            seen.add(h["id"])
            if not any(metadata._contains(metadata.normalise(h.get("title")), nm) for nm in metadata.actor_names(profile)):
                continue
            if metadata.find_keywords(h.get("title") or "", metadata.FAKE_KEYWORDS + metadata.UNSAFE_KEYWORDS):
                continue
            try:
                paths.append(source.download(f"https://www.youtube.com/watch?v={h['id']}", ref_dir, f"auto_{h['id']}", 15, 15 + seconds))
            except Exception as e:
                log.warning("reference download failed for %s: %s", h["id"], e)
    return paths


# ---------------------------------------------------------------- ingest (shared by both tracks)
def ingest(conn, profile, source, video_id, query, intent, track, run_id=None, flat=None):
    """Fetch full metadata for one YouTube id, screen + label it, save it. Returns new row id or None."""
    actor_id = profile["id"]
    if db.find_video(conn, actor_id, video_id):
        return None                                           # dedup on YouTube id (per actor)
    dur = (flat or {}).get("duration")
    if dur and dur > config.MAX_DURATION_SEC * 3:             # cheap pre-filter before the metadata request
        return None
    try:
        rec = source.fetch_metadata(video_id)
    except YouTubeBlocked:
        raise
    except Exception as e:                        # age-restricted, private, removed ... skip this one video
        log.info("skipping %s: %s", video_id, str(e)[:150])
        return None
    rec.update(actor_id=actor_id, query=query, query_intent=intent, track=track, run_id=run_id)
    metadata.annotate(rec, profile)
    rec["status"] = S.DISCOVERED if rec["keep"] else S.FILTERED_OUT
    weak = (rec["label"], rec["label_source"], rec["label_reasons"])
    rec["label_source"] = f"weak:{weak[1]}"
    row_id = db.insert_video(conn, rec)
    if row_id:
        db.add_label(conn, row_id, "weak", weak[0], source=weak[1], reasons=weak[2])
    return row_id


# ---------------------------------------------------------------- Track B: search
def discover(conn, actor_id, source=None, limit_per_query=None, intents=("real", "fake"), progress=None, run_id=None,
             errors=None):
    source = source or YouTubeSource()
    profile = actors.load_profile(conn, actor_id)
    new_ids, seen = [], set()
    queries = [(q, i) for q, i in metadata.build_queries(profile) if i in intents]
    for qi, (q, intent) in enumerate(queries):
        _progress(progress, stage="search", query=q, n=qi + 1, of=len(queries))
        try:
            hits = source.search(q, limit_per_query)
        except YouTubeBlocked:
            raise
        except Exception as e:
            log.warning("search failed for %r: %s", q, e)
            if errors is not None:
                errors.append(f"search {q!r}: {str(e)[:200]}")
            continue
        for hit in hits:
            if hit["id"] in seen:
                continue
            seen.add(hit["id"])
            row = ingest(conn, profile, source, hit["id"], q, intent, "search", run_id, hit)
            if row:
                new_ids.append(row)
    return new_ids


# ---------------------------------------------------------------- Track A: official channels
def crawl_channels(conn, actor_id, source=None, run_id=None, progress=None):
    """RSS for every official channel (each run) + one-time backfill. Returns (new ids, errors)."""
    source = source or YouTubeSource()
    profile = actors.load_profile(conn, actor_id)
    new_ids, errors = [], []
    for ch in db.list_channels(conn, actor_id, "official"):
        label = ch.get("handle") or ch.get("name") or ch.get("channel_id")
        try:
            if not ch.get("channel_id"):
                cid, cname = source.resolve_channel(ch.get("handle") or ch["name"])
                db.update_channel(conn, ch["id"], channel_id=cid, name=ch.get("name") or cname)
                ch["channel_id"] = cid
            _progress(progress, stage="rss", channel=label)
            entries = [(e["id"], "rss", e) for e in source.channel_feed(ch["channel_id"])]
            if not ch.get("backfilled_at"):
                _progress(progress, stage="backfill", channel=label)
                entries += [(e["id"], "backfill", e) for e in source.channel_backfill(ch["channel_id"])]
            latest = None
            for vid, track, e in entries:
                row = ingest(conn, profile, source, vid, f"channel:{label}", "channel", track, run_id, e)
                if row:
                    new_ids.append(row)
                if e.get("published") and (latest is None or e["published"] > latest):
                    latest = e["published"]
            fields = {"last_checked_at": db.now(), "last_error": None}
            if latest:
                fields["last_video_at"] = latest
            if not ch.get("backfilled_at"):
                fields["backfilled_at"] = db.now()
            db.update_channel(conn, ch["id"], **fields)
        except YouTubeBlocked:
            raise
        except Exception as e:
            db.update_channel(conn, ch["id"], last_checked_at=db.now(), last_error=str(e)[:300])
            errors.append(f"channel {label}: {e}")
    return new_ids, errors


# ---------------------------------------------------------------- download + verify (with retries)
def _schedule_retry(conn, row, err):
    attempts = (row.get("attempts") or 0) + 1
    if attempts >= config.MAX_ATTEMPTS:
        db.update_video(conn, row["id"], status=S.DOWNLOAD_FAILED, attempts=attempts, next_attempt_at=None,
                        status_reason=f"gave up after {attempts} attempts: {str(err)[:250]}")
    else:
        delay = config.RETRY_BASE_SEC * (3 ** (attempts - 1))
        db.update_video(conn, row["id"], status=S.DOWNLOAD_FAILED, attempts=attempts,
                        next_attempt_at=db.iso_in(delay), status_reason=f"attempt {attempts} failed, retry in "
                        f"{delay // 60} min: {str(err)[:200]}")


def download(conn, video_row, source=None):
    """Download into media storage. Returns local path, or None. Raises YouTubeBlocked."""
    source = source or YouTubeSource()
    st = storage.get_storage()
    key = storage.video_key(video_row["actor_id"], video_row["source_video_id"])
    work_dir = st.work_path(key).parent
    try:
        path = source.download(video_row["url"], work_dir, Path(key).stem)
        if Path(path).suffix != ".mp4":                       # rare: merged into .mkv/.webm
            key = storage.video_key(video_row["actor_id"], video_row["source_video_id"], Path(path).suffix)
        path = storage.move_into(path, key)
        db.update_video(conn, video_row["id"], status=S.DOWNLOADED, storage_key=key,
                        local_path=str(path) if st.kind == "local" else None,
                        file_size=Path(path).stat().st_size, status_reason=None, next_attempt_at=None)
        return str(path)
    except YouTubeBlocked:
        raise
    except MediaUnavailable as e:
        db.update_video(conn, video_row["id"], status=S.MEDIA_UNAVAILABLE, status_reason=str(e)[:300],
                        next_attempt_at=None)
    except Exception as e:
        _schedule_retry(conn, video_row, e)
    return None


def verify(conn, video_row, path=None):
    """Face-similarity check on the downloaded file; evidence frames go to media storage."""
    st = storage.get_storage()
    path = path or video_row.get("local_path") or str(st.local_copy(video_row["storage_key"]))
    ev_prefix = storage.evidence_prefix(video_row["actor_id"], video_row["source_video_id"])
    ev_dir = st.work_path(ev_prefix + "/x").parent
    try:
        res = face_verify.verify_video(path, video_row["actor_id"], evidence_dir=ev_dir)
    except face_verify.FaceModelsUnavailable as e:
        _upload_video(conn, st, video_row)
        db.update_video(conn, video_row["id"], status=S.VERIFY_SKIPPED, face_decision="skipped",
                        status_reason=str(e)[:300], analysis_status="pending")
        return "skipped"
    except Exception as e:                                   # corrupt file, codec problem ...
        db.update_video(conn, video_row["id"], status=S.VERIFY_FAILED, status_reason=str(e)[:300])
        return "failed"
    for ev in res["evidence"]:                               # store evidence frames as media keys
        if ev.get("frame_path"):
            key = f"{ev_prefix}/{Path(ev['frame_path']).name}"
            ev["key"] = key
            ev["ref"] = st.commit(key)
            if st.kind != "local":
                ev["frame_path"] = None
    _upload_video(conn, st, video_row)
    status = {"confirmed": S.ACTOR_CONFIRMED, "uncertain": S.ACTOR_UNCERTAIN, "not_present": S.ACTOR_NOT_PRESENT,
              "no_face": S.NO_FACE, "split_screen": S.SPLIT_SCREEN}[res["decision"]]
    db.update_video(conn, video_row["id"], status=status, face_decision=res["decision"],
                    face_max_similarity=res["max_similarity"], face_mean_similarity=res["mean_similarity"],
                    face_frames_sampled=res["frames_sampled"], face_frames_with_face=res["frames_with_face"],
                    face_frames_matched=res["frames_matched"], face_evidence=res["evidence"],
                    analysis_status="pending" if status == S.ACTOR_CONFIRMED else None)
    return res["decision"]


def _upload_video(conn, st, video_row):
    """Non-local storage (Drive / S3): upload the video after verification and remember its file id."""
    if st.kind != "local" and video_row.get("storage_key"):
        db.update_video(conn, video_row["id"], storage_ref=st.commit(video_row["storage_key"]))


def pending_rows(conn, actor_id=None, limit=20):
    """New downloads first (fake before real, most relevant first), then retries that are due."""
    sql = f"""SELECT * FROM videos WHERE (status=? OR (status=? AND next_attempt_at IS NOT NULL AND next_attempt_at <= ?
              AND COALESCE(attempts,0) < ?)) {"AND actor_id=?" if actor_id else ""}
              ORDER BY CASE status WHEN ? THEN 0 ELSE 1 END,
                       CASE label WHEN 'fake' THEN 0 WHEN 'real' THEN 1 ELSE 2 END, relevance DESC LIMIT ?"""
    args = [S.DISCOVERED, S.DOWNLOAD_FAILED, db.now(), config.MAX_ATTEMPTS] + ([actor_id] if actor_id else []) \
        + [S.DISCOVERED, limit]
    return conn.query(sql, args)


def process_pending(conn, actor_id=None, source=None, max_downloads=None, progress=None):
    """Download + verify queued videos. Stops early (leaving the rest queued) if YouTube blocks us."""
    rows = pending_rows(conn, actor_id, max_downloads or config.MAX_DOWNLOADS_PER_RUN)
    counts = {}
    for i, row in enumerate(rows):
        _progress(progress, stage="download", video=row["source_video_id"], n=i + 1, of=len(rows))
        path = download(conn, row, source)                    # may raise YouTubeBlocked
        if not path:
            st = db.get_video(conn, row["id"])["status"]
            counts[st] = counts.get(st, 0) + 1
            continue
        _progress(progress, stage="verify", video=row["source_video_id"], n=i + 1, of=len(rows))
        decision = verify(conn, db.get_video(conn, row["id"]), path)
        counts[decision] = counts.get(decision, 0) + 1
        if decision in ("confirmed", "skipped"):
            ai_bridge.notify(conn, row["id"])
    return counts


# ---------------------------------------------------------------- runs
def run_capture(conn, actor_id, source=None, limit_per_query=None, max_downloads=None, progress=None, run_id=None):
    """Both tracks + downloads for ONE actor."""
    t0 = time.time()
    if face_verify.load_gallery(actor_id) is None:
        log.warning("actor %s not enrolled yet: run `python -m capture.cli enroll %s`", actor_id, actor_id)
    own_run = run_id is None
    if own_run:
        run_id = db.start_run(conn, "manual", [actor_id])
    errors = []
    try:
        ch_new, ch_err = crawl_channels(conn, actor_id, source, run_id, progress)
        errors += ch_err
        new = discover(conn, actor_id, source, limit_per_query, progress=progress, run_id=run_id, errors=errors)
        counts = process_pending(conn, actor_id, source, max_downloads, progress=progress)
        result = {"actor_id": actor_id, "run_id": run_id, "new_videos": len(new) + len(ch_new),
                  "new_from_channels": len(ch_new), "new_from_search": len(new), "processed": counts,
                  "errors": errors, "seconds": round(time.time() - t0, 1)}
        if own_run:
            db.update_run(conn, run_id, status="partial" if errors else "done", counts={actor_id: result}, errors=errors)
        return result
    except Exception as e:
        if own_run:
            db.update_run(conn, run_id, status="failed", errors=errors + [str(e)[:500]])
        raise


def run_daily(conn, source=None, actor_ids=None, kind="daily", progress=None):
    """The scheduled job: every active actor, logged in `runs`. One failing actor never stops the others;
    if YouTube blocks us the run stops early and everything unfinished stays queued for the next run."""
    source = source or YouTubeSource()
    if db.active_run(conn):
        log.warning("another run is still in progress; skipping")
        return None
    ids = actor_ids or [a["id"] for a in db.list_actors(conn, active_only=True)]
    run_id = db.start_run(conn, kind, ids)
    counts, errors, status = {}, [], "done"
    for aid in ids:
        try:
            counts[aid] = run_capture(conn, aid, source, max_downloads=config.MAX_DOWNLOADS_PER_ACTOR,
                                      progress=progress, run_id=run_id)
            errors += [f"{aid}: {e}" for e in counts[aid]["errors"]]
        except YouTubeBlocked as e:
            errors.append(f"{aid}: YouTube blocked requests ({e}). Stopped; queued work continues next run. "
                          "Set YTDLP_BROWSER/YTDLP_COOKIES or wait.")
            status = "partial"
            break
        except Exception as e:
            log.exception("actor %s failed", aid)
            errors.append(f"{aid}: {e}")
        db.update_run(conn, run_id, counts=counts, errors=errors)        # heartbeat + partial results
    if errors and status == "done":
        status = "partial"
    db.update_run(conn, run_id, status=status, counts=counts, errors=errors)
    return db.get_run(conn, run_id)


def _download_and_verify(conn, row_id, source):
    row = db.get_video(conn, row_id)
    path = download(conn, row, source)
    decision = None
    if path:
        decision = verify(conn, db.get_video(conn, row_id), path)
        if decision in ("confirmed", "skipped"):
            ai_bridge.notify(conn, row_id)
    return decision


def submit_url(conn, actor_id, url, source=None, label=None, note=None):
    """User-submitted link: downloaded and face-verified right away, whatever the filters said.
    label='fake'|'real' records a HUMAN label (it wins over the automatic one)."""
    source = source or YouTubeSource()
    profile = actors.load_profile(conn, actor_id)
    rec = source.fetch_metadata(url)
    existing = db.find_video(conn, actor_id, rec["source_video_id"])
    if existing:
        row_id = existing["id"]
    else:
        rec.update(actor_id=actor_id, query="submitted", query_intent="submitted", track="submitted")
        metadata.annotate(rec, profile)
        rec["status"] = S.DISCOVERED
        weak = (rec["label"], rec["label_source"], rec["label_reasons"])
        rec["label_source"] = f"weak:{weak[1]}"
        row_id = db.insert_video(conn, rec)
        db.add_label(conn, row_id, "weak", weak[0], source=weak[1], reasons=weak[2])
    if label:
        db.add_label(conn, row_id, "human", label, source="submitted", reasons=[note or "label given when submitted"])
    row = db.get_video(conn, row_id)
    have_file = row.get("storage_key") and (row.get("local_path") is None or Path(row["local_path"]).exists())
    if not (have_file and row.get("face_decision")):
        db.update_video(conn, row_id, status=S.DISCOVERED, status_reason="submitted by user", attempts=0,
                        next_attempt_at=None)
        _download_and_verify(conn, row_id, source)
    return row_id


RETRYABLE = (S.DOWNLOAD_FAILED, S.MEDIA_UNAVAILABLE, S.VERIFY_FAILED)


def retry(conn, actor_id=None, ids=None, source=None, max_downloads=None, progress=None):
    """Re-queue failed downloads and process them now. With ids: force those videos (any status,
    e.g. filtered_out) through download + face check."""
    if ids:
        targets = [db.get_video(conn, i) for i in ids]
        targets = [t for t in targets if t and (not actor_id or t["actor_id"] == actor_id)]
    else:
        sql = f"SELECT * FROM videos WHERE status IN ({','.join('?' * len(RETRYABLE))})"
        args = list(RETRYABLE)
        if actor_id:
            sql += " AND actor_id=?"; args.append(actor_id)
        targets = conn.query(sql, args)
    for t in targets:
        db.update_video(conn, t["id"], status=S.DISCOVERED, attempts=0, next_attempt_at=None,
                        status_reason="re-queued by retry")
    if ids:
        source = source or YouTubeSource()
        counts = {}
        for i, t in enumerate(targets):
            _progress(progress, stage="download", video=t["source_video_id"], n=i + 1, of=len(targets))
            d = _download_and_verify(conn, t["id"], source) or db.get_video(conn, t["id"])["status"]
            counts[d] = counts.get(d, 0) + 1
        return {"requeued": len(targets), "processed": counts}
    return {"requeued": len(targets),
            "processed": process_pending(conn, actor_id, source, max_downloads or max(len(targets), 1), progress)}
