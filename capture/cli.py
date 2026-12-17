"""Command line for the capture pipeline.

  python -m capture.cli actors                         list onboarded actors
  python -m capture.cli enroll hania-aamir             build reference face gallery (once per actor)
  python -m capture.cli capture hania-aamir            search YouTube + filter + download + face-verify
  python -m capture.cli capture --all                  every onboarded actor
  python -m capture.cli discover hania-aamir           search + metadata only (no downloads)
  python -m capture.cli process                        download + verify everything discovered
  python -m capture.cli submit hania-aamir <url> --label fake   a single link: download + face check now
  python -m capture.cli retry [hania-aamir]            re-try failed downloads now
  python -m capture.cli retry --ids 118 120            force these videos through download + face check
  python -m capture.cli label 118 fake                 set a human label
  python -m capture.cli videos hania-aamir             what was captured
  python -m capture.cli export --csv out.csv           labelled dataset manifest
  python -m capture.cli run-daily                      one crawl of every active actor (logged)
  python -m capture.cli scheduler [--at 03:00]         run-daily every day, catches up after downtime
  python -m capture.cli runs                           run log
  python -m capture.cli channel add hania-aamir @handle   register an official channel (Track A)
  python -m capture.cli gdrive-auth                    one-time Google Drive sign-in (CAPTURE_STORAGE=gdrive)
  python -m capture.cli serve                          start the API on :8000
"""
import argparse
import json
import logging

from capture import actors, config, dataset, db, pipeline


def _print_progress(p):
    print("  ..", " ".join(f"{k}={v}" for k, v in p.items()))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-v", "--verbose", action="store_true")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("actors")
    p = sub.add_parser("enroll"); p.add_argument("actor_id", nargs="?"); p.add_argument("--all", action="store_true")
    for name in ("capture", "discover"):
        p = sub.add_parser(name); p.add_argument("actor_id", nargs="?"); p.add_argument("--all", action="store_true")
        p.add_argument("--per-query", type=int, default=config.RESULTS_PER_QUERY)
        p.add_argument("--max-downloads", type=int, default=config.MAX_DOWNLOADS_PER_RUN)
    p = sub.add_parser("process"); p.add_argument("actor_id", nargs="?")
    p.add_argument("--max-downloads", type=int, default=config.MAX_DOWNLOADS_PER_RUN)
    p = sub.add_parser("submit"); p.add_argument("actor_id"); p.add_argument("url")
    p.add_argument("--label", choices=["real", "fake", "unknown"]); p.add_argument("--note")
    p = sub.add_parser("retry"); p.add_argument("actor_id", nargs="?"); p.add_argument("--ids", nargs="+", type=int)
    p = sub.add_parser("label"); p.add_argument("video_id", type=int); p.add_argument("label", choices=["real", "fake", "unknown"])
    p.add_argument("--note")
    p = sub.add_parser("videos"); p.add_argument("actor_id", nargs="?"); p.add_argument("--status")
    p = sub.add_parser("export"); p.add_argument("--csv"); p.add_argument("--json"); p.add_argument("--actor")
    sub.add_parser("run-daily")
    sub.add_parser("gdrive-auth")
    p = sub.add_parser("scheduler"); p.add_argument("--at", default=config.SCHEDULE_AT)
    sub.add_parser("runs")
    p = sub.add_parser("channel"); p.add_argument("action", choices=["add", "list"]); p.add_argument("actor_id")
    p.add_argument("value", nargs="?", help="@handle or UC... channel id")
    p.add_argument("--kind", default="official", choices=["official", "trusted"])
    p = sub.add_parser("serve"); p.add_argument("--port", type=int, default=8000); p.add_argument("--host", default="127.0.0.1")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING, format="%(levelname)s %(message)s")

    if args.cmd == "serve":
        import uvicorn
        uvicorn.run("capture.api:app", host=args.host, port=args.port)
        return
    if args.cmd == "gdrive-auth":
        from capture import storage
        st = storage.gdrive_authorize()
        print("Google Drive connected. Media folder:", st.folder_link())
        print("Now set CAPTURE_STORAGE=gdrive before running the pipeline.")
        return
    if args.cmd == "scheduler":
        from capture import scheduler
        scheduler.loop(args.at)
        return

    conn = db.connect()
    profiles = actors.sync_to_db(conn)
    if getattr(args, "all", False):
        profiles = [p for p in profiles if p.get("active", True)]

    def targets():
        if getattr(args, "all", False):
            return [p["id"] for p in profiles]
        if not args.actor_id:
            ap.error("give an actor id or --all")
        return [args.actor_id]

    if args.cmd == "actors":
        for p in profiles:
            a = db.get_actor(conn, p["id"])
            print(f"{p['id']:<20} {p['name']:<20} active={p['active']} refs={a['reference_count']} "
                  f"enrolled={a['enrolled_at'] or 'no'} official_channels={len(p['official_channels'])}")
    elif args.cmd == "run-daily":
        run = pipeline.run_daily(conn, progress=_print_progress)
        print(json.dumps(run, indent=2, default=str))
    elif args.cmd == "runs":
        for r in db.list_runs(conn):
            new = sum((c or {}).get("new_videos", 0) for c in (r.get("counts") or {}).values())
            print(f"#{r['id']:<4} {r['kind']:<7} {r['status']:<8} {r['started_at']} -> {r['finished_at'] or '...'} "
                  f"new={new} errors={len(r.get('errors') or [])}")
    elif args.cmd == "channel":
        if args.action == "add":
            v = args.value or ap.error("give @handle or channel id")
            if v.startswith("UC") and len(v) == 24:
                db.add_channel(conn, args.actor_id, args.kind, channel_id=v)
            else:
                db.add_channel(conn, args.actor_id, args.kind, handle=v)
        for c in db.list_channels(conn, args.actor_id):
            print(f"{c['id']:<4} {c['kind']:<9} {c['name'] or '':<28} id={c['channel_id'] or '?'} "
                  f"checked={c['last_checked_at'] or '-'} backfilled={c['backfilled_at'] or 'no'}")
    elif args.cmd == "enroll":
        for aid in targets():
            print(f"Enrolling {aid} ...")
            print(json.dumps({k: v for k, v in pipeline.enroll(conn, aid).items() if k != "sources"}, indent=2))
            print(f"  check the faces: {config.REFERENCE_CACHE_DIR / aid / 'contact_sheet.jpg'}")
    elif args.cmd == "discover":
        for aid in targets():
            ids = pipeline.discover(conn, aid, limit_per_query=args.per_query, progress=_print_progress)
            print(f"{aid}: {len(ids)} new videos saved")
    elif args.cmd == "process":
        print(pipeline.process_pending(conn, args.actor_id, max_downloads=args.max_downloads, progress=_print_progress))
    elif args.cmd == "capture":
        for aid in targets():
            print(f"Capturing {aid} ...")
            try:
                print(json.dumps(pipeline.run_capture(conn, aid, limit_per_query=args.per_query,
                                                      max_downloads=args.max_downloads, progress=_print_progress), indent=2))
            except Exception as e:                     # one actor failing must not stop the others
                print(f"  !! {aid} stopped: {str(e)[:300]}")
    elif args.cmd == "submit":
        vid = pipeline.submit_url(conn, args.actor_id, args.url, label=args.label, note=args.note)
        v = db.get_video(conn, vid)
        print(json.dumps({k: v[k] for k in ("id", "title", "status", "status_reason", "label", "label_source",
                                            "face_decision", "face_max_similarity", "storage_key", "local_path")},
                         indent=2, default=str))
    elif args.cmd == "retry":
        print(json.dumps(pipeline.retry(conn, args.actor_id, args.ids, progress=_print_progress), indent=2))
    elif args.cmd == "label":
        if not db.get_video(conn, args.video_id):
            ap.error(f"no video {args.video_id}")
        db.add_label(conn, args.video_id, "human", args.label, source="cli", reasons=[args.note or "set by reviewer"])
        v = db.get_video(conn, args.video_id)
        print(f"#{v['id']} label={v['label']} ({v['label_source']})")
    elif args.cmd == "videos":
        for v in db.list_videos(conn, actor_id=args.actor_id, status=args.status):
            sim = f"{v['face_max_similarity']:.2f}" if v["face_max_similarity"] is not None else "  - "
            print(f"#{v['id']:<4} {v['label'] or '-':<7} {v['status']:<18} {v.get('track') or '':<8} sim={sim} "
                  f"rel={v['relevance'] or 0:.2f} "
                  f"{(v['title'] or '')[:60]!r}")
    elif args.cmd == "export":
        recs = dataset.rows(conn, args.actor)
        if args.csv:
            open(args.csv, "w", encoding="utf-8", newline="").write(dataset.to_csv(recs))
        if args.json:
            json.dump(recs, open(args.json, "w", encoding="utf-8"), indent=2, default=str, ensure_ascii=False)
        print(f"{len(recs)} rows exported")
        print(json.dumps(dataset.summary(conn), indent=2))


if __name__ == "__main__":
    main()
