/* Static-site stand-in for the prototype API (GitHub Pages build only).
 *
 * GitHub Pages serves files, so there is no FastAPI server and no model can run.
 * This module answers the same /api/... routes as prototype/backend/app.py from
 * data kept in the visitor's own browser (localStorage), seeded from
 * demo-data.json, which build_static_site.py generates from the backend's
 * fictional sample profiles, thresholds and model descriptions.
 *
 * It never produces a model output. A submitted video becomes a case whose every
 * analysis stage is "unavailable" and which has no findings. Nothing a visitor
 * enters leaves their browser.
 */
"use strict";

(function () {
  const KEY = "fyp-static-demo-v1";
  const UNAVAILABLE_MSG = "Not run: this static GitHub Pages site has no analysis server, and the models cannot run in a browser.";
  const JOB_ERROR = "No analysis server is connected to this static site, so SCRFD, ArcFace and GenD could not run. " +
    "Run the prototype locally (see prototype/README.md) or use \"Connect a local server\" at the top of the page";
  let seed = null;
  let state = null;

  class HttpError extends Error { constructor(status, msg) { super(msg); this.status = status; } }
  const now = () => Date.now() / 1000;
  const clone = (x) => JSON.parse(JSON.stringify(x));
  const save = () => { try { localStorage.setItem(KEY, JSON.stringify(state)); } catch (e) { /* kept for this visit only */ } };

  async function load() {
    if (state) return;
    if (!seed) {
      const res = await fetch("demo-data.json", { cache: "no-cache" });
      if (!res.ok) throw new Error("Could not load demo-data.json for the static demo.");
      seed = await res.json();
    }
    try { state = JSON.parse(localStorage.getItem(KEY) || "null"); } catch (e) { state = null; }
    if (!state || !state.actors) reset();
  }

  function reset() {
    const maxId = (rows) => rows.reduce((m, r) => Math.max(m, r.id), 0);
    state = {
      actors: clone(seed.actors), licences: clone(seed.licences), requests: [], videos: [], jobs: [], review_events: [],
      seq: { actors: maxId(seed.actors), licences: maxId(seed.licences), requests: 0, videos: 0, jobs: 0, review_events: 0 },
    };
    save();
  }

  const nextId = (t) => ++state.seq[t];
  const actorOr404 = (id) => { const a = state.actors.find((x) => x.id === id); if (!a) throw new HttpError(404, "Actor not found"); return a; };

  function actorSummary(a) {
    const s = clone(a);
    s.reference_count = 0; s.enrolled_reference_count = 0;
    s.offers = state.licences.filter((l) => l.actor_id === a.id && l.kind === "offer")
      .map((l) => ({ id: l.id, title: l.title, ai_alteration_allowed: l.ai_alteration_allowed }));
    s.matchable = false; // no reference photos can be enrolled without ArcFace
    return s;
  }

  const licencesFor = (id) => state.licences.filter((l) => l.actor_id === id)
    .sort((x, y) => (x.kind === y.kind ? x.id - y.id : x.kind < y.kind ? 1 : -1));

  function getActor(id) {
    const a = actorSummary(actorOr404(id));
    a.references = [];
    a.licences = clone(licencesFor(id));
    a.requests = clone(state.requests.filter((r) => r.actor_id === id).sort((x, y) => y.id - x.id));
    a.jobs = state.jobs.filter((j) => j.actor_ids.includes(id)).sort((x, y) => y.id - x.id).map((j) => jobPublic(j));
    return a;
  }

  function jobPublic(j, full = false) {
    const o = clone(j);
    const v = state.videos.find((x) => x.id === j.video_id);
    o.video = v ? { ...clone(v), media_url: null } : null;
    o.actors = j.actor_ids.map((id) => state.actors.find((a) => a.id === id)).filter(Boolean).map((a) => ({ id: a.id, name: a.name }));
    if (full) {
      o.result = null;
      o.review_events = clone(state.review_events.filter((e) => e.job_id === j.id).sort((x, y) => y.id - x.id));
      const aids = j.actor_ids.length === 1 ? j.actor_ids : [];
      o.permission_terms = aids.map((id) => {
        const a = state.actors.find((x) => x.id === id);
        return a && { actor: { id: a.id, name: a.name, monitoring_consent: a.monitoring_consent, consent_recorded_at: a.consent_recorded_at },
          licences: clone(licencesFor(id)) };
      }).filter(Boolean);
    } else {
      o.outcome = null;
    }
    return o;
  }

  function createUnavailableJob(videoId, actorIds) {
    const stages = {};
    for (const s of seed.stages) stages[s.key] = { label: s.label, state: "unavailable", message: UNAVAILABLE_MSG };
    const t = now();
    const j = { id: nextId("jobs"), video_id: videoId, actor_ids: actorIds, status: "failed", stage: null, progress: 0,
      stages, error: JOB_ERROR, review_status: "unreviewed", created_at: t, started_at: t, finished_at: t };
    state.jobs.push(j);
    return j;
  }

  function resolveActorIds(ids) {
    if (ids.length) { ids.forEach(actorOr404); return ids; }
    return state.actors.filter((a) => a.monitoring_consent).map((a) => a.id);
  }

  const str = (v) => (v === undefined || v === null || v === "" ? null : String(v));

  async function handle(path, opts = {}) {
    await load();
    const method = (opts.method || "GET").toUpperCase();
    const url = new URL(path, "http://static.invalid");
    const p = url.pathname;
    const body = typeof opts.body === "string" ? JSON.parse(opts.body) : opts.body;
    let m;

    if (p === "/api/system/models" && method === "GET") return clone(seed.models);
    if ((m = p.match(/^\/api\/system\/models\/(\w+)\/load$/)) && method === "POST") {
      const c = seed.models.components[m[1]]; if (!c) throw new HttpError(404, "Unknown component"); return clone(c);
    }

    if (p === "/api/actors" && method === "GET") return state.actors.slice().sort((x, y) => x.id - y.id).map(actorSummary);
    if (p === "/api/actors" && method === "POST") {
      if (!str(body.name)) throw new HttpError(422, "Name is required.");
      const t = now();
      const a = { id: nextId("actors"), name: body.name, headline: str(body.headline), bio: str(body.bio), location: str(body.location),
        languages: str(body.languages), skills: str(body.skills), day_rate: str(body.day_rate), availability: str(body.availability),
        listed_for_bookings: body.listed_for_bookings === false ? 0 : 1, monitoring_consent: body.monitoring_consent ? 1 : 0,
        consent_recorded_at: body.monitoring_consent ? t : null, is_sample: 0, created_at: t };
      state.actors.push(a); save(); return actorSummary(a);
    }
    if ((m = p.match(/^\/api\/actors\/(\d+)$/)) && method === "GET") return getActor(+m[1]);
    if ((m = p.match(/^\/api\/actors\/(\d+)\/consent$/)) && method === "POST") {
      const a = actorOr404(+m[1]); a.monitoring_consent = body.monitoring_consent ? 1 : 0; a.consent_recorded_at = now(); save(); return getActor(a.id);
    }
    if ((m = p.match(/^\/api\/actors\/(\d+)\/references$/)) && method === "POST") {
      actorOr404(+m[1]);
      throw new HttpError(503, "Reference photos cannot be enrolled on the static site: enrolment runs SCRFD and ArcFace on the analysis server. " +
        "Nothing was uploaded. Run the prototype locally, or connect a local server, to enrol photos.");
    }
    if ((m = p.match(/^\/api\/actors\/(\d+)\/references\/reprocess$/)) && method === "POST") return getActor(+m[1]);
    if ((m = p.match(/^\/api\/actors\/(\d+)\/references\/(\d+)$/)) && method === "DELETE") throw new HttpError(404, "Reference not found");
    if ((m = p.match(/^\/api\/actors\/(\d+)\/licences$/)) && method === "POST") {
      const id = actorOr404(+m[1]).id;
      if (!str(body.title)) throw new HttpError(422, "Title is required.");
      const kind = body.kind === "agreement" ? "agreement" : "offer";
      state.licences.push({ id: nextId("licences"), actor_id: id, kind, status: str(body.status) || "listed", licensee: str(body.licensee),
        title: body.title, permitted_uses: str(body.permitted_uses), channels: str(body.channels), territories: str(body.territories),
        start_date: str(body.start_date), end_date: str(body.end_date), max_uses: body.max_uses ?? null,
        ai_alteration_allowed: body.ai_alteration_allowed ? 1 : 0, voice_cloning_allowed: body.voice_cloning_allowed ? 1 : 0,
        prohibited_uses: str(body.prohibited_uses), fee: str(body.fee), version: 1, created_at: now() });
      save(); return getActor(id);
    }
    if ((m = p.match(/^\/api\/actors\/(\d+)\/requests$/)) && method === "POST") {
      const id = actorOr404(+m[1]).id;
      if (!str(body.producer) || !str(body.production)) throw new HttpError(422, "Producer and production are required.");
      state.requests.push({ id: nextId("requests"), actor_id: id, request_type: body.request_type === "likeness_licence" ? "likeness_licence" : "booking",
        producer: body.producer, production: body.production, role_or_use: str(body.role_or_use), dates: str(body.dates),
        message: str(body.message), status: "submitted", created_at: now() });
      save(); return getActor(id);
    }
    if ((m = p.match(/^\/api\/requests\/(\d+)\/status$/)) && method === "POST") {
      const r = state.requests.find((x) => x.id === +m[1]); if (!r) throw new HttpError(404, "Request not found");
      if (!["submitted", "accepted", "declined", "changes_requested", "cancelled"].includes(body.status)) throw new HttpError(422, "Invalid status");
      r.status = body.status; save(); return getActor(r.actor_id);
    }

    if (p === "/api/videos" && method === "POST") {
      const fd = body;
      if (fd.get("permitted") !== "true") throw new HttpError(400, "Confirm that you are permitted to submit this video for analysis.");
      const file = fd.get("file");
      const ids = resolveActorIds(String(fd.get("actor_ids") || "").split(",").filter((x) => x.trim()).map(Number));
      const name = file && file.name ? file.name : null;
      // Only the file name and the metadata typed in are kept; the video itself is not read or stored.
      const v = { id: nextId("videos"), original_name: name, origin: "upload", source_id: str(fd.get("source_id")),
        source_url: str(fd.get("source_url")), title: str(fd.get("title")) || name, publisher: str(fd.get("publisher")),
        discovery_query: str(fd.get("discovery_query")), discovered_at: null, adapter_name: "manual-upload (static site)", extra: {}, created_at: now() };
      state.videos.push(v);
      const j = createUnavailableJob(v.id, ids); save();
      return { job_id: j.id, video_id: v.id, status: j.status, status_url: `/api/jobs/${j.id}` };
    }
    if (p === "/api/videos/link") throw new HttpError(503, "Paste-a-link needs the analysis server to download the video. Connect a server at the top of the page, or upload a file.");
    if (p === "/api/ingest") throw new HttpError(503, "POST /api/ingest needs the analysis server; it is not available on the static site.");

    if (p === "/api/jobs" && method === "GET") {
      const rs = url.searchParams.get("review_status");
      return state.jobs.filter((j) => !rs || j.review_status === rs).sort((x, y) => y.id - x.id).map((j) => jobPublic(j));
    }
    if ((m = p.match(/^\/api\/jobs\/(\d+)$/)) && method === "GET") {
      const j = state.jobs.find((x) => x.id === +m[1]); if (!j) throw new HttpError(404, "Job not found"); return jobPublic(j, true);
    }
    if ((m = p.match(/^\/api\/jobs\/(\d+)\/retry$/)) && method === "POST") {
      const j = state.jobs.find((x) => x.id === +m[1]); if (!j) throw new HttpError(404, "Job not found");
      const k = createUnavailableJob(j.video_id, j.actor_ids); save(); return { job_id: k.id };
    }
    if ((m = p.match(/^\/api\/jobs\/(\d+)\/review$/)) && method === "POST") {
      const j = state.jobs.find((x) => x.id === +m[1]); if (!j) throw new HttpError(404, "Job not found");
      if (!["unreviewed", "follow_up", "no_action", "escalated"].includes(body.review_status)) throw new HttpError(422, "Invalid review status");
      j.review_status = body.review_status;
      state.review_events.push({ id: nextId("review_events"), job_id: j.id, review_status: body.review_status,
        reviewer: str(body.reviewer), note: str(body.note), created_at: now() });
      save(); return jobPublic(j, true);
    }
    throw new HttpError(404, `Not available on the static site: ${method} ${p}`);
  }

  window.DemoBackend = { handle, reset: async () => { await load(); reset(); } };
})();
