/* Likeness monitoring prototype: single-page front end (no build step). */
"use strict";

const $app = document.getElementById("app");
let pollTimer = null;
let cachedModels = null;

// ------------------------------------------------------------------ utilities
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const fmt = (n, d = 3) => (n === null || n === undefined ? "–" : Number(n).toFixed(d));
const fmtTime = (s) => { if (s === null || s === undefined) return "–"; const m = Math.floor(s / 60); return `${m}:${(s - m * 60).toFixed(1).padStart(4, "0")}`; };
const fmtDate = (t) => (t ? new Date(t * 1000).toLocaleString() : "–");
const initials = (name) => name.replace(/^Sample Actor:\s*/, "").split(/\s+/).map((w) => w[0]).slice(0, 2).join("").toUpperCase();

// ------------------------------------------------------------------ where the API lives
// Served by the FastAPI app (prototype/run.sh): same origin, as before.
// Static GitHub Pages build (config.js sets staticSite): either a local analysis server the visitor
// connects to (its address is kept in this browser only), or the in-browser stand-in in demo-backend.js,
// which holds fictional sample data and never produces a model output.
const CONFIG = window.FYP_CONFIG || {};
// Browser storage can be missing or refused (private windows, sandboxed frames); the app still works without it.
const store = {
  get: (k) => { try { return localStorage.getItem(k); } catch (e) { return null; } },
  set: (k, v) => { try { localStorage.setItem(k, v); } catch (e) { /* not saved */ } },
  remove: (k) => { try { localStorage.removeItem(k); } catch (e) { /* nothing to remove */ } },
};
const SERVER_KEY = "fyp-analysis-server";
const STATIC_SITE = !!CONFIG.staticSite;
const SERVER = STATIC_SITE ? (store.get(SERVER_KEY) || "") : "";
const API_MODE = !STATIC_SITE ? "same-origin" : SERVER ? "remote" : "static-demo";

// ------------------------------------------------------------------ sign-in
// A server started with FYP_ACCESS_PASSWORD asks for that password (see "Access password" in the README).
// The session token it returns is kept for this browser tab only (sessionStorage) and sent with every request.
// <img> and <video> cannot send headers, so media links carry it as ?access=... instead.
const TOKEN_KEY = "fyp-access-token:" + (SERVER || location.origin);
const session = {
  get: () => { try { return sessionStorage.getItem(TOKEN_KEY); } catch (e) { return null; } },
  set: (t) => { try { sessionStorage.setItem(TOKEN_KEY, t); } catch (e) { /* this page only */ } },
  remove: () => { try { sessionStorage.removeItem(TOKEN_KEY); } catch (e) { /* nothing to remove */ } },
};
let accessToken = session.get();
let loginRequired = false;
let appReady = false; // false while the sign-in screen is showing, so timers and links do not call the API
class SignInRequired extends Error {}

// Media links from the server are relative to it (/media/..., /api/videos/1/media).
const isMediaPath = (v) => /^\/(media\/|api\/videos\/\d+\/media$)/.test(v);
function absolutize(x) {
  if (Array.isArray(x)) return x.map(absolutize);
  if (x && typeof x === "object") {
    for (const [k, v] of Object.entries(x)) {
      if ((k === "url" || k.endsWith("_url")) && typeof v === "string" && v.startsWith("/")) {
        x[k] = SERVER + v + (accessToken && isMediaPath(v) ? (v.includes("?") ? "&" : "?") + "access=" + encodeURIComponent(accessToken) : "");
      } else x[k] = absolutize(v);
    }
  }
  return x;
}

async function api(path, opts = {}) {
  if (API_MODE === "static-demo") return window.DemoBackend.handle(path, opts);
  if (accessToken) opts = { ...opts, headers: { ...(opts.headers || {}), Authorization: "Bearer " + accessToken } };
  let res;
  try { res = await fetch(API_MODE === "remote" ? SERVER + path : path, opts); }
  catch (e) {
    if (API_MODE === "remote") throw new Error(`Could not reach the analysis server at ${SERVER}. Check that it is running and was started with FYP_CORS_ORIGINS set to this site's address (see the README).`);
    throw e;
  }
  const body = res.headers.get("content-type")?.includes("json") ? await res.json() : await res.text();
  if (res.status === 401 && !path.startsWith("/api/auth/")) {
    // Missing, expired or revoked session: ask for the password again.
    accessToken = null; session.remove(); loginRequired = true;
    showSignIn("Your session has ended. Sign in again.");
    throw new SignInRequired("Sign in required.");
  }
  if (!res.ok) throw new Error(body?.detail ? (typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail)) : res.statusText);
  return absolutize(body);
}

function showSignIn(message = "") {
  appReady = false;
  stopPolling();
  document.getElementById("nav").hidden = true;
  document.getElementById("model-pill").hidden = true;
  document.getElementById("sign-out")?.remove();
  const where = API_MODE === "remote" ? `The analysis server at <code>${esc(SERVER)}</code>` : "This analysis server";
  $app.innerHTML = `<div class="panel signin">
      <h1>Sign in</h1>
      <p class="muted">${where} is protected because it holds actors' reference photos and case evidence. Enter the access password the server was started with.</p>
      <form id="signin-form">
        <label for="signin-password">Access password</label>
        <input id="signin-password" type="password" autocomplete="current-password" required autofocus>
        <div class="row tight" style="margin-top:12px"><button class="primary" type="submit">Sign in</button>
          ${API_MODE === "remote" ? `<button type="button" id="signin-disconnect">Use the static demo instead</button>` : ""}</div>
        <div id="signin-msg" class="small" role="alert">${esc(message)}</div>
      </form></div>`;
  document.getElementById("signin-disconnect")?.addEventListener("click", () => { store.remove(SERVER_KEY); location.reload(); });
  document.getElementById("signin-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const msg = document.getElementById("signin-msg");
    msg.textContent = "Checking…";
    try {
      const r = await api("/api/auth/login", { method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ password: document.getElementById("signin-password").value }) });
      if (r.token) { accessToken = r.token; session.set(r.token); }
      start();
    } catch (err) { msg.textContent = err.message; }
  });
}

function signOutButton() {
  if (!loginRequired || document.getElementById("sign-out")) return;
  const b = document.createElement("button");
  b.id = "sign-out"; b.className = "small sign-out"; b.textContent = "Sign out";
  b.addEventListener("click", () => { session.remove(); location.reload(); });
  document.querySelector(".topbar").appendChild(b);
}

function siteBanner() {
  if (!STATIC_SITE) return;
  const el = document.createElement("div");
  el.className = "site-banner";
  el.innerHTML = API_MODE === "remote"
    ? `<div><strong>Connected to the analysis server at <code>${esc(SERVER)}</code>.</strong> Videos and photos you submit go to that server only.</div>
       <div class="row tight"><button class="small" id="srv-disconnect">Disconnect</button></div>`
    : `<div><strong>Static demo.</strong> This copy runs on GitHub Pages, where the detection models cannot run, so every analysis stage shows as unavailable and no findings are produced.
         Profiles, marketplace terms, requests and reviews are fictional samples saved in this browser only.</div>
       <div class="row tight"><input id="srv-url" type="url" value="http://127.0.0.1:8000" aria-label="Analysis server address">
         <button class="small primary" id="srv-connect">Connect a local server</button><button class="small" id="srv-reset">Reset demo data</button>
         <span id="srv-msg" class="small"></span></div>`;
  document.querySelector(".topbar").after(el);
  document.getElementById("srv-disconnect")?.addEventListener("click", () => { session.remove(); store.remove(SERVER_KEY); location.reload(); });
  document.getElementById("srv-reset")?.addEventListener("click", async (e) => {
    // Two clicks instead of confirm(), which sandboxed frames refuse.
    if (!e.target.dataset.armed) { e.target.dataset.armed = "1"; e.target.textContent = "Click again to clear saved cases and requests"; return; }
    await window.DemoBackend.reset(); location.reload();
  });
  document.getElementById("srv-connect")?.addEventListener("click", async () => {
    const msg = document.getElementById("srv-msg");
    const url = document.getElementById("srv-url").value.trim().replace(/\/+$/, "");
    if (!/^https?:\/\/[^/]+$/.test(url)) { msg.textContent = "Enter an address like http://127.0.0.1:8000"; return; }
    msg.textContent = "Checking…";
    try {
      // Public on servers with a login; older servers without one answer the models route instead.
      let r = await fetch(url + "/api/auth/status");
      if (r.status === 404) { r = await fetch(url + "/api/system/models"); if (!r.ok || !(await r.json()).components) throw new Error(); }
      else if (!r.ok || !("login_required" in (await r.json()))) throw new Error();
      store.set(SERVER_KEY, url); location.reload();
    } catch (e) {
      msg.innerHTML = `Could not reach <code>${esc(url)}</code>. Start the prototype with <code>FYP_CORS_ORIGINS=${esc(location.origin)} ./prototype/run.sh</code> and allow local network access if the browser asks.`;
    }
  });
}
const postJSON = (path, data) => api(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(data) });

const LABELS = {
  identity: {
    possible_match: ["Possible match", "match"],
    uncertain: ["Uncertain match", "warn"],
    no_match: ["No match", "ok"],
    not_assessed: ["Identity not assessed", ""],
    no_faces: ["No faces found", ""],
  },
  alteration: {
    possible_alteration: ["Possible AI alteration", "match"],
    uncertain: ["Alteration uncertain", "warn"],
    no_alteration_indicated: ["No alteration indicated", "ok"],
    not_assessed: ["Alteration not assessed", ""],
  },
  job: {
    queued: ["Queued", ""], running: ["Processing", "accent"], completed: ["Completed", "ok"],
    completed_with_limitations: ["Completed with limitations", "warn"], failed: ["Failed", "match"],
  },
  review: {
    unreviewed: ["Not reviewed", ""], follow_up: ["Marked for follow-up", "warn"],
    no_action: ["No action needed", "ok"], escalated: ["Escalated", "match"],
  },
  model: {
    available: ["Available", "ok"], loading: ["Loading", "accent"], not_loaded: ["Not loaded yet", ""],
    unavailable: ["Unavailable", "match"], disabled: ["Disabled", "warn"],
  },
};
const badge = (group, key) => { const [t, c] = LABELS[group][key] || [key, ""]; return `<span class="badge ${c}">${esc(t)}</span>`; };

const REVIEW_NOTICE = `<div class="notice"><strong>Human review required.</strong> These are model outputs: a possible identity match
  and a possible AI alteration score. They can be wrong, and they do not by themselves establish that consent or a licence was violated.
  A reviewer must compare the evidence with the actor's recorded permission terms.</div>`;

function stopPolling() { if (pollTimer) { clearTimeout(pollTimer); pollTimer = null; } }
function poll(fn, ms) { stopPolling(); pollTimer = setTimeout(fn, ms); }

function lightbox(src) {
  const d = document.createElement("div");
  d.className = "lightbox"; d.innerHTML = `<img src="${esc(src)}" alt="Evidence frame">`;
  d.onclick = () => d.remove(); document.body.appendChild(d);
}
document.addEventListener("click", (e) => { const z = e.target.closest("[data-zoom]"); if (z) lightbox(z.dataset.zoom); });

// ------------------------------------------------------------------ model pill
async function refreshModelPill() {
  if (!appReady) return;
  try {
    cachedModels = await api("/api/system/models");
    const c = cachedModels.components;
    const n = Object.values(c).filter((x) => x.state === "available").length;
    const bad = Object.values(c).filter((x) => x.state === "unavailable" || x.state === "disabled").length;
    const idle = Object.values(c).filter((x) => x.state === "not_loaded" || x.state === "loading").length;
    const pill = document.getElementById("model-pill");
    pill.textContent = `Models: ${n} ready${idle ? `, ${idle} load on first use` : ""}${bad ? `, ${bad} unavailable` : ""}`;
    if (cachedModels.gpu_worker?.enabled) pill.textContent += cachedModels.gpu_worker.online ? " · GPU worker online" : " · GPU worker offline";
    if (API_MODE === "static-demo") pill.textContent = `Models: ${bad} unavailable on this static site`;
    pill.style.background = bad ? "#5a2320" : "#26304a";
    pill.onclick = () => (location.hash = "#/system");
  } catch (e) { /* server not up yet */ }
}
setInterval(refreshModelPill, 8000);

// ------------------------------------------------------------------ router
const routes = [
  [/^#\/monitor$/, viewMonitor],
  [/^#\/jobs\/(\d+)$/, viewJob],
  [/^#\/review$/, viewReview],
  [/^#\/actors$/, viewActors],
  [/^#\/actors\/(\d+)$/, viewActor],
  [/^#\/marketplace$/, viewMarketplace],
  [/^#\/system$/, viewSystem],
];
async function route() {
  if (!appReady) return;
  stopPolling();
  const h = location.hash || "#/monitor";
  document.querySelectorAll("#nav a").forEach((a) => a.classList.toggle("active", h.startsWith("#/" + a.dataset.route) || (a.dataset.route === "monitor" && h.startsWith("#/jobs"))));
  for (const [re, fn] of routes) {
    const m = h.match(re);
    if (m) {
      try { await fn(...m.slice(1)); } catch (e) { if (!(e instanceof SignInRequired)) $app.innerHTML = `<div class="notice error">${esc(e.message)}</div>`; }
      return;
    }
  }
  location.hash = "#/monitor";
}
window.addEventListener("hashchange", route);

// ------------------------------------------------------------------ monitoring
async function viewMonitor() {
  const [actors, jobs] = await Promise.all([api("/api/actors"), api("/api/jobs")]);
  $app.innerHTML = `
    <div class="page-head"><div><h1>Monitoring</h1>
      <div class="muted">Submit a permitted video, check it against consenting actors' approved reference photos, and follow its processing status.</div></div></div>
    <div class="grid two">
      <div class="panel">
        <h2>Submit a video for analysis</h2>
        <form id="submit-form">
          <label for="actor">Actor to check against</label>
          <select id="actor" name="actor">
            ${actors.map((a) => `<option value="${a.id}" ${a.matchable ? "" : ""}>${esc(a.name)}${a.matchable ? ` (${a.enrolled_reference_count} reference photos)` : a.monitoring_consent ? " (no reference photos yet)" : " (no monitoring consent)"}</option>`).join("")}
            <option value="">All consenting actors with reference photos</option>
          </select>
          <div id="actor-hint" class="small muted" style="margin-top:6px"></div>
          <label>Video</label>
          <div class="tabs" id="intake-tabs" style="margin-bottom:8px">
            <button type="button" data-intake="link" class="active">Paste a link</button>
            <button type="button" data-intake="file">Upload a file</button>
          </div>
          <div data-intake-panel="link">
            <input id="link_url" name="link_url" type="url" placeholder="https://www.youtube.com/watch?v=…  or  https://…/clip.mp4">
            <label for="fetch_mode">Download method</label>
            <select id="fetch_mode" name="fetch_mode">
              <option value="auto">Automatic: direct for video file links, yt-dlp for video pages</option>
              <option value="ytdlp">yt-dlp (YouTube, Vimeo, Instagram, TikTok, X and other platforms)</option>
              <option value="direct">Direct file link (.mp4, .webm, .mov …)</option>
            </select>
            <div id="fetch-hint" class="small muted" style="margin-top:6px">The analysis server downloads the video, then runs the same pipeline as an upload. Title, publisher and source ID are filled from the platform when you leave them empty.</div>
          </div>
          <div data-intake-panel="file" hidden>
            <input id="file" name="file" type="file" accept="video/*">
            <label for="source_url">Source link</label>
            <input id="source_url" name="source_url" type="url" placeholder="https://…">
          </div>
          <div class="row">
            <div><label for="title">Title</label><input id="title" name="title" type="text"></div>
            <div><label for="publisher">Publisher / channel</label><input id="publisher" name="publisher" type="text"></div>
          </div>
          <div class="row">
            <div><label for="source_id">Source ID</label><input id="source_id" name="source_id" type="text" placeholder="e.g. youtube:abc123"></div>
            <div><label for="discovery_query">How it was found</label><input id="discovery_query" name="discovery_query" type="text" placeholder="search query or tip"></div>
          </div>
          <label class="check"><input type="checkbox" name="permitted" required> I am permitted to download (for links) and submit this video for likeness analysis.</label>
          <div class="row tight" style="margin-top:14px"><button class="primary" type="submit">Submit for analysis</button><span id="submit-msg" class="small muted"></span></div>
        </form>
        <p class="small muted" style="margin-top:14px">A future scraper submits videos through the same queue using <code>POST /api/ingest</code>
          (see <a href="#/system">Models and intake</a>).</p>
      </div>
      <div class="panel flush">
        <div style="padding:18px 18px 8px"><h2>Analysis jobs</h2></div>
        <div id="jobs-table">${jobsTable(jobs)}</div>
      </div>
    </div>`;

  const sel = document.getElementById("actor");
  const hint = () => {
    const a = actors.find((x) => String(x.id) === sel.value);
    const el = document.getElementById("actor-hint");
    if (!a) { el.textContent = "Faces are compared with every actor who has given monitoring consent and has enrolled reference photos."; return; }
    if (!a.monitoring_consent) el.innerHTML = `This actor has not given monitoring consent, so identity matching will be skipped.`;
    else if (!a.enrolled_reference_count) el.innerHTML = `No approved reference photos are enrolled yet, so identity matching will be skipped. <a href="#/actors/${a.id}">Add reference photos</a>.`;
    else el.textContent = `${a.enrolled_reference_count} approved reference photo(s) enrolled.`;
  };
  sel.onchange = hint; hint();

  let intake = sessionStorage.getItem("fyp-intake") || "link";
  const setIntake = (mode) => {
    intake = mode; sessionStorage.setItem("fyp-intake", mode);
    document.querySelectorAll("#intake-tabs button").forEach((b) => b.classList.toggle("active", b.dataset.intake === mode));
    document.querySelectorAll("[data-intake-panel]").forEach((p) => { p.hidden = p.dataset.intakePanel !== mode; });
    document.getElementById("link_url").required = mode === "link";
    document.getElementById("file").required = mode === "file";
  };
  document.getElementById("intake-tabs").onclick = (e) => { const b = e.target.closest("button[data-intake]"); if (b) setIntake(b.dataset.intake); };
  setIntake(intake);
  if (API_MODE === "static-demo") document.getElementById("fetch-hint").textContent = "Links need the analysis server: connect one at the top of the page.";
  else api("/api/system/models").then((m) => {
    const lf = m.link_fetch, el = document.getElementById("fetch-hint");
    if (!lf || !el) return;
    if (!lf.ytdlp.available) el.innerHTML = `<strong>yt-dlp is not installed on the analysis server</strong>, so only direct file links work. Install it with <code>pip install -U yt-dlp</code>.`;
    else if (lf.js_runtime && !lf.js_runtime.available) el.innerHTML += ` <br><strong>YouTube links may fail:</strong> ${esc(lf.js_runtime.note)}`;
    if (lf.ytdlp.available && !lf.ffmpeg.available) el.innerHTML += ` <br>ffmpeg was not found on the server, so platform videos are fetched as a single-file format (often 360p on YouTube).`;
  }).catch(() => {});

  document.getElementById("submit-form").onsubmit = async (e) => {
    e.preventDefault();
    const f = e.target;
    const msg = document.getElementById("submit-msg");
    f.querySelector("button[type=submit]").disabled = true;
    try {
      let r;
      if (intake === "link") {
        msg.textContent = "Queuing download…";
        r = await postJSON("/api/videos/link", {
          url: f.link_url.value.trim(), mode: f.fetch_mode.value,
          actor_ids: f.actor.value ? [Number(f.actor.value)] : [],
          title: f.title.value, publisher: f.publisher.value, source_id: f.source_id.value,
          discovery_query: f.discovery_query.value, permitted: f.permitted.checked,
        });
      } else {
        const fd = new FormData();
        fd.append("file", f.file.files[0]);
        fd.append("actor_ids", f.actor.value);
        for (const k of ["source_url", "title", "publisher", "source_id", "discovery_query"]) fd.append(k, f[k].value);
        fd.append("permitted", f.permitted.checked ? "true" : "false");
        msg.textContent = "Uploading…";
        r = await api("/api/videos", { method: "POST", body: fd });
      }
      location.hash = `#/jobs/${r.job_id}`;
    } catch (err) { msg.textContent = err.message; f.querySelector("button[type=submit]").disabled = false; }
  };

  const refresh = async () => {
    const js = await api("/api/jobs");
    const el = document.getElementById("jobs-table");
    if (!el) return;
    el.innerHTML = jobsTable(js);
    if (js.some((j) => j.status === "queued" || j.status === "running")) poll(refresh, 2000);
  };
  if (jobs.some((j) => j.status === "queued" || j.status === "running")) poll(refresh, 2000);
}

function intakeLabel(v, long = false) {
  if (!v) return "";
  const f = v.extra?.fetch;
  const how = f ? (f.method === "ytdlp" ? `yt-dlp${f.platform ? `, ${f.platform}` : ""}` : f.method === "direct" ? "direct link" : `link, ${f.mode}`) : "";
  if (v.origin === "link") return long ? `pasted link (${how})` : `from link · ${how}`;
  if (v.origin === "adapter") return `${long ? "adapter: " : "via "}${v.adapter_name || "adapter"}${f ? ` (${how})` : ""}`;
  return long ? "manual upload" : "uploaded";
}

function fetchRows(v) {
  const f = v.extra?.fetch;
  if (!f) return "";
  const rows = [["Fetch", f.state === "done" ? `fetched ${f.fetched_at ? fmtDate(f.fetched_at) : ""}` : f.state === "failed" ? `failed: ${f.error || ""}` : "waiting to download"]];
  if (f.platform) rows.push(["Platform", f.platform]);
  if (f.upload_date) rows.push(["Published", `${f.upload_date.slice(0, 4)}-${f.upload_date.slice(4, 6)}-${f.upload_date.slice(6, 8)}`]);
  if (f.duration_sec) rows.push(["Length", `${fmt(f.duration_sec, 0)} s`]);
  if (f.view_count != null) rows.push(["Views at fetch", Number(f.view_count).toLocaleString()]);
  if (f.resolution) rows.push(["Downloaded as", `${f.resolution}${f.bytes ? `, ${(f.bytes / 1e6).toFixed(1)} MB` : ""}`]);
  if (f.ytdlp_version) rows.push(["Downloader", `yt-dlp ${f.ytdlp_version}${f.ffmpeg ? " + ffmpeg" : ""}`]);
  let html = rows.map(([k, x]) => `<dt>${esc(k)}</dt><dd>${esc(x)}</dd>`).join("");
  if (f.publisher_url) html += `<dt>Publisher page</dt><dd><a href="${esc(f.publisher_url)}" target="_blank" rel="noopener noreferrer">${esc(f.publisher_url)}</a></dd>`;
  return html;
}

function outcomeBadges(o) {
  if (!o) return "";
  const showAlt = o.identity === "possible_match" || o.identity === "uncertain" || (o.alteration && o.alteration !== "not_assessed");
  return `${badge("identity", o.identity)} ${showAlt ? badge("alteration", o.alteration) : ""}`;
}

function jobsTable(jobs) {
  if (!jobs.length) return `<div class="empty">No videos submitted yet.</div>`;
  return `<table><thead><tr><th>#</th><th>Video</th><th>Status</th><th>Findings</th><th>Review</th></tr></thead><tbody>
    ${jobs.map((j) => `<tr class="clickable" onclick="location.hash='#/jobs/${j.id}'">
      <td>${j.id}</td>
      <td><div>${esc(j.video?.title || j.video?.original_name || j.video?.source_url)}</div><div class="small muted">${esc(intakeLabel(j.video))} · ${esc(j.actors.map((a) => a.name.replace(/^Sample Actor:\s*/, "")).join(", ") || "no actors")}</div></td>
      <td>${badge("job", j.status)}${j.status === "running" ? `<div class="progress" style="margin-top:6px"><span style="width:${Math.round(j.progress * 100)}%"></span></div><div class="small muted">${esc(j.stages?.[j.stage]?.label || "")}</div>` : ""}</td>
      <td>${outcomeBadges(j.outcome)}</td>
      <td>${badge("review", j.review_status)}</td></tr>`).join("")}
    </tbody></table>`;
}

// ------------------------------------------------------------------ job / case view
async function viewJob(id) {
  const j = await api(`/api/jobs/${id}`);
  renderJob(j);
  if (j.status === "queued" || j.status === "running") {
    const tick = async () => {
      const k = await api(`/api/jobs/${id}`);
      if (location.hash !== `#/jobs/${id}`) return;
      renderJob(k);
      if (k.status === "queued" || k.status === "running") poll(tick, 1500);
    };
    poll(tick, 1500);
  }
}

function stageList(stages) {
  return `<ul class="stages">${Object.entries(stages).map(([k, s]) => `<li><span class="dot ${s.state}"></span>
    <div><div><strong>${esc(s.label)}</strong> <span class="small muted">${esc(s.state)}</span></div>
    ${s.message ? `<div class="small ${s.state === "unavailable" || s.state === "failed" ? "" : "muted"}">${esc(s.message)}</div>` : ""}</div></li>`).join("")}</ul>`;
}

function renderJob(j) {
  const r = j.result || {};
  const v = j.video || {};
  const running = j.status === "queued" || j.status === "running";
  const tracks = r.tracks || [];
  const ordered = [...tracks].sort((a, b) => rankTrack(b) - rankTrack(a) || a.start_sec - b.start_sec);
  $app.innerHTML = `
    <div class="page-head"><div>
      <div class="small"><a href="#/monitor">← Monitoring</a></div>
      <h1>Case ${j.id}: ${esc(v.title || v.original_name || v.source_url)}</h1>
      <div class="row tight">${badge("job", j.status)} ${outcomeBadges(r.outcome)} ${badge("review", j.review_status)}</div>
      ${r.runner ? `<div class="small muted" style="margin-top:4px">Analysed on: <strong>${esc(r.runner.label)}</strong>${r.runner.kind === "gpu_worker" ? " (GPU hand-off)" : ""}</div>` : ""}
      ${running && cachedModels?.gpu_worker?.enabled ? `<div class="small muted" style="margin-top:4px">${cachedModels.gpu_worker.online ? `GPU worker <strong>${esc(cachedModels.gpu_worker.name)}</strong> is online and takes new analyses.` : "GPU worker offline: this server analyses on its own CPU."}</div>` : ""}
    </div>
    ${!running ? `<button onclick="retryJob(${j.id})">Run again</button>` : ""}</div>
    ${REVIEW_NOTICE}
    ${j.status === "failed" ? `<div class="notice error"><strong>Analysis failed.</strong> ${esc(j.error)}. No findings were produced.</div>` : ""}
    ${(r.limitations || []).map((l) => `<div class="notice error"><strong>Limitation:</strong> ${esc(l)} No score was produced for this stage, and none is shown.</div>`).join("")}
    <div class="grid main-side">
      <div>
        <div class="panel">
          <h2>Findings by face track</h2>
          ${running ? `<div class="progress"><span style="width:${Math.round(j.progress * 100)}%"></span></div><p class="muted small">Processing… findings appear when the analysis finishes.</p>` : ""}
          ${!running && j.status !== "failed" ? summaryLine(r) : ""}
          ${!running && tracks.length ? `<div class="legend" style="margin:6px 0 14px">
              <span style="--c:var(--accent)">Identity similarity (ArcFace)</span><span style="--c:var(--match)">Manipulation score (GenD)</span><span style="--c:#9aa3b2">Face detection confidence (SCRFD)</span></div>` : ""}
          ${ordered.map((t) => trackCard(t, r, j)).join("")}
          ${r.stage2_video_result && r.stage2_video_result.state === "available" ? `<div class="panel" style="margin-top:14px">
            <h3>Stage-2 Skyra-RL full-scene VLM verification</h3>
            <div class="small">Verdict: <strong>${esc(r.stage2_video_result.verdict)}</strong> · p(fake) = <strong>${fmt(r.stage2_video_result.score)}</strong> · Decided by: <code>${esc(r.stage2_video_result.decided_by || "Skyra-RL")}</code></div>
            ${r.stage2_video_result.artifacts?.length ? `<div class="small" style="margin-top:6px">Artifacts: ${r.stage2_video_result.artifacts.map((a) => `<span class="badge warn">${esc(typeof a === "string" ? a : JSON.stringify(a))}</span>`).join(" ")}</div>` : ""}
            ${r.stage2_video_result.reasoning ? `<details class="small" style="margin-top:6px"><summary>Skyra-RL reasoning</summary><p>${esc(r.stage2_video_result.reasoning)}</p></details>` : ""}
          </div>` : ""}
          ${r.stage2_video_result && r.stage2_video_result.state === "failed" ? `<div class="panel" style="margin-top:14px">
            <h3>Stage-2 Skyra-RL full-scene VLM verification <span class="badge">failed</span></h3>
            <div class="small">Skyra-RL was triggered (${esc(r.stage2_video_result.triggered_by === "no_face" ? "no face detected" : "Stage-1 uncertain")}) but produced no verdict, so no Stage-2 score is shown. Stage-1 results above are unchanged.</div>
            <div class="small mono" style="margin-top:6px">${esc(r.stage2_video_result.reason || "")}</div>
          </div>` : ""}
        </div>
        ${!running && r.frames ? `<div class="panel"><h2>Sampled frames</h2>${framesStrip(r)}</div>` : ""}
      </div>
      <div>
        <div class="panel"><h2>Processing status</h2>${stageList(j.stages)}
          ${r.timings ? `<p class="small muted">Run time ${fmt(r.timings.total, 1)} s on ${r.runner ? esc(r.runner.label) : "this machine"}.</p>` : ""}</div>
        ${reviewPanel(j)}
        ${termsPanel(j)}
        <div class="panel"><h2>Video and source</h2>
          ${v.media_url ? `<video id="player" src="${esc(v.media_url)}" controls preload="metadata"></video>` : ""}
          <dl class="kv" style="margin-top:12px">
            <dt>Source link</dt><dd>${v.source_url ? `<a href="${esc(v.source_url)}" target="_blank" rel="noopener noreferrer">${esc(v.source_url)}</a>` : "–"}</dd>
            <dt>Source ID</dt><dd>${esc(v.source_id || "–")}</dd>
            <dt>Publisher</dt><dd>${esc(v.publisher || "–")}</dd>
            <dt>Found by</dt><dd>${esc(v.discovery_query || "–")}</dd>
            <dt>Intake</dt><dd>${esc(intakeLabel(v, true))}</dd>
            ${fetchRows(v)}
            <dt>File</dt><dd>${esc(v.original_name || "–")}</dd>
            ${r.video ? `<dt>Video</dt><dd>${r.video.width}×${r.video.height}, ${fmt(r.video.duration_sec, 1)} s, ${fmt(r.video.fps, 1)} fps</dd>
            <dt>Sampling</dt><dd>${r.video.sampled_frames} frames (${esc(r.video.sampling)})</dd>` : ""}
            ${v.discovered_at ? `<dt>Discovered</dt><dd>${esc(v.discovered_at)}</dd>` : ""}
            ${Object.entries(v.extra || {}).filter(([k, x]) => x !== null && x !== "" && k !== "collector_row_id" && typeof x !== "object").map(([k, x]) =>
              `<dt>${esc(k.replace(/_/g, " "))}</dt><dd>${/^https?:/.test(String(x)) ? `<a href="${esc(x)}" target="_blank" rel="noopener noreferrer">${esc(x)}</a>` : esc(x)}</dd>`).join("")}
            <dt>Submitted</dt><dd>${fmtDate(v.created_at)}</dd>
          </dl></div>
        ${r.model_status ? modelPanel(r) : ""}
      </div>
    </div>`;
}

function rankTrack(t) {
  const id = { possible_match: 3, uncertain: 2, no_match: 1 }[t.identity.status] || 0;
  const al = { possible_alteration: 3, uncertain: 2, no_alteration_indicated: 1 }[t.alteration.status] || 0;
  return id * 10 + al;
}

function summaryLine(r) {
  const t = r.tracks || [];
  if (r.faces_detected === null || r.faces_detected === undefined) return `<p class="muted">Face detection did not run, so there are no findings.</p>`;
  if (!t.length) return `<p>No faces were detected in the ${r.video?.sampled_frames ?? ""} sampled frames. This does not mean the actor is absent: faces may be small, turned away or between sampled frames.</p>`;
  const c = (s) => t.filter((x) => x.identity.status === s).length;
  const a = (s) => t.filter((x) => x.alteration.status === s).length;
  return `<p>${t.length} face track(s): <strong>${c("possible_match")}</strong> possible match, <strong>${c("uncertain")}</strong> uncertain, <strong>${c("no_match")}</strong> not matching
    ${c("not_assessed") ? `, ${c("not_assessed")} not assessed` : ""}. Of the matched or uncertain tracks, <strong>${a("possible_alteration")}</strong> show possible AI alteration,
    <strong>${a("uncertain")}</strong> are uncertain and <strong>${a("no_alteration_indicated")}</strong> show no alteration indicated.</p>`;
}

function meter(value, lo, hi, opts = {}) {
  if (value === null || value === undefined) return `<div class="meter"></div>`;
  const pct = (x) => Math.max(0, Math.min(100, ((x - lo) / (hi - lo)) * 100));
  return `<div class="meter">${opts.band ? `<div class="band" style="left:${pct(opts.band[0])}%;width:${pct(opts.band[1]) - pct(opts.band[0])}%"></div>` : ""}
    <div class="fill" style="width:${pct(value)}%;background:${opts.color || "var(--accent)"}"></div>
    ${(opts.ticks || []).map((x) => `<div class="tick" style="left:${pct(x)}%"></div>`).join("")}</div>`;
}

function trackCard(t, r, j) {
  const T = r.thresholds;
  const id = t.identity, al = t.alteration, fd = t.face_detection;
  const idSub = id.status === "not_assessed" ? "Not computed: no consenting actor with reference photos was selected, or the identity model was unavailable."
    : `vs ${esc(id.closest_actor_name || id.actor_name)} · match ≥ ${T.identity_match}, uncertain ≥ ${T.identity_uncertain_lower}`;
  const alThr = al.threshold ?? T.alteration_decision;
  const isCascadeHead = al.method === "P3_Temporal_PE" || (al.method && al.method.includes("Skyra"));
  const alBand = isCascadeHead ? 0 : T.alteration_uncertainty_margin;
  const alSub = al.score === null ? esc(al.reason || "Not computed.")
    : `${esc(al.aggregation)}${al.frame_scores ? ` of ${al.frame_scores.length} frames` : ""} · threshold ${alThr}${alBand ? ` ± ${alBand}` : ""}${al.decided_by ? ` · ${esc(al.decided_by)}` : ""}`;
  return `<div class="track">
    <div class="track-head">
      <div><strong>Face track ${t.track_id}</strong> <span class="muted small">${fmtTime(t.start_sec)} – ${fmtTime(t.end_sec)} · ${t.n_detections} detections</span></div>
      <div class="row tight">${badge("identity", id.status)} ${id.status === "possible_match" || id.status === "uncertain" ? badge("alteration", al.status) : ""}</div>
    </div>
    <div class="track-body">
      <div class="scores">
        <div class="score"><div class="label">Identity similarity · ArcFace</div>
          <div class="value">${fmt(id.similarity)}</div>
          ${meter(id.similarity, 0, 1, { ticks: [T.identity_uncertain_lower, T.identity_match] })}
          <div class="sub">${idSub}</div></div>
        <div class="score"><div class="label">Manipulation score · ${esc(al.method || "GenD")} p(fake)</div>
          <div class="value">${fmt(al.score)}</div>
          ${meter(al.score, 0, 1, { color: "var(--match)", ticks: [alThr], band: alBand ? [Math.max(0, alThr - alBand), Math.min(1, alThr + alBand)] : undefined })}
          <div class="sub">${alSub}</div></div>
        <div class="score"><div class="label">Face detection confidence · SCRFD</div>
          <div class="value">${fmt(fd.mean_confidence)}</div>
          ${meter(fd.mean_confidence, 0, 1, { color: "#9aa3b2", ticks: [T.face_detection_min_confidence] })}
          <div class="sub">mean; range ${fmt(fd.min_confidence)}–${fmt(fd.max_confidence)} · eye distance ${fd.median_inter_pupillary_px}px</div></div>
      </div>
      ${t.timeline && t.timeline.length > 1 ? timelineSvg(t, r) : ""}
      ${al.skyra_verdict ? `<div class="small" style="margin-top:8px"><strong>Stage-2 Skyra-RL:</strong> ${esc(al.skyra_verdict)} (p=${fmt(al.skyra_score)}, Stage-1=${fmt(al.stage1_score)})
        ${al.skyra_artifacts?.length ? `· Artifacts: ${al.skyra_artifacts.map((a) => `<span class="badge warn">${esc(typeof a === "string" ? a : JSON.stringify(a))}</span>`).join(" ")}` : ""}</div>` : ""}
      ${id.per_actor && id.per_actor.length > 1 ? `<details class="small"><summary>Similarity to each actor checked</summary>
        <table><tr><th>Actor</th><th>Track similarity</th><th>Frame range</th><th>References</th></tr>
        ${id.per_actor.map((p) => `<tr><td>${esc(p.actor_name)}</td><td>${fmt(p.track_similarity)}</td><td>${fmt(p.frame_similarity_min)}–${fmt(p.frame_similarity_max)}</td><td>${p.n_references}</td></tr>`).join("")}</table></details>` : ""}
      <h3 style="margin-top:14px">Evidence frames</h3>
      <div class="evidence">${(t.evidence || []).map((e) => `<div class="ev">
        <div class="imgs"><img src="${esc(e.frame_url)}" data-zoom="${esc(e.frame_url)}" alt="Frame at ${fmtTime(e.timestamp_sec)}">
          ${e.face_url ? `<img class="face" src="${esc(e.face_url)}" data-zoom="${esc(e.face_url)}" alt="Face crop">` : ""}</div>
        <div class="meta">
          <div><span><a href="javascript:seek(${e.timestamp_sec})">${fmtTime(e.timestamp_sec)}</a></span><span class="muted">${esc(e.why)}</span></div>
          <div><span class="muted">Detection</span><span>${fmt(e.det_conf)}</span></div>
          <div><span class="muted">Identity similarity</span><span>${fmt(e.similarity)}</span></div>
          <div><span class="muted">Manipulation score</span><span>${fmt(e.manipulation_score)}</span></div>
          ${e.gend_crop_url ? `<div><span class="muted">GenD input crop</span><a href="javascript:void(0)" data-zoom="${esc(e.gend_crop_url)}">view</a></div>` : ""}
        </div></div>`).join("")}</div>
    </div></div>`;
}

function timelineSvg(t, r) {
  const dur = Math.max(r.video?.duration_sec || 1, 0.1);
  const W = 800, H = 110, P = 22;
  const x = (s) => P + (s / dur) * (W - 2 * P);
  const y = (v) => H - P - v * (H - 2 * P);
  const line = (key, color, dash = "") => {
    const pts = t.timeline.filter((p) => p[key] !== null && p[key] !== undefined);
    if (!pts.length) return "";
    return `<polyline fill="none" stroke="${color}" stroke-width="2" ${dash ? `stroke-dasharray="${dash}"` : ""} points="${pts.map((p) => `${x(p.timestamp_sec)},${y(Math.max(0, p[key]))}`).join(" ")}"/>
      ${pts.map((p) => `<circle cx="${x(p.timestamp_sec)}" cy="${y(Math.max(0, p[key]))}" r="3" fill="${color}"><title>${fmtTime(p.timestamp_sec)}: ${fmt(p[key])}</title></circle>`).join("")}`;
  };
  return `<svg class="timeline" viewBox="0 0 ${W} ${H}" preserveAspectRatio="none" role="img" aria-label="Scores over time for track ${t.track_id}">
    <line x1="${P}" x2="${W - P}" y1="${y(0)}" y2="${y(0)}" stroke="#d5d9e0"/><line x1="${P}" x2="${W - P}" y1="${y(1)}" y2="${y(1)}" stroke="#eef0f3"/>
    <line x1="${P}" x2="${W - P}" y1="${y(r.thresholds.identity_match)}" y2="${y(r.thresholds.identity_match)}" stroke="#2b59c3" stroke-dasharray="3 4" opacity=".4"/>
    <line x1="${P}" x2="${W - P}" y1="${y(r.thresholds.alteration_decision)}" y2="${y(r.thresholds.alteration_decision)}" stroke="#b3261e" stroke-dasharray="3 4" opacity=".4"/>
    <rect x="${x(t.start_sec)}" y="${P - 8}" width="${Math.max(2, x(t.end_sec) - x(t.start_sec))}" height="4" fill="#9aa3b2" rx="2"/>
    ${line("det_conf", "#9aa3b2", "2 3")}${line("similarity", "#2b59c3")}${line("manipulation_score", "#b3261e")}
    <text x="${P}" y="${H - 4}" font-size="11" fill="#5f6877">0:00</text><text x="${W - P}" y="${H - 4}" font-size="11" fill="#5f6877" text-anchor="end">${fmtTime(dur)}</text>
  </svg>`;
}

function framesStrip(r) {
  return `<div class="small muted" style="margin-bottom:6px">Faces found per sampled frame (each bar is one sampled frame).</div>
    <div style="display:flex;gap:2px;align-items:flex-end;height:44px">${r.frames.map((f) => `<div title="${fmtTime(f.timestamp_sec)}: ${f.faces} face(s)"
      style="flex:1;background:${f.faces ? "var(--accent)" : "#e2e5ea"};height:${f.faces ? Math.min(100, 30 + f.faces * 20) : 12}%;border-radius:2px;cursor:pointer" onclick="seek(${f.timestamp_sec})"></div>`).join("")}</div>`;
}

window.seek = (s) => { const p = document.getElementById("player"); if (p) { p.currentTime = s; p.scrollIntoView({ behavior: "smooth", block: "center" }); p.play?.(); } };
window.retryJob = async (id) => { const r = await api(`/api/jobs/${id}/retry`, { method: "POST" }); location.hash = `#/jobs/${r.job_id}`; };

function reviewPanel(j) {
  return `<div class="panel"><h2>Reviewer decision</h2>
    <div class="tabs" id="review-tabs">
      ${["follow_up", "no_action", "escalated", "unreviewed"].map((s) => `<button class="${j.review_status === s ? "active" : ""}" data-s="${s}">${LABELS.review[s][0]}</button>`).join("")}
    </div>
    <input id="reviewer" type="text" placeholder="Reviewer name" value="${esc(store.get("reviewer") || "")}">
    <textarea id="review-note" placeholder="Note: what you checked and why" style="margin-top:8px"></textarea>
    <button class="primary" style="margin-top:8px" onclick="saveReview(${j.id})">Save decision</button>
    <span id="review-msg" class="small muted"></span>
    ${j.review_events.length ? `<h3 style="margin-top:16px">History</h3>${j.review_events.map((e) => `<div class="small" style="padding:6px 0;border-bottom:1px dashed var(--line)">
      ${badge("review", e.review_status)} <span class="muted">${esc(e.reviewer || "unnamed")} · ${fmtDate(e.created_at)}</span>${e.note ? `<div>${esc(e.note)}</div>` : ""}</div>`).join("")}` : ""}
  </div>`;
}
document.addEventListener("click", (e) => {
  const b = e.target.closest("#review-tabs button");
  if (b) { document.querySelectorAll("#review-tabs button").forEach((x) => x.classList.toggle("active", x === b)); }
});
window.saveReview = async (id) => {
  const active = document.querySelector("#review-tabs button.active");
  if (!active) { document.getElementById("review-msg").textContent = "Choose a decision first."; return; }
  const reviewer = document.getElementById("reviewer").value;
  store.set("reviewer", reviewer);
  const j = await postJSON(`/api/jobs/${id}/review`, { review_status: active.dataset.s, reviewer, note: document.getElementById("review-note").value });
  renderJob(j);
};

function licenceBlock(l) {
  return `<div class="terms"><h4>${esc(l.title)} ${l.kind === "agreement" ? `<span class="badge accent">${esc(l.status)}</span>` : `<span class="badge">offer</span>`}</h4>
    <dl class="kv small">
      ${l.licensee ? `<dt>Licensee</dt><dd>${esc(l.licensee)}</dd>` : ""}
      <dt>Permitted uses</dt><dd>${esc(l.permitted_uses || "–")}</dd>
      <dt>Channels</dt><dd>${esc(l.channels || "–")}</dd>
      <dt>Territories</dt><dd>${esc(l.territories || "–")}</dd>
      <dt>Term</dt><dd>${esc(l.start_date || "open")} to ${esc(l.end_date || "open")}</dd>
      <dt>Max uses</dt><dd>${l.max_uses ?? "–"}</dd>
      <dt>AI alteration</dt><dd>${l.ai_alteration_allowed ? "Allowed within these terms" : "Not allowed"}</dd>
      <dt>Voice cloning</dt><dd>${l.voice_cloning_allowed ? "Allowed" : "Not allowed"}</dd>
      <dt>Prohibited</dt><dd>${esc(l.prohibited_uses || "–")}</dd>
      <dt>Fee</dt><dd>${esc(l.fee || "–")}</dd>
    </dl></div>`;
}

function termsPanel(j) {
  const p = j.permission_terms || [];
  return `<div class="panel"><h2>Recorded permission terms</h2>
    ${!p.length ? `<p class="small muted">Shown here when a face possibly matches an actor.</p>` : p.map((x) => `
      <h3><a href="#/actors/${x.actor.id}">${esc(x.actor.name)}</a></h3>
      <p class="small">Monitoring consent: ${x.actor.monitoring_consent ? `<span class="badge ok">given</span> <span class="muted">recorded ${fmtDate(x.actor.consent_recorded_at)}</span>` : `<span class="badge">not given</span>`}</p>
      ${x.licences.length ? x.licences.map(licenceBlock).join("") : `<p class="small muted">No licence offers or agreements recorded.</p>`}`).join("")}
    <p class="small muted">Compare the publisher, channel and dates of this video with any active agreement before deciding.</p></div>`;
}

function modelPanel(r) {
  return `<div class="panel"><h2>Models used</h2>
    ${Object.values(r.model_status).map((m) => `<div style="margin-bottom:12px"><div class="row tight"><strong>${esc(m.stage)}</strong> ${badge("model", m.state)}</div>
      <div class="small">${esc(m.model)}</div>${m.reason ? `<div class="small" style="color:var(--match)">${esc(m.reason)}</div>` : ""}
      ${m.details?.checkpoint?.path ? `<div class="small muted mono">${esc(m.details.checkpoint.path)}${m.details.checkpoint.size_mb ? ` (${m.details.checkpoint.size_mb} MB)` : ""}</div>` : ""}
      ${m.details?.weights_check ? `<div class="small muted">Weights check: ${m.details.weights_check.model_tensors} tensors, ${m.details.weights_check.missing_from_checkpoint} missing</div>` : ""}</div>`).join("")}
    <details class="small"><summary>Thresholds (from repository configs)</summary><dl class="kv">${Object.entries(r.threshold_sources || {}).map(([k, src]) => `<dt>${esc(k)}</dt><dd>${esc(r.thresholds[k])} <span class="muted">${esc(src)}</span></dd>`).join("")}</dl>
      <p class="muted">These are configured operating points, not calibrated accuracy figures.</p></details></div>`;
}

// ------------------------------------------------------------------ review queue
async function viewReview() {
  const jobs = await api("/api/jobs");
  const done = jobs.filter((j) => j.status !== "queued" && j.status !== "running");
  const groups = [
    ["Needs review: possible match", (j) => j.review_status === "unreviewed" && ["possible_match", "uncertain"].includes(j.outcome?.identity)],
    ["Marked for follow-up", (j) => j.review_status === "follow_up"],
    ["Escalated", (j) => j.review_status === "escalated"],
    ["Other unreviewed", (j) => j.review_status === "unreviewed" && !["possible_match", "uncertain"].includes(j.outcome?.identity)],
    ["No action needed", (j) => j.review_status === "no_action"],
  ];
  $app.innerHTML = `<div class="page-head"><div><h1>Case review</h1><div class="muted">Completed analyses grouped by review state. Open a case to see evidence and the actor's recorded permission terms.</div></div></div>
    ${REVIEW_NOTICE}
    ${groups.map(([title, f]) => { const g = done.filter(f); return `<div class="panel flush" style="margin-bottom:16px"><div style="padding:14px 18px 4px"><h2>${title} <span class="muted">(${g.length})</span></h2></div>${g.length ? jobsTable(g) : `<div class="empty small">None</div>`}</div>`; }).join("")}`;
}

// ------------------------------------------------------------------ actors
function actorCard(a, extra = "") {
  return `<div class="panel actor-card">
    <div class="head"><div class="avatar">${esc(initials(a.name))}</div>
      <div><a href="#/actors/${a.id}"><strong>${esc(a.name)}</strong></a><div class="small muted">${esc(a.headline || "")}</div>
      <div class="small muted">${esc(a.location || "")}</div></div></div>
    <div class="row tight">
      ${a.monitoring_consent ? `<span class="badge ok">Monitoring consent</span>` : `<span class="badge">No monitoring consent</span>`}
      <span class="badge ${a.enrolled_reference_count ? "accent" : ""}">${a.enrolled_reference_count} reference photo(s)</span>
      ${a.is_sample ? `<span class="badge warn">Sample profile</span>` : ""}
    </div>${extra}</div>`;
}

async function viewActors() {
  const actors = await api("/api/actors");
  $app.innerHTML = `<div class="page-head"><div><h1>Actors</h1><div class="muted">Profiles, approved reference photos and monitoring consent.</div></div>
      <button class="primary" onclick="document.getElementById('new-actor').hidden=false">Add actor</button></div>
    <div class="panel" id="new-actor" hidden style="margin-bottom:16px"><h2>New actor profile</h2>
      <form id="actor-form"><div class="row"><div><label>Name</label><input name="name" type="text" required></div><div><label>Headline</label><input name="headline" type="text"></div></div>
      <div class="row"><div><label>Location</label><input name="location" type="text"></div><div><label>Languages</label><input name="languages" type="text"></div><div><label>Day rate</label><input name="day_rate" type="text"></div></div>
      <label>Skills</label><input name="skills" type="text"><label>Bio</label><textarea name="bio"></textarea>
      <label class="check"><input type="checkbox" name="monitoring_consent"> The actor consents to their approved reference photos being used to monitor videos for their likeness.</label>
      <button class="primary" style="margin-top:10px">Create profile</button></form></div>
    <div class="grid cards">${actors.map((a) => actorCard(a)).join("")}</div>`;
  document.getElementById("actor-form").onsubmit = async (e) => {
    e.preventDefault(); const f = e.target;
    const data = Object.fromEntries(["name", "headline", "location", "languages", "day_rate", "skills", "bio"].map((k) => [k, f[k].value]));
    data.monitoring_consent = f.monitoring_consent.checked;
    const a = await postJSON("/api/actors", data); location.hash = `#/actors/${a.id}`;
  };
}

async function viewActor(id) {
  const a = await api(`/api/actors/${id}`);
  const offers = a.licences.filter((l) => l.kind === "offer"), agreements = a.licences.filter((l) => l.kind === "agreement");
  $app.innerHTML = `
    <div class="page-head"><div><div class="small"><a href="#/actors">← Actors</a></div>
      <div class="row tight" style="gap:14px"><div class="avatar">${esc(initials(a.name))}</div>
      <div><h1>${esc(a.name)}</h1><div class="muted">${esc(a.headline || "")} · ${esc(a.location || "")}</div></div></div></div>
      <div class="row tight"><a class="btn" href="#/marketplace">Marketplace</a></div></div>
    ${a.is_sample ? `<div class="notice info">This is a fictional sample profile for demonstrating the interface. Add a real, consenting actor for actual monitoring.</div>` : ""}
    <div class="grid main-side">
      <div>
        <div class="panel"><h2>Approved reference photos</h2>
          <p class="small muted">Used only for identity matching, and only while monitoring consent is given. Each photo must show one face.
            Enrolment runs SCRFD and ArcFace and stores a 512-d embedding; the repository config recommends ${cachedModels?.thresholds?.min_reference_images ?? 3}–${cachedModels?.thresholds?.max_reference_images ?? 10} photos.</p>
          <div class="refs">${a.references.map((r) => `<div class="ref"><img src="${esc(r.url)}" alt="Reference photo" data-zoom="${esc(r.url)}">
            <div class="meta">${r.status === "enrolled" ? `<span class="badge ok">Enrolled</span>` : r.status === "pending_model" ? `<span class="badge warn">Waiting for model</span>` : `<span class="badge match">Rejected</span>`}
            ${r.face_confidence ? `<div class="muted">face ${fmt(r.face_confidence)}</div>` : ""}${r.note ? `<div class="muted">${esc(r.note)}</div>` : ""}
            <a href="javascript:deleteRef(${a.id},${r.id})" class="small">Remove</a></div></div>`).join("") || `<div class="muted small">No reference photos yet.</div>`}</div>
          ${a.references.some((r) => r.status === "pending_model") ? `<button class="small" style="margin-top:8px" onclick="reprocess(${a.id})">Retry enrolment</button>` : ""}
          <form id="ref-form" style="margin-top:14px">
            <label>Add photos</label><input type="file" name="files" accept="image/*" multiple required>
            <input type="text" name="approved_by" placeholder="Approved by (actor or representative)" style="margin-top:8px">
            <label class="check"><input type="checkbox" name="approved" required> The actor has approved these photos as references for likeness monitoring.</label>
            <button class="primary" style="margin-top:8px">Upload and enrol</button> <span id="ref-msg" class="small muted"></span>
          </form></div>
        <div class="panel"><h2>AI likeness licence offers</h2>
          ${offers.map(licenceBlock).join("") || `<p class="muted small">No offers listed.</p>`}
          <h2 style="margin-top:18px">Agreed licences</h2>
          ${agreements.map(licenceBlock).join("") || `<p class="muted small">No agreements recorded.</p>`}
          <details style="margin-top:10px"><summary>Add offer or agreement</summary>${licenceForm()}</details></div>
        <div class="panel"><h2>Monitoring cases</h2>${a.jobs.length ? jobsTable(a.jobs) : `<p class="muted small">No videos checked against this actor yet.</p>`}</div>
      </div>
      <div>
        <div class="panel"><h2>Monitoring consent</h2>
          <p>${a.monitoring_consent ? `<span class="badge ok">Given</span> <span class="small muted">recorded ${fmtDate(a.consent_recorded_at)}</span>` : `<span class="badge">Not given</span>`}</p>
          <button onclick="setConsent(${a.id}, ${a.monitoring_consent ? "false" : "true"})">${a.monitoring_consent ? "Record withdrawal of consent" : "Record consent"}</button>
          <p class="small muted">Without consent this actor's references are not used for matching.</p></div>
        <div class="panel"><h2>Profile</h2><dl class="kv">
          <dt>Languages</dt><dd>${esc(a.languages || "–")}</dd><dt>Skills</dt><dd>${esc(a.skills || "–")}</dd>
          <dt>Day rate</dt><dd>${esc(a.day_rate || "–")}</dd><dt>Availability</dt><dd>${esc(a.availability || "–")}</dd>
          <dt>Bookings</dt><dd>${a.listed_for_bookings ? "Listed" : "Not listed"}</dd></dl>
          <p class="small">${esc(a.bio || "")}</p></div>
        <div class="panel" id="request"><h2>Request this actor</h2>${requestForm()}</div>
        <div class="panel"><h2>Requests received</h2>${a.requests.map((r) => `<div class="terms small">
          <div class="row tight"><strong>${esc(r.production)}</strong> <span class="badge ${r.status === "accepted" ? "ok" : r.status === "declined" ? "match" : ""}">${esc(r.status.replace("_", " "))}</span></div>
          <div class="muted">${r.request_type === "booking" ? "Production booking" : "AI likeness licence"} · ${esc(r.producer)} · ${esc(r.dates || "")}</div>
          <div>${esc(r.role_or_use || "")}</div>${r.message ? `<div class="muted">${esc(r.message)}</div>` : ""}
          ${r.status === "submitted" ? `<div class="row tight" style="margin-top:6px"><button class="small" onclick="setReq(${r.id},'accepted')">Accept</button><button class="small" onclick="setReq(${r.id},'changes_requested')">Request changes</button><button class="small" onclick="setReq(${r.id},'declined')">Decline</button></div>` : ""}
          </div>`).join("") || `<p class="muted small">None yet.</p>`}</div>
      </div>
    </div>`;

  document.getElementById("ref-form").onsubmit = async (e) => {
    e.preventDefault(); const f = e.target, fd = new FormData();
    for (const file of f.files.files) fd.append("files", file);
    fd.append("approved", f.approved.checked ? "true" : "false"); fd.append("approved_by", f.approved_by.value);
    document.getElementById("ref-msg").textContent = "Detecting faces and computing embeddings…";
    try { await api(`/api/actors/${id}/references`, { method: "POST", body: fd }); viewActor(id); }
    catch (err) { document.getElementById("ref-msg").textContent = err.message; }
  };
  document.getElementById("lic-form").onsubmit = async (e) => {
    e.preventDefault(); const f = e.target;
    const data = Object.fromEntries(["kind", "status", "licensee", "title", "permitted_uses", "channels", "territories", "start_date", "end_date", "prohibited_uses", "fee"].map((k) => [k, f[k].value || null]));
    data.max_uses = f.max_uses.value ? Number(f.max_uses.value) : null;
    data.ai_alteration_allowed = f.ai_alteration_allowed.checked; data.voice_cloning_allowed = f.voice_cloning_allowed.checked;
    await postJSON(`/api/actors/${id}/licences`, data); viewActor(id);
  };
  document.getElementById("req-form").onsubmit = async (e) => {
    e.preventDefault(); const f = e.target;
    const data = Object.fromEntries(["request_type", "producer", "production", "role_or_use", "dates", "message"].map((k) => [k, f[k].value]));
    await postJSON(`/api/actors/${id}/requests`, data); viewActor(id);
  };
}

function licenceForm() {
  return `<form id="lic-form">
    <div class="row"><div><label>Type</label><select name="kind"><option value="offer">Offer (actor's listed terms)</option><option value="agreement">Agreement (with a licensee)</option></select></div>
      <div><label>Status</label><select name="status"><option>listed</option><option>proposed</option><option>active</option><option>expired</option><option>cancelled</option></select></div></div>
    <label>Title</label><input name="title" type="text" required>
    <label>Licensee (for agreements)</label><input name="licensee" type="text">
    <label>Permitted uses</label><input name="permitted_uses" type="text">
    <div class="row"><div><label>Channels</label><input name="channels" type="text"></div><div><label>Territories</label><input name="territories" type="text"></div></div>
    <div class="row"><div><label>Start</label><input name="start_date" type="date"></div><div><label>End</label><input name="end_date" type="date"></div><div><label>Max uses</label><input name="max_uses" type="number" min="0"></div></div>
    <label>Prohibited uses</label><input name="prohibited_uses" type="text"><label>Fee</label><input name="fee" type="text">
    <label class="check"><input type="checkbox" name="ai_alteration_allowed"> AI-altered likeness allowed within these terms</label>
    <label class="check"><input type="checkbox" name="voice_cloning_allowed"> Voice cloning allowed</label>
    <button class="primary" style="margin-top:8px">Save terms</button></form>`;
}

function requestForm() {
  return `<form id="req-form">
    <label>Request type</label><select name="request_type"><option value="booking">Production booking</option><option value="likeness_licence">AI likeness licence</option></select>
    <label>Producer / company</label><input name="producer" type="text" required>
    <label>Production</label><input name="production" type="text" required>
    <label>Role or intended use</label><input name="role_or_use" type="text">
    <label>Dates</label><input name="dates" type="text" placeholder="e.g. 3–7 March 2027">
    <label>Message</label><textarea name="message"></textarea>
    <button class="primary" style="margin-top:8px">Send request</button>
    <p class="small muted">Prototype: requests are stored locally; nothing is sent to anyone.</p></form>`;
}

window.deleteRef = async (aid, rid) => { if (confirm("Remove this reference photo?")) { await api(`/api/actors/${aid}/references/${rid}`, { method: "DELETE" }); viewActor(aid); } };
window.reprocess = async (aid) => { await api(`/api/actors/${aid}/references/reprocess`, { method: "POST" }); viewActor(aid); };
window.setConsent = async (aid, v) => { await postJSON(`/api/actors/${aid}/consent`, { monitoring_consent: v }); viewActor(aid); };
window.setReq = async (rid, s) => { const a = await postJSON(`/api/requests/${rid}/status`, { status: s }); viewActor(a.id); };

// ------------------------------------------------------------------ marketplace
async function viewMarketplace() {
  const actors = (await api("/api/actors")).filter((a) => a.listed_for_bookings);
  const full = await Promise.all(actors.map((a) => api(`/api/actors/${a.id}`)));
  const render = (q, ai) => {
    const list = full.filter((a) => (!q || `${a.name} ${a.skills} ${a.location} ${a.languages}`.toLowerCase().includes(q.toLowerCase()))
      && (!ai || a.licences.some((l) => l.kind === "offer" && l.ai_alteration_allowed)));
    document.getElementById("market").innerHTML = list.map((a) => {
      const offer = a.licences.filter((l) => l.kind === "offer");
      return actorCard(a, `
        <dl class="kv small"><dt>Skills</dt><dd>${esc(a.skills || "–")}</dd><dt>Languages</dt><dd>${esc(a.languages || "–")}</dd>
        <dt>Day rate</dt><dd>${esc(a.day_rate || "–")}</dd><dt>Availability</dt><dd>${esc(a.availability || "–")}</dd>
        <dt>AI likeness</dt><dd>${offer.length ? offer.map((o) => `${esc(o.title)}${o.ai_alteration_allowed ? "" : " (no AI use)"}`).join("; ") : "No offer listed"}</dd></dl>
        <div class="row tight"><a class="btn primary" href="#/actors/${a.id}" onclick="setTimeout(()=>document.getElementById('request')?.scrollIntoView(),300)">Request booking or licence</a></div>`);
    }).join("") || `<div class="empty">No actors match.</div>`;
  };
  $app.innerHTML = `<div class="page-head"><div><h1>Marketplace</h1>
      <div class="muted">Actors list profiles for production bookings and may offer AI likeness licences on specific terms.</div></div></div>
    <div class="notice info">Prototype: the detection repository has no marketplace backend, so requests and terms are stored in this app's local database only. Nothing is sent or charged.</div>
    <div class="panel" style="margin-bottom:16px"><div class="row"><input id="mq" type="text" placeholder="Search by name, skill, language or city">
      <label class="check" style="flex:0 0 auto;margin:0"><input id="mai" type="checkbox"> Offers AI likeness licence</label></div></div>
    <div class="grid cards" id="market"></div>`;
  const q = document.getElementById("mq"), ai = document.getElementById("mai");
  q.oninput = ai.onchange = () => render(q.value, ai.checked); render("", false);
}

// ------------------------------------------------------------------ system / models
async function viewSystem() {
  const m = await api("/api/system/models");
  cachedModels = m;
  $app.innerHTML = `<div class="page-head"><div><h1>Models and intake</h1><div class="muted">Which parts of the detection pipeline run on this server${m.gpu_worker?.enabled ? " and on the GPU worker" : ""}, and how a scraper can submit videos.</div></div></div>
    <div class="grid two">
      <div>${Object.values(m.components).map((c) => `<div class="panel"><div class="row tight"><h2 style="margin:0">${esc(c.stage)}</h2> ${badge("model", c.state)}</div>
        <p class="small">${esc(c.model)}</p>
        ${c.reason ? `<div class="notice error small">${esc(c.reason)}</div>` : ""}
        ${c.details && Object.keys(c.details).length ? `<details class="small"><summary>Details</summary><pre class="mono" style="white-space:pre-wrap">${esc(JSON.stringify(c.details, null, 2))}</pre></details>` : ""}
        <div class="small muted">Needs: ${c.requirements.map(esc).join("; ")}</div>
        <div class="row tight" style="margin-top:10px">${c.state === "not_loaded" ? `<button class="small" onclick="loadModel('${c.key}')">Load now</button>` : ""}
          ${c.state === "unavailable" ? `<button class="small" onclick="loadModel('${c.key}', true)">Retry</button>` : ""}</div></div>`).join("")}</div>
      <div>
        ${m.gpu_worker?.enabled ? gpuWorkerPanel(m.gpu_worker) : ""}
        <div class="panel"><h2>Thresholds in use</h2><dl class="kv small">${Object.entries(m.threshold_sources).map(([k, s]) => `<dt>${esc(k)}</dt><dd>${esc(m.thresholds[k])}<div class="muted">${esc(s)}</div></dd>`).join("")}</dl>
          <p class="small muted">Read from the repository's configs. They are configured operating points, not calibrated accuracy figures.</p></div>
        ${m.link_fetch ? `<div class="panel"><h2>Paste-a-link downloads</h2>
          <dl class="kv small">
            <dt>yt-dlp</dt><dd>${m.link_fetch.ytdlp.available ? `<span class="badge ok">installed</span> ${esc(m.link_fetch.ytdlp.version)}` : `<span class="badge">not installed</span> <span class="muted">${esc(m.link_fetch.ytdlp.reason || "")}</span>`}</dd>
            <dt>ffmpeg</dt><dd>${m.link_fetch.ffmpeg.available ? `<span class="badge ok">found</span> <code>${esc(m.link_fetch.ffmpeg.path)}</code>` : `<span class="badge warn">not found</span> <span class="muted">${esc(m.link_fetch.ffmpeg.note || "")}</span>`}</dd>
            ${m.link_fetch.js_runtime ? `<dt>JS runtime</dt><dd>${m.link_fetch.js_runtime.available ? `<span class="badge ok">${esc(m.link_fetch.js_runtime.runtimes.join(", "))}</span>` : `<span class="badge warn">missing</span>`} <span class="muted">${esc(m.link_fetch.js_runtime.note || "Needed by yt-dlp for YouTube.")}</span></dd>` : ""}
            <dt>Limits</dt><dd>${esc(m.link_fetch.max_mb)} MB, ${esc(m.link_fetch.max_duration_sec)} s (<code>FYP_MAX_UPLOAD_MB</code>, <code>FYP_LINK_MAX_DURATION_SEC</code>)</dd>
          </dl>
          <p class="small muted">Direct file links are downloaded as is; links to video pages go through yt-dlp. Only fetch videos you are permitted to process.</p></div>` : ""}
        <div class="panel"><h2>Scraper intake</h2>
          <p class="small">A discovery adapter downloads a permitted video into an allowed folder and submits it to the same queue:</p>
          <pre class="mono small" style="background:#f5f6f8;padding:10px;border-radius:8px;white-space:pre-wrap">POST /api/ingest
{
  "media_path": "${esc(m.ingest_roots[0])}/clip.mp4",
  "source_url": "https://…",
  "source_id": "platform:id",
  "title": "…",
  "publisher": "…",
  "discovery_query": "…",
  "adapter_name": "my-scraper",
  "actor_ids": []
}</pre>
          <p class="small">Or hand over a link and let the server download it: replace <code>media_path</code> with <code>"media_url": "https://…"</code> and optionally <code>"fetch_mode": "auto" | "ytdlp" | "direct"</code>.</p>
          <p class="small muted">Allowed folders: ${m.ingest_roots.map((r) => `<code>${esc(r)}</code>`).join(", ")} (set <code>FYP_INGEST_ROOTS</code>). Full details in <code>prototype/docs/SCRAPER_ADAPTER.md</code>.</p></div>
      </div></div>`;
  if (Object.values(m.components).some((c) => c.state === "loading")) poll(viewSystem, 2000);
}
function gpuWorkerPanel(w) {
  const models = w.models ? Object.values(w.models) : [];
  return `<div class="panel"><div class="row tight"><h2 style="margin:0">GPU worker</h2> ${w.online ? `<span class="badge ok">online</span>` : `<span class="badge">offline</span>`}</div>
    <p class="small">${w.online
      ? `<strong>${esc(w.name)}</strong> was seen ${esc(w.seconds_since_seen)} s ago. New analyses wait for it and run on its GPU.`
      : `No GPU worker has been seen in the last ${esc(w.online_window_sec)} s${w.name ? ` (last: <strong>${esc(w.name)}</strong>, ${esc(w.seconds_since_seen)} s ago)` : ""}. New analyses run on this server's CPU with the models listed on the left.`}</p>
    ${models.length ? `<dl class="kv small">${models.map((c) => `<dt>${esc(c.stage)}</dt><dd>${badge("model", c.state)}${c.reason ? ` <span class="muted">${esc(c.reason)}</span>` : ""}</dd>`).join("")}</dl>
      <p class="small muted">Model status as reported by the worker${w.online ? "" : " when it was last connected"}.</p>` : ""}
  </div>`;
}
window.loadModel = async (k, retry = false) => { await api(`/api/system/models/${k}/load${retry ? "?retry=true" : ""}`, { method: "POST" }); setTimeout(viewSystem, 500); };

// Ask for the password first when the server has one; otherwise start as before.
async function start() {
  if (API_MODE !== "static-demo") {
    try {
      const st = await api("/api/auth/status");
      loginRequired = !!st.login_required;
      if (st.login_required && !st.signed_in) { accessToken = null; session.remove(); showSignIn(); return; }
    } catch (e) {
      if (e instanceof SignInRequired) return;
      // Older server without /api/auth/status: no login there, carry on.
    }
  }
  document.getElementById("nav").hidden = false;
  document.getElementById("model-pill").hidden = false;
  appReady = true;
  signOutButton();
  refreshModelPill();
  route();
}

siteBanner();
start();
