// Step 5 "Run in sim": start the run, show the live MuJoCo view (MJPEG), the step log (SSE), then the report.
// Vanilla ES module. app.js mounts it:  const ctl = mountRunStep(rootEl, { sessionId, speak, steps });
// The server owns the sim; this file only shows what /api/events and /stream send.

const ICONS = {
  ok: '<svg viewBox="0 0 20 20" aria-hidden="true"><circle cx="10" cy="10" r="8.5" fill="currentColor"/><path d="m6 10.2 2.6 2.6L14 7.4" fill="none" stroke="#fff" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/></svg>',
  retry: '<svg viewBox="0 0 20 20" aria-hidden="true"><path d="M10 1.8 19 17.5H1z" fill="currentColor"/><path d="M10 7.2v4.6" stroke="#fff" stroke-width="2.2" stroke-linecap="round"/><circle cx="10" cy="14.6" r="1.3" fill="#fff"/></svg>',
  failed: '<svg viewBox="0 0 20 20" aria-hidden="true"><path d="M6.3 1.5h7.4l4.8 4.8v7.4l-4.8 4.8H6.3l-4.8-4.8V6.3z" fill="currentColor"/><path d="M10 5.6v5.4" stroke="#fff" stroke-width="2.2" stroke-linecap="round"/><circle cx="10" cy="14" r="1.3" fill="#fff"/></svg>',
  waiting: '<svg viewBox="0 0 20 20" aria-hidden="true"><circle cx="10" cy="10" r="7.5" fill="none" stroke="currentColor" stroke-width="2.2"/><path d="M6.5 10h7" stroke="currentColor" stroke-width="2.2" stroke-linecap="round"/></svg>',
  download: '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M12 4v11m0 0-4.5-4.5M12 15l4.5-4.5M5 19h14" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/></svg>',
};
const STATUS = {
  waiting: { cls: "lv-leave", text: "Waiting", icon: ICONS.waiting },
  running: { cls: "st-running", text: "Running", icon: '<span class="spinner" aria-hidden="true"></span>' },
  ok: { cls: "lv-low", text: "Done", icon: ICONS.ok },
  retry: { cls: "lv-medium", text: "Retrying", icon: ICONS.retry },
  failed: { cls: "lv-high", text: "Failed", icon: ICONS.failed },
};
const PILL = { building: "Starting", running: "Live", done: "Finished", error: "Stopped" };

function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v === null || v === undefined || v === false) continue;
    if (k === "class") node.className = v;
    else if (k === "html") node.innerHTML = v;
    else if (k.startsWith("on")) node.addEventListener(k.slice(2), v);
    else node.setAttribute(k, v === true ? "" : v);
  }
  for (const c of children.flat()) if (c !== null && c !== undefined && c !== false) node.append(c);
  return node;
}
const cap = (s) => (s ? s.charAt(0).toUpperCase() + s.slice(1) : s);
const arrow = (s) => String(s || "").replace(/\s*->\s*/g, " → ");
const spoken = (s) => String(s || "").replace(/\s*->\s*/g, " to the ");
const nameOf = (x) => (x && typeof x === "object" ? x.name || x.pick || `object ${x.object_id ?? x.id}` : String(x));
const plural = (n, one, many = `${one}s`) => `${n} ${n === 1 ? one : many}`;
// For speech: drop coordinates like "at (-0.01, 0.22)" and a trailing period.
const quiet = (s) => String(s || "").replace(/\s*(at\s+)?\(\s*-?[\d.]+\s*,\s*-?[\d.]+\s*\)/g, "").replace(/[.\s]+$/, "");
const MAX_ATTEMPTS = 3;
function duration(s) {
  const t = Math.max(0, Math.round(Number(s) || 0));
  // no-break spaces keep "1 min" and "20 s" together when a narrow tile wraps
  return t < 60 ? `${t}\u00a0s` : `${Math.floor(t / 60)}\u00a0min ${t % 60}\u00a0s`;
}

// Load run.css once (so app.js only has to import this module; index.html may also link it with data-run-css).
function ensureStyles() {
  if (document.querySelector('link[data-run-css]')) return;
  document.head.append(el("link", { rel: "stylesheet", href: new URL("run.css", import.meta.url).href, "data-run-css": true }));
}
ensureStyles();  // at import, so the Step 4 "Run in sim" panel (.run-cta) is styled too

async function postRun(sessionId) {
  let res;
  try {
    res = await fetch("/api/run", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ session_id: sessionId }) });
  } catch {
    throw new Error("Couldn't reach the TidyBot server. Check that it is still running, then try again.");
  }
  let data = null;
  try { data = await res.json(); } catch { /* not JSON */ }
  if (res.status === 409) return { ok: true, attached: true };  // already running: just watch it
  if (!res.ok) {
    const detail = data && typeof data.detail === "string" ? data.detail : null;
    throw new Error(detail || `The server answered with an error (HTTP ${res.status}). Try again.`);
  }
  return data;
}

/**
 * Mount Step 5 into `root`.
 * opts.sessionId  session from /api/analyze (required)
 * opts.speak      optional (text) => Promise; called for each step result and the final report (voice mode)
 * opts.steps      optional sim_spec.steps, to list the plan before the robot starts
 * opts.start      false to attach to a run that is already going instead of starting one (default true)
 * opts.onFinish   optional (report | null, errorText | null) => void
 * Returns { destroy(), restart() }.
 */
export function mountRunStep(root, { sessionId, speak = null, steps = [], start = true, onFinish = null } = {}) {
  ensureStyles();
  const say = (text) => { if (speak && text) Promise.resolve(speak(text)).catch(() => {}); };
  let es = null;
  let timer = null;
  let t0 = 0;
  let finished = false;
  let destroyed = false;
  let checker = "Gemma";     // who judged each step: "Gemma", or "Check" in mock mode (ground truth)
  const items = new Map();   // order -> {li, notes: [], ...}

  // ---- skeleton
  const pill = el("span", { class: "run-pill", "data-state": "building" }, el("span", { class: "run-dot", "aria-hidden": "true" }), el("span", {}, PILL.building));
  const img = el("img", { alt: "Live view of the simulated Panda arm moving objects on the twin desk", hidden: true });
  const frame = el("div", { class: "live-frame" },
    el("div", { class: "live-wait" }, el("span", { class: "spinner", "aria-hidden": "true" }), el("span", { class: "live-wait-text" }, "Building the digital twin...")),
    img);
  const statusText = el("span", {}, "Starting the simulator...");
  const timerText = el("span", { class: "timer", "aria-hidden": "true" }, "0 s");
  const log = el("ol", { class: "run-log", "aria-live": "polite", "aria-label": "Robot steps" });
  const hint = el("p", { class: "hint" }, "Gemma 4 finds each object, the Panda moves it, then Gemma checks the result. A failed step is retried up to 2 times.");
  const alert = el("div", { class: "alert", role: "alert", hidden: true });
  const report = el("section", { class: "panel run-report", hidden: true, "aria-label": "Run report" });

  root.replaceChildren(el("div", { class: "run" },
    el("div", { class: "run-grid" },
      el("div", { class: "run-live-col" },
        el("figure", { class: "panel figure" },
          el("div", { class: "panel-h-row" }, el("h2", { class: "panel-h" }, "Live view"), pill),
          frame,
          el("figcaption", { class: "caption run-meta" }, statusText, timerText))),
      el("div", { class: "panel" },
        el("h2", { class: "panel-h" }, "Steps"),
        hint,
        log)),
    alert,
    report));

  img.addEventListener("load", () => frame.classList.add("has-frame"), { once: false });
  img.addEventListener("error", () => { if (!finished) img.hidden = true; });

  function setPill(state) {
    pill.dataset.state = state;
    pill.lastElementChild.textContent = PILL[state];
  }

  // ---- step log
  function stepItem(order, text) {
    if (items.has(order)) return items.get(order);
    const num = el("span", { class: "run-num", "aria-hidden": "true" }, String(order));
    const textEl = el("p", { class: "run-text" }, el("span", { class: "sr-only" }, `Step ${order}: `), arrow(text));
    const badge = el("span", { class: "badge" });
    const notes = el("div", { class: "run-notes" });
    const li = el("li", { class: "run-item", "data-state": "waiting" },
      num, el("div", { class: "run-main" }, el("div", { class: "run-head" }, textEl, badge), notes));
    const item = { li, textEl, badge, notes, text };
    setItem(item, "waiting");
    // keep the list in run order even if events arrive for a step that wasn't pre-listed
    const after = [...items.keys()].filter((k) => k > order).sort((a, b) => a - b)[0];
    if (after !== undefined) log.insertBefore(li, items.get(after).li); else log.append(li);
    items.set(order, item);
    return item;
  }
  function setItem(item, status, label = null) {
    const s = STATUS[status] || STATUS.waiting;
    item.li.dataset.state = status;
    item.badge.className = `badge ${s.cls}`;
    item.badge.innerHTML = `${s.icon}<span>${label || s.text}</span>`;
  }
  function listSteps() {
    log.replaceChildren();
    items.clear();
    for (const st of steps || []) stepItem(st.order, `Moving ${st.pick} -> ${st.destination_text || st.place}`);
  }

  function onStep(e) {
    const item = stepItem(e.order, e.text);
    if (e.text && e.text !== item.text) {
      item.text = e.text;
      item.textEl.lastChild.textContent = arrow(e.text);
    }
    const k = Number(e.attempt) || 1;
    setItem(item, e.status, e.status === "running" && k > 1 ? `Attempt ${k} of ${MAX_ATTEMPTS}` : null);
    if (e.status === "running") {
      statusText.textContent = `Step ${e.order} of ${Math.max(items.size, e.order)}${k > 1 ? `, attempt ${k}` : ""}: ${arrow(e.text)}`;
      return;
    }
    const outcome = { ok: k > 1 ? `Attempt ${k} worked. ` : "", retry: `Attempt ${k} didn't work. `, failed: `Attempt ${k} failed. ` }[e.status] || "";
    if (e.reason || outcome) item.notes.append(el("p", {}, `${outcome}${e.reason ? `${checker}: ${cap(e.reason)}` : ""}`));
    const why = quiet(e.reason);
    if (e.status === "ok") say(`Step ${e.order} done. ${spoken(e.text).replace(/^Moving/, "Moved")}.`);
    else if (e.status === "retry") say(`Step ${e.order} didn't work${why ? `: ${why}` : ""}. Trying again.`);
    else if (e.status === "failed") say(`Step ${e.order} failed after ${plural(k, "try", "tries")}.${why ? ` ${cap(why)}.` : ""}`);
  }

  // ---- report
  function renderReport(r) {
    const stepsOut = Array.isArray(r.steps) ? r.steps : [];
    const failed = Array.isArray(r.failed) ? r.failed
      : stepsOut.filter((s) => s && (s.status ? s.status !== "ok" : s.success === false)).map((s) => s.pick || s.name || `step ${s.order}`);
    const moved = r.moved || [];
    const nSteps = stepsOut.length || moved.length + failed.length;
    const total = Number(r.total_balls) || 0;
    const spilled = Number(r.spilled_balls) || 0;
    const broken = r.broken || [];
    const stat = (label, value, of, tone) => el("div", { class: `stat${tone ? ` ${tone}` : ""}` },
      el("dt", {}, label), el("dd", {}, String(value), of ? el("span", { class: "stat-of" }, ` ${of}`) : null));
    const lists = [
      ["Moved", moved],
      ["Couldn't move", failed],
      ["Skipped", r.skipped || []],
      ["Left in place", r.left || []],
      ["Broken", broken],
    ].filter(([, xs]) => xs.length);
    const gifUrl = `/files/${sessionId}/run.gif?r=${encodeURIComponent(r.run_id || Date.now())}`;
    const hasGif = !r.files || Boolean(r.files.gif);
    const lead = `Moved ${moved.length} of ${plural(nSteps, "item")} in ${duration(r.wall_time_s)}. ${total ? `${spilled} of ${total} liquid balls spilled` : "No liquid in this plan"}; ${broken.length ? `${plural(broken.length, "item")} broke` : "nothing broke"}.`;
    const heading = el("h2", { class: "panel-h", tabindex: "-1" }, "Report");
    report.replaceChildren(
      el("div", { class: "run-report-head" }, heading,
        el("button", { type: "button", class: "btn btn-secondary btn-small", onclick: restart }, "Run again")),
      el("p", { class: "step-lead" }, lead),
      el("dl", { class: "stats" },
        stat("Moved", moved.length, `of ${nSteps}`, nSteps && moved.length === nSteps ? "good" : failed.length ? "bad" : ""),
        stat("Skipped", (r.skipped || []).length),
        stat("Left in place", (r.left || []).length),
        stat("Spilled balls", total ? spilled : "None", total ? `of ${total}` : "", spilled ? "bad" : ""),
        stat("Broken items", broken.length, "", broken.length ? "bad" : ""),
        stat("Retries", Number(r.retries) || 0),
        stat("Gemma calls", Number(r.gemma_calls) || 0, r.brain === "mock" ? "(mock)" : ""),
        stat("Time", duration(r.wall_time_s))),
      el("div", { class: "run-report-grid" },
        el("div", { class: "run-lists" },
          lists.map(([title, xs]) => el("div", {}, el("h3", {}, title), el("ul", {}, xs.map((x) => el("li", {}, cap(nameOf(x))))))),
          (r.warnings || []).length ? el("div", {}, el("h3", {}, "Notes"), el("ul", {}, r.warnings.map((w) => el("li", {}, String(w))))) : null,
          r.brain === "mock" ? el("p", { class: "muted" }, "Mock mode: the robot's checks came from the simulator's ground truth, not from Gemma.") : null),
        hasGif ? el("figure", { class: "figure" },
          el("div", { class: "gif-frame" }, el("img", { src: gifUrl, alt: "Animated replay of the whole run in the simulator", loading: "lazy" })),
          el("figcaption", { class: "actions-row" },
            el("a", { class: "btn btn-secondary", href: gifUrl, download: "tidybot_run.gif", html: `${ICONS.download}<span>Download GIF</span>` }),
            el("a", { class: "btn btn-ghost", href: `/files/${sessionId}/report.json`, download: "report.json" }, "Download report.json"))) : null));
    report.hidden = false;
    // Move focus to the report only if the user is still "in" this step (don't steal it from elsewhere).
    const scope = root.closest("section") || root;
    const active = document.activeElement;
    if (!root.hidden && scope.offsetParent !== null && (!active || active === document.body || scope.contains(active))) {
      heading.focus({ preventScroll: true });
      report.scrollIntoView({ behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth", block: "start" });
    }
    say(`The run is finished. ${lead}${r.retries ? ` ${plural(Number(r.retries), "retry", "retries")}.` : ""}`);
  }

  // ---- lifecycle
  function showError(text, { retry = true } = {}) {
    alert.replaceChildren(
      el("p", { class: "alert-title" }, "The run stopped"),
      el("p", {}, text),
      retry ? el("div", { class: "alert-actions" }, el("button", { type: "button", class: "btn btn-primary", onclick: restart }, "Try again")) : null);
    alert.hidden = false;
    setPill("error");
    statusText.textContent = "Stopped.";
    frame.querySelector(".live-wait-text").textContent = "No live view";
    frame.querySelector(".live-wait .spinner").hidden = true;
    say(`The run stopped. ${text}`);
  }

  function finish(r, errorText) {
    finished = true;
    clearInterval(timer);
    if (es) { es.close(); es = null; }
    for (const item of items.values()) if (item.li.dataset.state === "running") setItem(item, "failed");
    if (r) {
      setPill("done");
      statusText.textContent = "Finished. The live view shows the final state.";
      timerText.textContent = duration(r.wall_time_s ?? (performance.now() - t0) / 1000);
      renderReport(r);
    } else {
      showError(errorText || "Something went wrong on the server. Try again.");
    }
    if (onFinish) onFinish(r || null, errorText || null);
  }

  function handle(e) {
    if (destroyed || finished) return;
    if (e.type === "status") {
      statusText.textContent = `${e.text}...`;
      if (e.phase === "running") { setPill("running"); frame.querySelector(".live-wait-text").textContent = "Waiting for the first frame..."; }
    } else if (e.type === "step") {
      setPill("running");
      onStep(e);
    } else if (e.type === "done") {
      finish(e.report || {}, null);
    } else if (e.type === "error") {
      finish(null, e.text);
    }
  }

  function connect(runId) {
    const tag = encodeURIComponent(runId || Date.now());
    img.hidden = false;
    img.src = `/stream/${encodeURIComponent(sessionId)}?r=${tag}`;
    es = new EventSource(`/api/events/${encodeURIComponent(sessionId)}`);
    es.onmessage = (m) => { try { handle(JSON.parse(m.data)); } catch { /* ignore a malformed event */ } };
    es.onerror = () => {
      if (finished || destroyed || !es) return;
      if (es.readyState === EventSource.CLOSED) finish(null, "Lost the connection to the run. Check that the server is still running, then try again.");
      else statusText.textContent = "Reconnecting to the run...";
    };
  }

  async function begin(doStart) {
    finished = false;
    alert.hidden = true;
    report.hidden = true;
    report.replaceChildren();
    frame.classList.remove("has-frame");
    frame.querySelector(".live-wait-text").textContent = "Building the digital twin...";
    frame.querySelector(".live-wait .spinner").hidden = false;
    setPill("building");
    statusText.textContent = "Starting the simulator...";
    listSteps();
    t0 = performance.now();
    clearInterval(timer);
    timer = setInterval(() => { timerText.textContent = duration((performance.now() - t0) / 1000); }, 1000);
    timerText.textContent = "0 s";
    let runId = null;
    if (doStart) {
      try {
        const res = await postRun(sessionId);
        runId = res.run_id || null;
        checker = res.mode === "mock" ? "Check" : "Gemma";
        if (res.mode === "mock") hint.textContent = "Mock mode: the simulator's ground truth stands in for Gemma 4 to find each object and check each step. A failed step is retried up to 2 times.";
        if (res.mode === "mock") say("Starting the run in mock mode.");
        else say("Starting the run. Gemma will check every step.");
      } catch (e) {
        if (!destroyed) finish(null, e.message);
        return;
      }
    }
    if (!destroyed) connect(runId);
  }

  function stopStreams() {
    clearInterval(timer);
    if (es) { es.close(); es = null; }
    img.removeAttribute("src");  // closes the MJPEG connection (browsers allow only ~6 per host)
  }

  function restart() {
    stopStreams();
    begin(true);
  }

  begin(start);
  return {
    restart,
    destroy() {
      destroyed = true;
      stopStreams();
      root.replaceChildren();
    },
  };
}
