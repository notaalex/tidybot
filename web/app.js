// TidyBot desk review: photo + instruction -> Gemma 4 risk review -> confirmed plan -> sim handoff.
// Vanilla ES module, no build step. The server computes every risk, plan, and recap; this file only shows them.

import { mountRunStep } from "./run.js";

const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];
const SVG_NS = "http://www.w3.org/2000/svg";
const MAX_SIDE = 1280;
const ANALYZE_CLIENT_TIMEOUT_MS = 150000;
const LEVEL_ORDER = { never: 0, high: 1, medium: 2, low: 3 };
const LEVEL_TEXT = { low: "Low", medium: "Medium", high: "High", never: "Never" };
const DECISION_TEXT = { normal: "Normal", careful: "Careful", skip: "Skip", leave: "Stays" };
const FLAG_TEXT = {
  fragile: "Fragile", sharp: "Sharp", hot: "Hot", electronic: "Electronic", near_edge: "Near the edge",
  tipped: "Tipped over", stacked: "Stacked", lenses_down: "Lenses down", folded: "Folded",
};
const ICONS = {
  low: '<svg viewBox="0 0 20 20" aria-hidden="true"><circle cx="10" cy="10" r="8.5" fill="currentColor"/><path d="m6 10.2 2.6 2.6L14 7.4" fill="none" stroke="#fff" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/></svg>',
  medium: '<svg viewBox="0 0 20 20" aria-hidden="true"><path d="M10 1.8 19 17.5H1z" fill="currentColor"/><path d="M10 7.2v4.6" stroke="#fff" stroke-width="2.2" stroke-linecap="round"/><circle cx="10" cy="14.6" r="1.3" fill="#fff"/></svg>',
  high: '<svg viewBox="0 0 20 20" aria-hidden="true"><path d="M6.3 1.5h7.4l4.8 4.8v7.4l-4.8 4.8H6.3l-4.8-4.8V6.3z" fill="currentColor"/><path d="M10 5.6v5.4" stroke="#fff" stroke-width="2.2" stroke-linecap="round"/><circle cx="10" cy="14" r="1.3" fill="#fff"/></svg>',
  never: '<svg viewBox="0 0 20 20" aria-hidden="true"><circle cx="10" cy="10" r="8.5" fill="currentColor"/><path d="M5 5l10 10" stroke="#fff" stroke-width="2.4" stroke-linecap="round"/></svg>',
  leave: '<svg viewBox="0 0 20 20" aria-hidden="true"><circle cx="10" cy="10" r="7.5" fill="none" stroke="currentColor" stroke-width="2.2"/><path d="M6.5 10h7" stroke="currentColor" stroke-width="2.2" stroke-linecap="round"/></svg>',
  container: '<svg viewBox="0 0 20 20" aria-hidden="true"><path d="M3 6h14l-1.5 11h-11z" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linejoin="round"/><path d="M2 6h16" stroke="currentColor" stroke-width="2.2" stroke-linecap="round"/></svg>',
};
// Step 1 presets (contract 9.6). The text is what Gemma gets; presets never stack.
const SIDE_WORDS = {
  left: "the left side", right: "the right side", back: "the back", front: "the front",
  back_left: "the back left corner", back_right: "the back right corner", front_left: "the front left corner", front_right: "the front right corner",
};
function presetText(kind, side = "left") {
  if (kind === "clean") return "Clean up my desk: trash in the bin, drinks on the tray, everything else lined up neatly where it is. Leave the laptop.";
  if (kind === "category") return "Arrange my desk by category: group objects of the same kind together, each group in its own area of the desk. Leave the laptop.";
  return `Move everything to ${SIDE_WORDS[side] || SIDE_WORDS.left} of the desk. Leave the laptop.`;
}
// Spoken words -> {kind, side} when they name a preset, else null (free-form instruction).
function parsePreset(text) {
  const t = ` ${String(text || "").toLowerCase().replace(/[^a-z ]+/g, " ").replace(/\s+/g, " ").trim()} `;
  if (/^ (please )?(clean ?up|tidy up)( my desk| the desk)?( please)? $/.test(t)) return { kind: "clean" };
  if (/ (arrange|sort|group)( my desk| everything| it)? by (category|kind|type) /.test(t)) return { kind: "category" };
  const side = / (move|put|push) (everything|it all|all|all of it)( to| on| into)? /.test(t) || / one side /.test(t);
  if (!side) return null;
  const v = / (back|top|far|rear) /.test(t) ? "back" : / (front|bottom|near) /.test(t) ? "front" : "";
  const h = / left /.test(t) ? "left" : / right /.test(t) ? "right" : "";
  return { kind: "side", side: v && h ? `${v}_${h}` : v || h || "left" };
}

const COLORS = {
  low: "#0b62a4", medium: "#e69f00", high: "#c24e00", never: "#5b2a86", leave: "#6b7680", container: "#00695c",
};

const state = {
  health: null,
  step: 1,
  maxStep: 1,
  photo: null,          // {blob, url, width, height}
  lastForm: null,       // FormData of the last analyze request, for Retry
  analysis: null,       // /api/analyze response
  choices: {},          // {object_id: decision}
  stacks: {},           // {object_id: true} for confirmed stacks (on_top_of); unconfirmed ones go next to the ref
  activeId: null,
  plan: null,           // /api/plan response
  approved: null,       // /api/approve response
  run: null,            // Step 5 controller from mountRunStep
  twinZoom: window.matchMedia("(max-width: 640px)").matches,  // the whole table is too small to read on a phone
};

// ---------------------------------------------------------------- small helpers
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
function svg(tag, attrs = {}, ...children) {
  const node = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) if (v !== null && v !== undefined) node.setAttribute(k, v);
  for (const c of children.flat()) if (c) node.append(c);
  return node;
}
const cap = (s) => s.charAt(0).toUpperCase() + s.slice(1);
const nb = (s) => s.replace(/(\d) (cm|m|s)\b/g, "$1\u00a0$2");  // keep "13 cm" on one line
const announce = (text) => { const live = $("#live"); live.textContent = ""; requestAnimationFrame(() => { live.textContent = text; }); };
const store = {
  get(k) { try { return localStorage.getItem(k); } catch { return null; } },
  set(k, v) { try { localStorage.setItem(k, v); } catch { /* private mode: not remembered */ } },
};
function levelKey(o) {
  if (o.category === "container") return "container";
  if (!o.target) return "leave";
  return o.risk.level;
}

async function api(path, opts = {}, timeoutMs = 30000) {
  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), timeoutMs);
  let res;
  try {
    res = await fetch(path, { ...opts, signal: ctrl.signal });
  } catch (e) {
    throw new Error(e.name === "AbortError"
      ? "The server took too long to answer. Try again."
      : "Couldn't reach the TidyBot server. Check that it is still running, then try again.");
  } finally {
    clearTimeout(timer);
  }
  let data = null;
  try { data = await res.json(); } catch { /* not JSON */ }
  if (!res.ok) {
    let detail = data && data.detail;
    if (Array.isArray(detail)) detail = "The request was incomplete. Reload the page and try again.";
    throw new Error(detail || `The server answered with an error (HTTP ${res.status}). Try again.`);
  }
  return data;
}
const postJSON = (path, body) => api(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });

// ---------------------------------------------------------------- voice
const Recognition = window.SpeechRecognition || window.webkitSpeechRecognition;
const voice = {
  canSpeak: "speechSynthesis" in window && typeof SpeechSynthesisUtterance !== "undefined",
  canListen: Boolean(Recognition) && window.isSecureContext,
  on: false,
  run: 0,          // conversation generation; bumping it cancels the current one
  rec: null,

  status(text, listening = false) {
    const box = $("#voice-status");
    if (!text) { box.hidden = true; return; }
    box.hidden = false;
    box.classList.toggle("listening", listening);
    $("#voice-status-text").textContent = text;
  },

  speak(text) {
    if (!this.canSpeak || !text) return Promise.resolve();
    return new Promise((resolve) => {
      const u = new SpeechSynthesisUtterance(text);
      u.lang = "en-US";
      u.rate = 1;
      u.onend = u.onerror = () => resolve();
      speechSynthesis.speak(u);
    });
  },

  stop() {
    this.run += 1;
    if (this.canSpeak) speechSynthesis.cancel();
    if (this.rec) { try { this.rec.abort(); } catch { /* already stopped */ } this.rec = null; }
    this.status(null);
  },

  // Listen once -> lowercased transcript ("" on silence or error).
  listenOnce() {
    return new Promise((resolve) => {
      const rec = new Recognition();
      rec.lang = "en-US";
      rec.interimResults = false;
      rec.maxAlternatives = 3;
      let heard = "";
      rec.onresult = (e) => { heard = [...e.results[0]].map((a) => a.transcript).join(" | ").toLowerCase().trim(); };
      rec.onerror = () => {};
      rec.onend = () => { if (this.rec === rec) this.rec = null; resolve(heard); };
      this.rec = rec;
      try { rec.start(); } catch { resolve(""); }
    });
  },

  // Ask a question and wait for one of the options: [{words: [...], label, act}].
  async ask(question, options, run) {
    const hint = options.map((o) => `"${o.label}"`).join(" or ");
    let prompt = question;
    for (let attempt = 0; attempt < 3; attempt += 1) {
      if (run !== this.run) return null;
      this.status(`Speaking: ${prompt}`);
      await this.speak(prompt);
      if (run !== this.run) return null;
      if (!this.canListen) { this.status(`Use the buttons to answer (${hint}).`); return null; }
      this.status(`Listening for ${hint}...`, true);
      const heard = await this.listenOnce();
      if (run !== this.run) return null;
      const match = options.find((o) => o.words.some((w) => heard.includes(w)));
      if (match) {
        this.status(`Heard: "${heard.split(" | ")[0]}"`);
        match.act();
        return match;
      }
      prompt = heard ? `I heard "${heard.split(" | ")[0]}". Please say ${hint}.` : `I didn't catch that. Please say ${hint}.`;
    }
    this.status(`No answer heard. Use the buttons (${hint}).`);
    return null;
  },

  setOn(on) {
    this.on = on;
    $("#voice-toggle").setAttribute("aria-pressed", String(on));
    store.set("tidybot.voice", on ? "1" : "0");
    if (on) {
      this.speak("Voice mode is on. I will read each step and listen for your answers.").then(() => onStepVoice(state.step));
    } else {
      this.stop();
    }
  },
};

async function onStepVoice(step) {
  if (!voice.on) return;
  voice.stop();
  const run = voice.run;
  if (step === 1) {
    voice.status("Speaking");
    await voice.speak("Step 1. Take or choose a photo of your desk. Then say a preset: clean up, arrange by category, or move everything to a side or corner. Or say your own instruction.");
    if (run !== voice.run) return;
    if (!voice.canListen) { voice.status(null); return; }
    voice.status("Listening for a preset or your instruction...", true);
    const heard = (await voice.listenOnce()).split(" | ")[0];
    if (run !== voice.run) return;
    if (!heard) { voice.status("No instruction heard. Type it, press Speak, or pick a preset."); return; }
    voice.status(`Heard: "${heard}"`);
    const preset = parsePreset(heard);
    if (preset) { runPreset(preset.kind, preset.side); return; }
    $("#instruction").value = heard;
    updateAnalyzeButton();
    invalidateAfter(1);
    await voice.ask(`I heard: ${heard}. Say analyze to start.`, [
      { words: ["analyze", "analyse", "start", "go", "yes"], label: "analyze", act: () => (state.photo ? analyzeUpload() : analyzeSample()) },
    ], run);
  } else if (step === 2 && state.analysis) {
    const highs = sortedObjects().filter((o) => o.target && o.risk.level === "high");
    voice.status("Speaking");
    await voice.speak(`Step 2, risk review. ${state.analysis.summary}`);
    for (const o of highs) {
      if (run !== voice.run) return;
      const tags = o.risk.reasons.map((r) => r.split(":")[0].toLowerCase()).join(", ");
      await voice.ask(`${cap(o.name)} is high risk: ${tags}. It is skipped for now. Continue moving it? Say skip, or carefully.`, [
        { words: ["skip", "no", "leave it"], label: "skip", act: () => setChoice(o.id, "skip", true) },
        { words: ["careful", "move it", "yes", "continue"], label: "carefully", act: () => setChoice(o.id, "careful", true) },
      ], run);
    }
    for (const o of sortedObjects().filter((x) => x.target && x.stack)) {
      if (run !== voice.run) return;
      const d = decisionOf(o);
      if (d !== "normal" && d !== "careful") continue;
      await voice.ask(`The instruction asks to stack the ${o.name} on the ${o.destination.ref_name}. Stack it? Say stack, or next to.`, [
        { words: ["stack", "on top"], label: "stack", act: () => setStack(o.id, true, true) },
        { words: ["next to", "next", "beside", "no"], label: "next to", act: () => setStack(o.id, false, true) },
      ], run);
    }
    if (run !== voice.run) return;
    await voice.ask(`${countsText().replace(" · ", ", ")}. Say review plan when you are ready.`, [
      { words: ["review", "plan", "next", "ready"], label: "review plan", act: () => $("#btn-review-plan").click() },
    ], run);
  } else if (step === 3 && state.plan) {
    voice.status("Speaking");
    await voice.speak(`Step 3, confirm. ${state.plan.recap.speech}`);
    await voice.ask("Say confirm to save this plan, or go back to change it.", [
      { words: ["confirm", "yes", "save"], label: "confirm", act: () => $("#btn-confirm").click() },
      { words: ["back", "change", "no"], label: "go back", act: () => $("#btn-back-review").click() },
    ], run);
  } else if (step === 4 && state.approved) {
    const runBtn = $('[data-action="run-sim"]');
    voice.status("Speaking");
    await voice.speak(`Plan confirmed. The robot will move ${state.approved.plan.move.length} items. The sim spec is saved.`);
    if (runBtn && !runBtn.disabled) {
      await voice.ask("Say run to start the simulation.", [
        { words: ["run", "start", "go"], label: "run", act: () => runBtn.click() },
      ], run);
    } else if (run === voice.run) {
      voice.status(null);
    }
  }
}

// ---------------------------------------------------------------- navigation
function updateStepper() {
  $$("#stepper button").forEach((b) => {
    const n = Number(b.dataset.step);
    b.disabled = n > state.maxStep;
    b.classList.toggle("done", n < state.step);
    if (n === state.step) b.setAttribute("aria-current", "step"); else b.removeAttribute("aria-current");
  });
}
function goTo(step, { focus = true } = {}) {
  if (step > state.maxStep) return;
  state.step = step;
  for (let i = 1; i <= 5; i += 1) $(`#step-${i}`).hidden = i !== step;
  updateStepper();
  window.scrollTo({ top: 0 });
  if (focus) $(`#h-step-${step}`).focus({ preventScroll: true });
  if (step === 2) requestAnimationFrame(() => drawReviewOverlay());
  if (step === 4) requestAnimationFrame(() => { drawPlanOverlay(); renderTwin(); });
  onStepVoice(step);
  if (!voice.on) voice.stop();
}
// The user changed something on `step`: later steps must be redone before they can be visited.
function invalidateAfter(step) {
  if (state.maxStep <= step) return;
  state.maxStep = step;
  if (state.step > step) goTo(step, { focus: false }); else updateStepper();
}

// ---------------------------------------------------------------- step 1: photo + instruction
let webcamStream = null;

function showPhoto(photo) {
  if (state.photo && state.photo.url) URL.revokeObjectURL(state.photo.url);
  state.photo = photo;
  const img = $("#photo-preview");
  img.src = photo.url;
  img.hidden = false;
  $("#photo-empty").hidden = true;
  $("#photo-frame").classList.add("has-photo");
  $("#label-file-text").textContent = "Choose another photo";
  updateAnalyzeButton();
  invalidateAfter(1);
}

async function downscale(source, width, height) {
  const s = Math.min(1, MAX_SIDE / Math.max(width, height));
  const w = Math.round(width * s);
  const h = Math.round(height * s);
  const canvas = el("canvas", { width: w, height: h });
  canvas.getContext("2d").drawImage(source, 0, 0, w, h);
  const blob = await new Promise((resolve) => canvas.toBlob(resolve, "image/jpeg", 0.85));
  if (!blob) throw new Error("Couldn't prepare the photo. Try another one.");
  return { blob, url: URL.createObjectURL(blob), width: w, height: h };
}

async function onFile(input) {
  const file = input.files && input.files[0];
  input.value = "";
  if (!file) return;
  hideError();
  if (file.type && !file.type.startsWith("image/")) { showError("That file isn't a photo. Choose a JPEG or PNG."); return; }
  if (file.size > 30 * 1024 * 1024) { showError("That photo is very large. Choose one under 30 MB."); return; }
  let bitmap;
  try {
    // Browsers apply EXIF orientation here; never rotate by hand.
    bitmap = await createImageBitmap(file, { imageOrientation: "from-image" });
  } catch {
    showError("This browser can't open that photo format. Choose a JPEG or PNG.");
    return;
  }
  try {
    showPhoto(await downscale(bitmap, bitmap.width, bitmap.height));
  } catch (e) {
    showError(e.message);
  } finally {
    bitmap.close();
  }
}

async function startWebcam() {
  hideError();
  try {
    webcamStream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: "environment", width: { ideal: 1920 }, height: { ideal: 1080 } }, audio: false });
  } catch (e) {
    showError(e.name === "NotAllowedError"
      ? "Camera access was blocked. Allow the camera in the browser's address bar, or choose a photo instead."
      : "No webcam was found. Choose a photo instead.");
    return;
  }
  const video = $("#webcam");
  video.srcObject = webcamStream;
  video.hidden = false;
  $("#photo-preview").hidden = true;
  $("#photo-empty").hidden = true;
  $("#photo-frame").classList.add("has-photo");
  await video.play().catch(() => {});
  setWebcamUi(true);
  $("#btn-capture").focus();
}
function stopWebcam() {
  if (webcamStream) webcamStream.getTracks().forEach((t) => t.stop());  // turns the camera light off
  webcamStream = null;
  const video = $("#webcam");
  video.srcObject = null;
  video.hidden = true;
  setWebcamUi(false);
  if (state.photo) $("#photo-preview").hidden = false;
  else { $("#photo-empty").hidden = false; $("#photo-frame").classList.remove("has-photo"); }
}
async function capture() {
  const video = $("#webcam");
  if (!video.videoWidth) return;
  const photo = await downscale(video, video.videoWidth, video.videoHeight);
  stopWebcam();
  showPhoto(photo);
  $("#btn-webcam").focus();
}
function setWebcamUi(live) {
  $("#btn-capture").hidden = !live;
  $("#btn-cancel-webcam").hidden = !live;
  $("#btn-webcam").hidden = live || !canWebcam();
  $("#label-file").hidden = live;
  $("#label-camera").hidden = live || !isTouch();
}
const canWebcam = () => window.isSecureContext && navigator.mediaDevices && navigator.mediaDevices.getUserMedia;
const isTouch = () => window.matchMedia("(pointer: coarse)").matches;

function updateAnalyzeButton() {
  const ready = Boolean(state.photo && $("#instruction").value.trim());
  $("#btn-analyze").disabled = !ready || analyzing;
  $("#analyze-hint").textContent = ready
    ? "Analyzing takes about a minute. The sample desk is a real hackathon table with a saved Gemma 4 analysis."
    : `Analyze needs ${state.photo ? "an instruction" : $("#instruction").value.trim() ? "a photo" : "a photo and an instruction"}. The sample desk is a real hackathon table with a saved Gemma 4 analysis.`;
}

// Dictation into the instruction box.
let dictation = null;
function toggleDictation() {
  if (dictation) { dictation.stop(); return; }
  voice.stop();
  const box = $("#instruction");
  const base = box.value.trim() ? `${box.value.trim()} ` : "";
  const rec = new Recognition();
  rec.lang = "en-US";
  rec.interimResults = true;
  rec.continuous = false;
  let spoken = "";
  rec.onresult = (e) => {
    let text = "";
    for (const r of e.results) text += r[0].transcript;
    spoken = text.trim();
    box.value = base + text.trim();
    updateAnalyzeButton();
    invalidateAfter(1);
  };
  rec.onerror = (e) => {
    if (e.error === "not-allowed") showError("Microphone access was blocked. Allow it in the browser's address bar, or type the instruction.");
  };
  rec.onend = () => {
    dictation = null;
    $("#btn-mic").setAttribute("aria-pressed", "false");
    $("#btn-mic .mic-label").textContent = "Speak";
    $("#mic-hint").hidden = true;
    box.focus();
    const preset = !base && parsePreset(spoken);  // "clean up", "move everything to the back left corner", ...
    if (preset) runPreset(preset.kind, preset.side);
  };
  dictation = rec;
  $("#btn-mic").setAttribute("aria-pressed", "true");
  $("#btn-mic .mic-label").textContent = "Stop";
  $("#mic-hint").hidden = false;
  try { rec.start(); } catch { rec.onend(); }
}

// Analyze.
let analyzing = false;
let timerId = null;
function showError(text) {
  $("#analyze-error-text").textContent = text;
  $("#analyze-error").hidden = false;
  $("#btn-retry").hidden = !state.lastForm;
}
function hideError() { $("#analyze-error").hidden = true; }
function setAnalyzing(on, sample) {
  analyzing = on;
  $("#btn-sample").disabled = on;
  $("#btn-error-sample").disabled = on;
  $("#btn-retry").disabled = on;
  $("#scan").hidden = !on || !state.photo || sample;
  for (const id of ["#input-file", "#input-camera", "#btn-webcam", "#instruction", "#btn-mic", "#preset-side"]) $(id).disabled = on;
  $$("[data-preset]").forEach((b) => { b.disabled = on; });
  $("#label-file").setAttribute("aria-disabled", String(on));
  $("#label-camera").setAttribute("aria-disabled", String(on));
  $("#analyze-status").hidden = !on;
  updateAnalyzeButton();
  clearInterval(timerId);
  if (on) {
    const t0 = Date.now();
    const ownInstruction = sample && state.health && state.health.mode === "gemma" && $("#instruction").value.trim();
    $("#analyze-status-text").textContent = sample && !ownInstruction ? "Loading the sample desk..."
      : sample ? "Gemma 4 is looking at the sample desk with your instruction..." : "Gemma 4 is looking at your desk...";
    $("#analyze-timer").textContent = "0 s";
    timerId = setInterval(() => { $("#analyze-timer").textContent = `${Math.round((Date.now() - t0) / 1000)} s`; }, 1000);
    announce(sample ? "Loading the sample desk." : "Analyzing your desk. This usually takes 30 to 60 seconds.");
  }
}
async function analyze(form, { sample = false } = {}) {
  if (analyzing) return;
  stopWebcam();
  if (dictation) dictation.stop();
  hideError();
  state.lastForm = form;
  setAnalyzing(true, sample);
  try {
    const data = await api("/api/analyze", { method: "POST", body: form }, ANALYZE_CLIENT_TIMEOUT_MS);
    onAnalysis(data);
  } catch (e) {
    setAnalyzing(false);
    showError(e.message);
    announce(`The analysis didn't finish. ${e.message}`);
    if (voice.on) voice.speak(`The analysis didn't finish. ${e.message}`);
    return;
  }
  setAnalyzing(false);
}
function analyzeUpload() {
  const form = new FormData();
  form.append("image", state.photo.blob, "photo.jpg");
  form.append("instruction", $("#instruction").value.trim());
  analyze(form);
}
function analyzeSample() {
  // The user's typed or spoken instruction goes along: the server runs Gemma on the sample photo with it.
  const form = new FormData();
  form.append("sample", "true");
  form.append("instruction", $("#instruction").value.trim());
  analyze(form, { sample: true });
}

// A preset fills the instruction box and analyzes right away: the user's photo, or the sample desk without one.
function runPreset(kind, side) {
  if (analyzing) return;
  if (side) $("#preset-side").value = side;
  $("#instruction").value = presetText(kind, side || $("#preset-side").value);
  updateAnalyzeButton();
  invalidateAfter(1);
  announce(`Preset: ${$("#instruction").value}`);
  if (state.photo) analyzeUpload(); else analyzeSample();
}

function onAnalysis(data) {
  state.analysis = data;
  state.choices = {};
  state.stacks = {};
  state.plan = null;
  state.approved = null;
  state.activeId = null;
  // Never replace what the user typed or said; an empty box shows the instruction that was analyzed.
  if (!$("#instruction").value.trim()) $("#instruction").value = data.instruction;
  $("#review-notice").textContent = data.notice || "";
  $("#review-notice").hidden = !data.notice;
  renderReview();
  state.maxStep = 2;
  announce(`Analysis ready. ${data.summary}`);
  goTo(2);
}

// ---------------------------------------------------------------- step 2: risk review
function sortedObjects() {
  const rank = (o) => (o.category === "container" ? 6 : !o.target ? 5 : LEVEL_ORDER[o.risk.level]);
  return [...state.analysis.objects].sort((a, b) => rank(a) - rank(b) || a.id - b.id);
}
const decisionOf = (o) => state.choices[o.id] || o.default_decision;

function countsText() {
  let moving = 0;
  let skipping = 0;
  for (const o of state.analysis.objects) {
    const d = decisionOf(o);
    if (d === "normal" || d === "careful") moving += 1;
    else if (d === "skip") skipping += 1;
  }
  return `Moving ${moving} · Skipping ${skipping}`;
}

function badge(key, text) {
  return el("span", { class: `badge lv-${key}`, html: `${ICONS[key]}<span>${text}</span>` });
}

function renderReview() {
  const a = state.analysis;
  $("#review-summary").textContent = a.summary;
  const how = a.mode === "gemma"
    ? `${a.sample_photo ? "Sample desk with your instruction, analyzed" : "Analyzed"} by ${a.model} in ${Math.round(a.timing_s)} s.`
    : a.mode === "sample"
      ? `Sample desk: a saved analysis by ${a.model}, so no API call was made.`
      : `Mock mode: the sample desk's saved analysis by ${a.model}.`;
  $("#review-caption").textContent = `${how} The dashed outline is the desk area Gemma found${a.mapping === "image_frame" ? " (the whole photo, because no desk edge was found)" : ""}. Tap a number to jump to its card.`;

  const list = $("#review-list");
  list.replaceChildren(...sortedObjects().map(renderCard));
  updateCounts();

  $("#raw-warnings").replaceChildren(...(a.warnings.length ? a.warnings : ["No warnings."]).map((w) => el("li", {}, w)));
  $("#raw-json").textContent = JSON.stringify(a.gemma_raw, null, 2);
  $("#raw-details").open = false;
  buildOverlay($("#review-photo"), "review");
}

function renderCard(o) {
  const key = levelKey(o);
  const id = `obj-${o.id}`;
  const card = el("li", { class: "obj", id, "data-id": o.id, tabindex: "-1", "aria-labelledby": `${id}-name` });
  const badgeEl = key === "container" ? badge("container", "Container")
    : key === "leave" ? badge("leave", "Not in your instruction") : badge(key, LEVEL_TEXT[key]);
  card.append(el("div", { class: "obj-head" },
    el("span", { class: `tag lv-${key}`, "aria-hidden": "true" }, String(o.id)),
    el("h3", { class: "obj-name", id: `${id}-name` }, el("span", { class: "sr-only" }, `Object ${o.id}: `), cap(o.name)),
    badgeEl));

  if (key !== "container") {
    const reasons = o.risk.reasons.filter((r) => r !== "No hazards found");
    card.append(el("ul", { class: "reasons" }, (reasons.length ? reasons : ["No hazards found"]).map((r) => el("li", {}, nb(r)))));
  }
  if (o.reason) card.append(el("p", { class: "gemma-note" }, `Gemma: ${o.reason}`));

  const chips = [];
  if (o.attributes.liquid === "full") chips.push("Full liquid");
  if (o.attributes.liquid === "partial") chips.push("Some liquid");
  if (o.attributes.open) chips.push("Open, no cap");
  for (const [k, text] of Object.entries(FLAG_TEXT)) if (o.attributes[k]) chips.push(text);
  if (o.attributes.orientation) chips.push(cap(o.attributes.orientation));
  if (chips.length) card.append(el("div", { class: "chips", "aria-label": "What Gemma saw" }, chips.map((c) => el("span", { class: "chip" }, c))));

  if (key === "container") {
    card.append(el("p", { class: "locked" }, `Container: ${o.container_type}. The robot uses it as a destination.`));
    return card;
  }
  if (key === "leave") {
    const placedBy = state.analysis.objects.filter((x) => x.target && x.destination && x.destination.ref_id === o.id);
    card.append(el("p", { class: "locked" }, placedBy.length
      ? `Stays in place: the robot puts the ${placedBy.map((x) => x.name).join(" and the ")} ${placedBy[0].destination_text.replace(/ the .*$/, "")} it.`
      : "Not in your instruction, stays in place."));
    return card;
  }
  if (key === "never") {
    card.append(el("p", { class: "locked" }, `Won't move: ${o.risk.reasons[0].split(":").slice(1).join(":").trim() || o.risk.reasons[0]}.`));
    return card;
  }

  card.append(el("dl", { class: "facts" },
    el("div", {}, el("dt", {}, "Destination: "), el("dd", { class: "dest-text" }, destinationWords(o))),
    el("div", {}, el("dt", {}, "Handling: "), el("dd", { class: "handling-text" }, handlingText(o)))));

  const legend = key === "high" ? "Continue moving it?" : "How should the robot move it?";
  const options = key === "high"
    ? [["skip", "Skip"], ["careful", "Move it carefully"]]
    : o.allowed_decisions.map((d) => [d, DECISION_TEXT[d]]);
  const seg = el("div", { class: "seg" }, options.map(([value, text]) => el("label", {},
    el("input", { type: "radio", name: `decision-${o.id}`, value, checked: decisionOf(o) === value, onchange: () => setChoice(o.id, value) }),
    el("span", { class: "seg-face" }, text, value === o.default_decision && key !== "high" ? el("span", { class: "default-mark" }, "default") : null))));
  card.append(el("fieldset", { class: "decision" }, el("legend", {}, legend), seg));
  if (key === "high") {
    card.append(el("p", { class: "override", hidden: decisionOf(o) !== "careful" }, "Override: runs last, with careful handling"));
  }
  if (o.stack) {
    const ref = o.destination.ref_name;
    card.append(el("fieldset", { class: "decision stack-q" }, el("legend", {}, `Stack it on the ${ref}?`),
      el("div", { class: "seg" }, [["next", "Place next to it", false], ["stack", "Stack it", true]].map(([value, text, on]) => el("label", {},
        el("input", { type: "radio", name: `stack-${o.id}`, value, checked: Boolean(state.stacks[o.id]) === on, onchange: () => setStack(o.id, on) }),
        el("span", { class: "seg-face" }, text, on ? null : el("span", { class: "default-mark" }, "default")))))));
  }
  return card;
}

// "the bin", "next to the Fritos bag", "on top of the black phone (stack, needs your OK)"
function destinationWords(o) {
  const t = o.destination_text || (o.destination ? `the ${o.destination}` : "");
  if (!o.stack) return t;
  return state.stacks[o.id] ? `${t} (stack, you confirmed)` : `${t} (stack, needs your OK; until then, next to it)`;
}

function setStack(id, on, fromVoice = false) {
  const o = state.analysis.objects.find((x) => x.id === id);
  if (!o || !o.stack) return;
  if (on) state.stacks[id] = true; else delete state.stacks[id];
  const card = $(`#obj-${id}`);
  const radio = card && $(`input[name="stack-${id}"][value="${on ? "stack" : "next"}"]`, card);
  if (radio) radio.checked = true;
  const dd = card && $(".dest-text", card);
  if (dd) dd.textContent = destinationWords(o);
  if (fromVoice && card) { setActive(id); card.scrollIntoView({ block: "center", behavior: "smooth" }); }
  invalidateAfter(2);
}

function handlingText(o) {
  // A skipped item shows how it would move: careful when that is the only way it may move (High).
  const d = decisionOf(o);
  const careful = d === "careful" || (d === "skip" && !o.allowed_decisions.includes("normal"));
  return nb(o.handling_text[careful ? "careful" : "normal"]);
}

function setChoice(id, value, fromVoice = false) {
  const o = state.analysis.objects.find((x) => x.id === id);
  if (!o || !o.allowed_decisions.includes(value)) return;
  if (value === o.default_decision) delete state.choices[id]; else state.choices[id] = value;
  const card = $(`#obj-${id}`);
  const radio = card && $(`input[value="${value}"]`, card);
  if (radio) radio.checked = true;
  const ht = card && $(".handling-text", card);
  if (ht) ht.textContent = handlingText(o);
  const ov = card && $(".override", card);
  if (ov) ov.hidden = value !== "careful";
  if (fromVoice && card) { setActive(id); card.scrollIntoView({ block: "center", behavior: "smooth" }); }
  updateCounts();
  invalidateAfter(2);
}
function updateCounts() { $("#review-counts").textContent = countsText(); }

function setActive(id) {
  state.activeId = id;
  $$(".obj").forEach((c) => c.classList.toggle("active", Number(c.dataset.id) === id));
  drawReviewOverlay();
}

// ---------------------------------------------------------------- annotated photo (SVG overlay, viewBox = image pixels)
function buildOverlay(container, mode) {
  const a = state.analysis;
  const img = el("img", { src: a.image.url, alt: mode === "review" ? "Your desk with a numbered marker on each object" : "Your desk with the robot's run order", width: a.image.width, height: a.image.height });
  const overlay = svg("svg", { viewBox: `0 0 ${a.image.width} ${a.image.height}`, preserveAspectRatio: "none", "aria-hidden": "true" });
  container.replaceChildren(img, overlay);
  img.addEventListener("load", () => (mode === "review" ? drawReviewOverlay() : drawPlanOverlay()));
}

// Marker size in screen pixels, converted to image pixels so markers stay readable at any width.
function overlayScale(container) {
  const w = container.getBoundingClientRect().width || state.analysis.image.width;
  const k = state.analysis.image.width / w;
  const screenR = w < 520 ? 11 : 14;
  return { k, r: screenR * k };
}

function deskOutline(g, k) {
  const pts = state.analysis.desk_corners.map((p) => p.join(",")).join(" ");
  g.append(svg("polygon", { points: pts, class: "desk-outline-shadow", "stroke-width": 4 * k, "stroke-dasharray": `${8 * k} ${6 * k}` }));
  g.append(svg("polygon", { points: pts, class: "desk-outline", "stroke-width": 2 * k, "stroke-dasharray": `${8 * k} ${6 * k}` }));
}

function marker(o, label, color, textColor, { r, k, cls = "", shape = "tag" }) {
  const [x, y] = o.point;
  const g = svg("g", { class: `mk ${cls}`, "data-id": o.id });
  if (shape === "dot") {
    g.append(svg("circle", { cx: x, cy: y, r: r * 0.45, fill: color, class: "mk-shape", "stroke-width": 1.5 * k }));
    return g;
  }
  const w = label.length > 1 ? r * 2.5 : r * 2;
  if (shape === "ring") {
    g.append(svg("rect", { x: x - w / 2, y: y - r, width: w, height: 2 * r, rx: r * 0.55, fill: "#fff", class: "mk-shape", stroke: color, "stroke-width": 2.5 * k }));
  } else {
    g.append(svg("rect", { x: x - w / 2, y: y - r, width: w, height: 2 * r, rx: r * 0.55, fill: color, class: "mk-shape", "stroke-width": 2 * k }));
  }
  g.append(svg("text", { x, y: y + r * 0.05, class: "mk-num", fill: shape === "ring" ? color : textColor, "font-size": r * 1.15 }, label));
  return g;
}
function markerColors(key) {
  return { color: COLORS[key], text: key === "medium" ? "#14212b" : "#ffffff" };
}

function drawReviewOverlay() {
  const container = $("#review-photo");
  const overlay = $("svg", container);
  if (!overlay || !state.analysis || state.step !== 2) return;
  const { k, r } = overlayScale(container);
  overlay.replaceChildren();
  const g = svg("g");
  deskOutline(g, k);
  const active = state.analysis.objects.find((o) => o.id === state.activeId);
  if (active) {
    const color = COLORS[levelKey(active)];
    if (active.box) {
      const [x0, y0, x1, y1] = active.box;
      g.append(svg("rect", { x: x0, y: y0, width: x1 - x0, height: y1 - y0, class: "obj-box", stroke: color, "stroke-width": 3 * k, "stroke-dasharray": `${6 * k} ${4 * k}`, fill: color, "fill-opacity": 0.12 }));
    }
    if (active.endpoints) {
      const [[ax, ay], [bx, by]] = active.endpoints;
      g.append(svg("line", { x1: ax, y1: ay, x2: bx, y2: by, stroke: color, "stroke-width": 3 * k }));
    }
  }
  // Draw the active marker last so it sits on top.
  const ordered = [...state.analysis.objects].sort((p, q) => (p.id === state.activeId) - (q.id === state.activeId));
  for (const o of ordered) {
    const key = levelKey(o);
    const { color, text } = markerColors(key);
    const m = marker(o, String(o.id), color, text, { r, k, cls: o.id === state.activeId ? "active" : "", shape: key === "container" ? "ring" : "tag" });
    m.addEventListener("click", () => {
      setActive(o.id);
      const card = $(`#obj-${o.id}`);
      card.scrollIntoView({ block: "center", behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth" });
      card.focus({ preventScroll: true });
    });
    m.addEventListener("mouseenter", () => setActive(o.id));
    g.append(m);
  }
  overlay.append(g);
}

function drawPlanOverlay() {
  const container = $("#plan-photo");
  const overlay = $("svg", container);
  if (!overlay || !state.approved || state.step !== 4) return;
  const { k, r } = overlayScale(container);
  const plan = state.approved.plan;
  const moveById = Object.fromEntries(plan.move.map((m) => [m.object_id, m]));
  const skipIds = new Set(plan.skip.map((s) => s.object_id));
  const containers = state.approved.sim_spec.containers;
  const photoContainer = Object.fromEntries(Object.entries(containers).filter(([, c]) => c.source === "photo")
    .map(([kind, c]) => [kind, state.analysis.objects.find((o) => o.id === c.object_id)]));
  overlay.replaceChildren();
  const defs = svg("defs", {}, svg("marker", { id: "arrow-photo", viewBox: "0 0 10 10", refX: 9, refY: 5, markerWidth: 6, markerHeight: 6, orient: "auto-start-reverse" },
    svg("path", { d: "M0 0L10 5L0 10z", fill: "#ffffff" })));
  const g = svg("g");
  deskOutline(g, k);
  for (const m of plan.move) {
    const dest = photoContainer[m.destination];
    const o = state.analysis.objects.find((x) => x.id === m.object_id);
    if (dest && o) {
      g.append(svg("line", { x1: o.point[0], y1: o.point[1], x2: dest.point[0], y2: dest.point[1], stroke: "#ffffff", "stroke-width": 2.5 * k, "stroke-dasharray": `${7 * k} ${5 * k}`, "marker-end": "url(#arrow-photo)" }));
    }
  }
  for (const o of state.analysis.objects) {
    const key = levelKey(o);
    if (moveById[o.id]) {
      const { color, text } = markerColors(o.risk.level);
      g.append(marker(o, String(moveById[o.id].order), color, text, { r, k }));
    } else if (skipIds.has(o.id)) {
      g.append(marker(o, "✕", "#56616b", "#ffffff", { r: r * 0.9, k, cls: "dim" }));
    } else if (key === "container") {
      g.append(marker(o, o.container_type[0].toUpperCase(), COLORS.container, "#fff", { r, k, shape: "ring" }));
    } else {
      g.append(marker(o, "", "#ffffff", "#000", { r, k, shape: "dot", cls: "dim" }));
    }
  }
  overlay.append(defs, g);
}

// ---------------------------------------------------------------- step 3: confirm
async function reviewPlan() {
  const btn = $("#btn-review-plan");
  btn.disabled = true;
  try {
    state.plan = await postJSON("/api/plan", { session_id: state.analysis.session_id, choices: state.choices, stacks: state.stacks });
  } catch (e) {
    btn.disabled = false;
    $("#review-error").textContent = e.message;
    $("#review-error").hidden = false;
    announce(e.message);
    return;
  }
  btn.disabled = false;
  $("#review-error").hidden = true;
  renderRecap();
  state.maxStep = Math.max(state.maxStep, 3);
  goTo(3);
}
function renderRecap() {
  const { recap } = state.plan;
  $("#recap-move").replaceChildren(...(recap.move.length ? recap.move.map((l) => el("li", {}, nb(l))) : [el("li", { class: "empty" }, "Nothing. Every object is skipped or stays in place.")]));
  $("#recap-dont").replaceChildren(...(recap.dont.length ? recap.dont.map((l) => el("li", {}, nb(l))) : [el("li", { class: "empty" }, "Nothing. Every object will be moved.")]));
  $("#plan-error").hidden = true;
}
let reading = false;
async function readAloud() {
  const btn = $("#btn-read-aloud");
  if (reading) { speechSynthesis.cancel(); return; }
  voice.stop();
  reading = true;
  btn.setAttribute("aria-pressed", "true");
  $("span", btn).textContent = "Stop reading";
  await voice.speak(state.plan.recap.speech);
  reading = false;
  btn.setAttribute("aria-pressed", "false");
  $("span", btn).textContent = "Read aloud";
}
async function confirmPlan() {
  const btn = $("#btn-confirm");
  btn.disabled = true;
  try {
    state.approved = await postJSON("/api/approve", { session_id: state.analysis.session_id, choices: state.choices, stacks: state.stacks });
  } catch (e) {
    btn.disabled = false;
    $("#plan-error").textContent = e.message;
    $("#plan-error").hidden = false;
    return;
  }
  btn.disabled = false;
  stopRun();  // a new spec: the old run's view no longer matches
  renderHandoff();
  state.maxStep = 4;
  announce("Plan confirmed. The sim spec is saved.");
  goTo(4);
}

// ---------------------------------------------------------------- step 4: sim handoff
function renderHandoff() {
  const { plan, sim_spec: spec, files, paths } = state.approved;
  const n = plan.move.length;
  $("#handoff-lead").textContent = n
    ? `The robot will move ${n} item${n === 1 ? "" : "s"} in the numbered order. Everything else stays on the desk as an obstacle in the twin.`
    : "The robot won't move anything. The twin still shows every object as an obstacle.";

  buildOverlay($("#plan-photo"), "plan");
  const photoKinds = Object.entries(spec.containers).filter(([, c]) => c.source === "photo").map(([kind]) => kind);
  const offPhoto = Object.keys(spec.containers).filter((k) => !photoKinds.includes(k));
  const listText = (xs) => (xs.length < 3 ? xs.join(" and ") : `${xs.slice(0, -1).join(", ")}, and ${xs[xs.length - 1]}`);
  $("#plan-photo-caption").textContent = `Numbers are the run order, ✕ marks skipped items, and dots stay in place.${offPhoto.length ? ` The ${listText(offPhoto)} ${offPhoto.length === 1 ? "isn't" : "aren't"} in the photo, so the twin uses default positions beside the robot.` : ""}`;

  renderTwin();
  renderRiskTable();

  $("#btn-download").href = files.sim_spec;
  $("#spec-json").textContent = JSON.stringify(spec, null, 2);
  $("#copy-status").textContent = "";
  $("#copy-fallback").hidden = true;
  $("#saved-paths").replaceChildren(
    el("div", {}, el("dt", {}, "Saved:"), el("dd", {}, paths.sim_spec)),
    el("div", {}, el("dt", {}, "Saved:"), el("dd", {}, paths.handoff)));
}

function renderRiskTable() {
  const { plan } = state.approved;
  const byId = Object.fromEntries([...plan.move, ...plan.skip, ...plan.leave].map((e) => [e.object_id, e]));
  const rows = sortedObjects().map((o) => {
    const e = byId[o.id];
    const key = levelKey(o);
    const decision = e.decision === "leave" ? (o.category === "container" ? "Container" : "Stays (not in instruction)")
      : e.decision === "skip" ? "Skip" : `${cap(e.decision)}, run ${e.order}${e.decided_by === "user_override" ? " (your override)" : ""}`;
    const reasons = key === "container" ? ["Destination container"] : o.risk.reasons;
    return el("tr", {},
      el("td", { "data-label": null }, el("span", { class: `tag lv-${key}`, "aria-hidden": "true" }, String(o.id)), cap(o.name)),
      el("td", { "data-label": "Risk" }, key === "container" ? "-" : badge(o.risk.level, LEVEL_TEXT[o.risk.level])),
      el("td", { "data-label": "Why", class: "why" }, el("ul", {}, reasons.map((r) => el("li", {}, nb(r))))),
      el("td", { "data-label": "Decision" }, decision),
      el("td", { "data-label": "Destination", class: e.destination ? null : "empty" }, e.destination_text ? cap(e.destination_text) : "-"));
  });
  $("#risk-table tbody").replaceChildren(...rows);
}

// Top-down twin preview in table millimeters (y up), drawn from sim_spec.json only.
function renderTwin() {
  const spec = state.approved.sim_spec;
  const f = spec.frame;
  const [tw, th] = f.table_size.map((v) => v * 1000);
  const P = (x, y) => [x * 1000, -y * 1000];
  const box = state.twinZoom
    ? (() => {
      const xs = [f.workspace.x[0], f.workspace.x[1], f.arm_base_xy[0]];
      const ys = [f.workspace.y[0], f.workspace.y[1]];
      for (const c of Object.values(spec.containers)) { xs.push(c.xy[0] - c.inner_half, c.xy[0] + c.inner_half); ys.push(c.xy[1] - c.inner_half, c.xy[1] + c.inner_half); }
      const x0 = Math.min(...xs) * 1000 - 70; const x1 = Math.max(...xs) * 1000 + 70;
      const y0 = Math.min(...ys) * 1000 - 70; const y1 = Math.max(...ys) * 1000 + 70;
      return [x0, -y1, x1 - x0, y1 - y0];
    })()
    : [-tw / 2 - 30, -th / 2 - 30, tw + 60, th + 60];
  const unit = box[2] / ($("#twin").clientWidth || 600);  // one screen pixel, in table millimeters
  const s = svg("svg", { viewBox: box.join(" "), role: "img", "aria-label": `Top-down twin: ${spec.objects.length} objects on the table, ${spec.steps.length} to move` });
  s.append(svg("defs", {}, svg("marker", { id: "arrow-twin", viewBox: "0 0 10 10", refX: 9, refY: 5, markerWidth: 5, markerHeight: 5, orient: "auto-start-reverse" },
    svg("path", { d: "M0 0L10 5L0 10z", fill: "#14212b" }))));
  s.append(svg("rect", { x: -tw / 2, y: -th / 2, width: tw, height: th, rx: 18, fill: "#ead9b9", stroke: "#c7ae80", "stroke-width": 3 * unit }));
  const [wx0, wy1] = P(f.workspace.x[0], f.workspace.y[1]);
  const ww = (f.workspace.x[1] - f.workspace.x[0]) * 1000;
  const wh = (f.workspace.y[1] - f.workspace.y[0]) * 1000;
  s.append(svg("rect", { x: wx0, y: wy1, width: ww, height: wh, fill: "#ffffff", "fill-opacity": 0.35, stroke: "#14212b", "stroke-opacity": 0.55, "stroke-width": 2 * unit, "stroke-dasharray": `${8 * unit} ${6 * unit}` }));
  // arm base
  const [ax, ay] = P(...f.arm_base_xy);
  s.append(svg("circle", { cx: ax, cy: ay, r: 55, fill: "#14212b" }));
  s.append(svg("circle", { cx: ax, cy: ay, r: 20, fill: "#f2b705" }));
  s.append(svg("text", { x: ax, y: ay + 85, "font-size": 16 * unit, "text-anchor": "middle", fill: "#14212b", "font-weight": 700 }, "Panda arm"));
  // containers
  const cCenter = {};
  for (const [kind, c] of Object.entries(spec.containers)) {
    const [cx, cy] = P(...c.xy);
    const h = c.inner_half * 1000;
    cCenter[kind] = [cx, cy];
    s.append(svg("rect", { x: cx - h, y: cy - h, width: 2 * h, height: 2 * h, rx: kind === "cup" ? h : 6, fill: "#ffffff", stroke: COLORS.container, "stroke-width": 3 * unit }));
    const above = c.xy[1] > 0;  // label on the side away from the reach area
    // "(default)" goes on its own line, so neighbouring containers' labels (cup and tray) don't collide
    const isDefault = c.source === "default";
    const lineH = 15 * unit;
    const y0 = above ? cy - h - 8 * unit - (isDefault ? lineH : 0) : cy + h + 18 * unit;
    s.append(svg("text", { x: cx, y: y0, "font-size": 14 * unit, "text-anchor": "middle", fill: "#00564b", "font-weight": 700 },
      svg("tspan", {}, cap(kind)),
      isDefault ? svg("tspan", { x: cx, dy: lineH, "font-weight": 400, "font-size": 12 * unit }, "(default)") : null));
  }
  // objects: photo footprints mapped into the workspace, rotated by yaw
  const moving = Object.fromEntries(spec.steps.map((st) => [st.object_id, st]));
  const arrows = svg("g");
  const shapes = svg("g");
  const labels = svg("g");
  for (const o of spec.objects) {
    const [cx, cy] = P(...o.xy);
    let w; let h;
    if (o.footprint && !o.yaw) {
      w = (o.footprint[1][0] - o.footprint[0][0]) * 1000;
      h = (o.footprint[1][1] - o.footprint[0][1]) * 1000;
    } else {
      w = (o.size_m[0] / f.scale.x) * 1000;
      h = (o.size_m[1] / f.scale.y) * 1000;
    }
    w = Math.max(w, 8); h = Math.max(h, 8);
    const st = moving[o.id];
    const fill = st ? COLORS[o.risk.level] : o.decision === "skip" ? "#8a949d" : "#b9c1c8";
    const rect = svg("rect", { x: cx - w / 2, y: cy - h / 2, width: w, height: h, rx: Math.min(w, h) * 0.18, fill, "fill-opacity": st ? 0.9 : 0.75, stroke: "#ffffff", "stroke-width": 1.5 * unit, transform: `rotate(${(-o.yaw * 180) / Math.PI} ${cx} ${cy})` });
    rect.append(svg("title", {}, `${o.name}: ${st ? `step ${st.order}, ${st.place === "table" ? "" : "to "}${st.destination_text}` : o.decision === "skip" ? "skipped" : "stays"}`));
    shapes.append(rect);
    const hint = st && st.place === "table" && st.target && st.target.xy_hint;
    if (hint) {  // the plan-time spot on the table: a dashed outline of the object, with an arrow to it
      const [hx, hy] = P(...hint);
      shapes.append(svg("rect", { x: hx - w / 2, y: hy - h / 2, width: w, height: h, rx: Math.min(w, h) * 0.18, fill: COLORS[o.risk.level], "fill-opacity": 0.15, stroke: COLORS[o.risk.level], "stroke-width": 1.6 * unit, "stroke-dasharray": `${5 * unit} ${4 * unit}` }));
    }
    if (st && (cCenter[st.place] || hint)) {
      const [tx, ty] = hint ? P(...hint) : cCenter[st.place];
      arrows.append(svg("line", { x1: cx, y1: cy, x2: tx, y2: ty, stroke: "#14212b", "stroke-opacity": 0.55, "stroke-width": 1.6 * unit, "stroke-dasharray": `${6 * unit} ${5 * unit}`, "marker-end": "url(#arrow-twin)" }));
    }
    if (st) {
      const rr = 9 * unit;
      labels.append(svg("circle", { cx, cy, r: rr, fill: "#ffffff", stroke: "#14212b", "stroke-width": 1.5 * unit }));
      labels.append(svg("text", { x: cx, y: cy, "font-size": 12 * unit, "text-anchor": "middle", "dominant-baseline": "central", "font-weight": 700, fill: "#14212b" }, String(st.order)));
    }
  }
  s.append(arrows, shapes, labels);
  $("#twin").replaceChildren(s);
  $("#btn-twin-zoom").setAttribute("aria-pressed", String(state.twinZoom));
  $("#btn-twin-zoom").textContent = state.twinZoom ? "Show whole table" : "Zoom to robot reach";
  $("#twin-caption").textContent = nb(`The Panda's ${f.table_size[0]} x ${f.table_size[1]} m table. Your ${f.desk_size_m[0]} x ${f.desk_size_m[1]} m desk is squeezed into the dashed area the arm can reach, so the twin is crowded. Colored shapes move in the numbered order, along the dashed arrows; grey shapes stay.`);
}

async function copyHandoff() {
  const text = state.approved.handoff_md;
  if (navigator.clipboard && window.isSecureContext) {
    try {
      await navigator.clipboard.writeText(text);
      $("#copy-status").textContent = "Copied sim_handoff.md. Paste it into the sim agent's session.";
      $("#copy-fallback").hidden = true;
      return;
    } catch { /* fall through to the manual copy box */ }
  }
  const box = $("#copy-text");
  box.value = text;
  $("#copy-fallback").hidden = false;
  box.focus();
  box.select();
  $("#copy-status").textContent = "Copying isn't available here. The text below is selected: copy it with your device's copy command.";
}

// ---------------------------------------------------------------- step 5: run in sim (web/run.js)
function stopRun() {
  if (state.run) { state.run.destroy(); state.run = null; }
}
function runInSim() {
  if (!state.approved) return;
  state.maxStep = 5;
  goTo(5);
  stopRun();
  state.run = mountRunStep($("#run-root"), {
    sessionId: state.analysis.session_id,
    steps: state.approved.sim_spec.steps,
    speak: (text) => (voice.on ? voice.speak(text) : Promise.resolve()),
  });
}

function startOver() {
  voice.stop();
  stopRun();
  state.analysis = null;
  state.plan = null;
  state.approved = null;
  state.choices = {};
  state.stacks = {};
  state.maxStep = 1;
  goTo(1);
}

// ---------------------------------------------------------------- startup
async function loadHealth() {
  try {
    state.health = await api("/api/health");
  } catch {
    return;
  }
  if (state.health.mode === "mock") {
    const b = $("#mock-banner");
    b.textContent = `Mock mode (${state.health.mock_reason}): Analyze shows the sample desk.`;
    b.hidden = false;
  }
}

function wire() {
  $("#input-file").addEventListener("change", (e) => onFile(e.target));
  $("#input-camera").addEventListener("change", (e) => onFile(e.target));
  $("#btn-webcam").addEventListener("click", startWebcam);
  $("#btn-capture").addEventListener("click", capture);
  $("#btn-cancel-webcam").addEventListener("click", stopWebcam);
  $("#instruction").addEventListener("input", () => { updateAnalyzeButton(); invalidateAfter(1); });
  $("#btn-mic").addEventListener("click", toggleDictation);
  $("#btn-analyze").addEventListener("click", analyzeUpload);
  $("#btn-sample").addEventListener("click", analyzeSample);
  $("#btn-error-sample").addEventListener("click", analyzeSample);
  $("#btn-retry").addEventListener("click", () => state.lastForm && analyze(state.lastForm, { sample: state.lastForm.has("sample") }));
  $("#btn-review-plan").addEventListener("click", reviewPlan);
  $("#btn-back-review").addEventListener("click", () => goTo(2));
  $("#btn-read-aloud").addEventListener("click", readAloud);
  $("#btn-confirm").addEventListener("click", confirmPlan);
  $("#btn-back-confirm").addEventListener("click", () => goTo(3));
  $("#btn-start-over").addEventListener("click", startOver);
  $("#btn-run-sim").addEventListener("click", runInSim);
  $("#btn-back-handoff").addEventListener("click", () => goTo(4));
  $("#btn-start-over-5").addEventListener("click", startOver);
  $("#btn-copy").addEventListener("click", copyHandoff);
  $$("[data-preset]").forEach((b) => b.addEventListener("click", () => runPreset(b.dataset.preset, b.dataset.preset === "side" ? $("#preset-side").value : undefined)));
  $("#btn-twin-zoom").addEventListener("click", () => { state.twinZoom = !state.twinZoom; renderTwin(); });
  $$("#stepper button").forEach((b) => b.addEventListener("click", () => goTo(Number(b.dataset.step))));
  $("#review-list").addEventListener("mouseover", (e) => { const c = e.target.closest(".obj"); if (c && Number(c.dataset.id) !== state.activeId) setActive(Number(c.dataset.id)); });
  $("#review-list").addEventListener("focusin", (e) => { const c = e.target.closest(".obj"); if (c && Number(c.dataset.id) !== state.activeId) setActive(Number(c.dataset.id)); });
  $("#voice-toggle").addEventListener("click", () => voice.setOn(!voice.on));
  let resizeTimer = null;
  window.addEventListener("resize", () => {
    clearTimeout(resizeTimer);
    resizeTimer = setTimeout(() => {
      drawReviewOverlay();
      drawPlanOverlay();
      if (state.approved && state.step === 4) renderTwin();
    }, 100);
  });

  // Feature detection: hide what this browser can't do.
  $("#btn-webcam").hidden = !canWebcam();
  $("#label-camera").hidden = !isTouch();
  $("#btn-mic").hidden = !(Recognition && window.isSecureContext);
  $("#voice-box").hidden = !voice.canSpeak;
  $("#btn-read-aloud").hidden = !voice.canSpeak;
  if (voice.canSpeak && store.get("tidybot.voice") === "1") {
    voice.on = true;
    $("#voice-toggle").setAttribute("aria-pressed", "true");
  }
}

wire();
goTo(1, { focus: false });
loadHealth();

// Extension point for later steps (the "Run in sim" button lives in #run-slot and uses data-action="run-sim").
window.TidyBot = { state, goTo, voice, announce };
