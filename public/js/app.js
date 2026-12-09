/**
 * Real Time PWA - Main Application Script
 * Handles audio capture, the BirdNET V3.0 detection (js/birdnet/, an ES module
 * the page loads, reached through window.BirdNETDetector), spectrogram
 * visualization, and UI rendering.
 */

/* ==========================================================================
   1. CONFIGURATION & CONSTANTS
   ========================================================================== */

// Audio settings
const SAMPLE_RATE = 48000;   // the microphone's; the detection converts it to the model's 32 kHz

// Species images (BirdNET Species Metadata API, same source as birdnet-live-app)
const SPECIES_IMAGE_BASE = "https://birdnet.cornell.edu/taxonomy/api/image/";
const speciesImageUrl = (scientificName) =>
  `${SPECIES_IMAGE_BASE}${encodeURIComponent(scientificName)}?size=medium`;
// Absolute path, so the placeholder also resolves on sub-pages like /explore/
const PLACEHOLDER_IMAGE_URL = (window.PATH_PREFIX || "/") + "img/dummy.webp";

const escapeHtml = (s) => String(s).replace(/[&<>"']/g, (c) => `&#${c.charCodeAt(0)};`);

/**
 * A species photo's license, as the taxonomy names it ("cc-by-nc", "cc-by-sa-3.0-au",
 * "cc0", "pd", "gfdl-1.2", "© Macaulay Library"): its short name, and the license's page
 * where there is one. Codes without a version are iNaturalist's, whose licenses are 4.0.
 */
function photoLicense(code) {
  const c = (code || "").toLowerCase();
  const cc = c.match(/^cc-(by(?:-nc)?(?:-sa|-nd)?)(?:-(\d\.\d)(?:-([a-z]{2}))?)?$/);
  if (cc) {
    const [, kind, version, region] = cc;
    return {
      name: `CC ${kind.toUpperCase()}${version ? ` ${version}` : ""}${region ? ` ${region.toUpperCase()}` : ""}`,
      url: `https://creativecommons.org/licenses/${kind}/${version || "4.0"}/${region ? `${region}/` : ""}`,
    };
  }
  if (c === "cc0") return { name: "CC0", url: "https://creativecommons.org/publicdomain/zero/1.0/" };
  if (c === "pd") return { name: t("lbl_public_domain") || "Public domain" };
  const gfdl = c.match(/^gfdl(?:-(\d\.\d))?$/);
  if (gfdl) return { name: `GFDL${gfdl[1] ? ` ${gfdl[1]}` : ""}`, url: `https://www.gnu.org/licenses/fdl-${gfdl[1] || "1.3"}.html` };
  return { name: code || "" };
}

/**
 * The credit line under a species photo: author, license and source, as the taxonomy
 * gives them (BirdNET Live shows the same). Empty without a credit.
 */
function photoCreditHtml(credit) {
  if (!credit) return "";
  const link = (text, url) => url
    ? `<a href="${url}" target="_blank" rel="noopener" class="link-secondary">${escapeHtml(text)}</a>`
    : escapeHtml(text);
  // A function as replacement: a "$" in a name stays as it is
  const label = (text) => (t("lbl_photo_credit") || "Photo: {0}").replace("{0}", () => text);
  const line = (html, plain) => `<div class="photo-credit text-muted" title="${escapeHtml(label(plain))}">${label(html)}</div>`;
  // Macaulay Library, as it credits its photos: "© photographer / Macaulay Library",
  // linked to the photo's page
  const ml = (credit.source || "").match(/^Macaulay Library (ML(\d+))$/);
  if (ml) {
    const text = `© ${credit.author ? `${credit.author} / ` : ""}Macaulay Library`;
    return line(link(text, `https://macaulaylibrary.org/asset/${ml[2]}`), `${text} (${ml[1]})`);
  }
  const license = photoLicense(credit.license);
  const parts = [credit.author && escapeHtml(credit.author), license.name && link(license.name, license.url), credit.source && escapeHtml(credit.source)].filter(Boolean);
  if (!parts.length) return "";
  return line(parts.join(" · "), [credit.author, license.name, credit.source].filter(Boolean).join(" · "));
}

// A photo that fails to load is replaced by the placeholder, and its credit goes
const PHOTO_ONERROR = `this.onerror=null; this.src='${PLACEHOLDER_IMAGE_URL}'; this.closest('.card')?.querySelector('.photo-credit')?.remove();`;

// Spectrogram settings
const SPECTRO_FFT_SIZE = 2048;
const SPECTRO_DEFAULT_DURATION_SEC = 20;
const SPECTRO_SMOOTHING = 0.0; // 0.0 = crisp details, 1.0 = very smooth
const SPECTRO_MIN_FREQ_DEFAULT = 0;
const SPECTRO_MAX_FREQ_DEFAULT = 12000;

// Species name languages: those BirdNET V3.0's taxonomy has names in (models/v3/names/)
const LANG_LABELS = {
  en: "English", bg: "Български", ca: "Català", cs: "Čeština", cy: "Cymraeg",
  da: "Dansk", de: "Deutsch", es: "Español", es_ES: "Español (España)",
  es_MX: "Español (México)", es_EC: "Español (Ecuador)", et: "Eesti",
  fa: "فارسی", fi: "Suomi", fr: "Français", hr: "Hrvatski", it: "Italiano",
  ja: "日本語", lt: "Lietuvių", nl: "Nederlands", no: "Norsk", pl: "Polski",
  pt: "Português", ru: "Русский", sk: "Slovenčina", sr: "Српски",
  sv: "Svenska", tr: "Türkçe", uk: "Українська", "zh-CN": "中文"
};
const SUPPORTED_LABEL_LANGS = Object.keys(LANG_LABELS);

// UI Translation State
let currentUiLang = "en";
let translations = {};

/* ==========================================================================
   2. GLOBAL STATE
   ========================================================================== */

// Audio & Detection State
let isListening = false;
let detectorReady = false;
let detectorConnected = false;
let audioContext;
let workletNode;
let gainNode;
// Developer option: a file that Start plays instead of the microphone ({ name, data }),
// kept for this page only, and the node playing it
let testFile = null;
let fileSource = null;
let highPassFilterNode;
let currentStream;

// Inference State
let latestDetections = [];

// Spectrogram State
let spectroCanvas, spectroCtx;
let spectroAxisCanvas, spectroAxisCtx; // Overlay for axis
let spectroAnimationId = null;
let analyser;
let dataArray; // Float32 array for dB values
let bufferLength;
let spectroRows = null;  // { key, bin }: the frequency bin each pixel row of the spectrogram shows (-1: none)
let spectroColumns = null;  // ImageData of the columns drawn last, reused while their number stays
let spectroColumnSeconds = 0;
let lastSpectroColumnTime = 0;

// Geolocation State
let geolocation = null;
let geoWatchId = null;
let geoFailed = false;     // the last request for the position failed (denied, timed out)

// Caching
let lastSpeciesList = null; // Cache for explore page filtering

/* ==========================================================================
   3. UTILITIES & STORAGE
   ========================================================================== */

const store = {
  get: (k, def) => localStorage.getItem(k) ?? def,
  getFloat: (k, def) => { const v = localStorage.getItem(k); return v === null ? def : parseFloat(v); },
  getBool: (k, def) => { const v = localStorage.getItem(k); return v === null ? def : v === "true"; },
  set: (k, v) => localStorage.setItem(k, v)
};

/**
 * The species name language for a browser locale (e.g. "de-AT" -> "de"), or for a
 * label language stored by an older version (BirdNET V2.4's, e.g. "en_us"); English
 * where BirdNET V3.0 has no names in it.
 */
function mapBrowserLangToLabelLang(locale) {
  if (!locale) return "en";
  if (SUPPORTED_LABEL_LANGS.includes(locale)) return locale;
  const l = locale.toLowerCase();
  if (l.startsWith("zh")) return "zh-CN";
  const base = l.split(/[-_]/)[0];
  if (base === "nb" || base === "nn") return "no";
  return SUPPORTED_LABEL_LANGS.includes(base) ? base : "en";
}

/**
 * Loads UI translations for the specified language.
 */
async function loadTranslations(lang) {
  try {
    const prefix = window.PATH_PREFIX || "/";
    const response = await fetch(`${prefix}locales/${lang}.json`);
    if (!response.ok) throw new Error(`Failed to load ${lang} translations`);
    translations = await response.json();
    currentUiLang = lang;
    store.set("bn_ui_lang", lang);
    updateUIText();
    if (document.getElementById("recordButton")) updateModelLines(); // their loading texts have numbers in them
    updateTestFileDisplay();
    renderModelInfo();
    updateBirdBoxSettings();

    // Re-render dynamic lists to apply new translations
    renderDetections(latestDetections);
    if (document.getElementById("exploreList")) renderExploreList();

    // Update selector if it exists
    const selector = document.getElementById("uiLangSelect");
    if (selector) selector.value = lang;
    
  } catch (e) {
    console.error("Translation load error:", e);
    // Fallback to English if not already English
    if (lang !== "en") loadTranslations("en");
  }
}

/**
 * Updates all elements with data-i18n attribute.
 */
function updateUIText() {
  document.querySelectorAll("[data-i18n]").forEach(el => {
    const key = el.getAttribute("data-i18n");
    if (translations[key]) {
      el.innerHTML = translations[key];
    }
  });
  
  // While the models load, the next progress update brings the numbers back
  // (Dynamic status updates will use the new translation map)
  if (!isListening && !detectorReady && document.getElementById("recordButton")) {
    updateStatus("status_loading");
  }
}

/**
 * Helper to get a translated string.
 */
function t(key, ...args) {
  let str = translations[key];
  if (!str) return "";
  args.forEach((arg, i) => {
    str = str.replace(`{${i}}`, arg);
  });
  return str;
}

/**
 * Updates the main status text with a translated string.
 */
function updateStatus(key, ...args) {
  const el = statusEl();
  if (el) {
    el.textContent = t(key, ...args);
    // Only set data-i18n if no args, to avoid overwriting dynamic text with static template
    if (args.length === 0) {
      el.setAttribute("data-i18n", key);
    } else {
      el.removeAttribute("data-i18n");
    }
  }
}

/* ==========================================================================
   4. USER SETTINGS (LOADED FROM STORAGE)
   ========================================================================== */

// Spectrogram
let spectroMinFreq = store.getFloat("bn_spec_min_freq", SPECTRO_MIN_FREQ_DEFAULT);
let spectroMaxFreq = store.getFloat("bn_spec_max_freq", SPECTRO_MAX_FREQ_DEFAULT);
// BirdNET Live's range: -80 to 0 dB of its spectrogram (Hann window, FFT not normalized) is
// -147.5 to -67.5 dB of the AnalyserNode's (Blackman window, divided by the FFT size), measured
// on recordings. The sliders go in steps of 5.
let spectroMinDb = store.getFloat("bn_spec_min_db", -145);
let spectroMaxDb = store.getFloat("bn_spec_max_db", -65);
// A range saved upside down (before v0.4.16 the sliders saved where they were dragged, not the
// value kept) colors all of the spectrogram: the defaults instead
if (!(spectroMaxDb - spectroMinDb >= 10)) { spectroMinDb = -145; spectroMaxDb = -65; }
let spectroDurationSec = store.getFloat("bn_spec_duration", SPECTRO_DEFAULT_DURATION_SEC);
let spectroAxisTicks = store.getFloat("bn_spec_axis_ticks", 9); 
let colormapName = store.get("bn_colormap", "viridis");
let colormapLut = SPECTRO_COLORMAPS.viridis; // 256 RGB colors (colormaps.js); updated in init

// Model & Detection
let currentLabelLang = mapBrowserLangToLabelLang(store.get("bn_lang", navigator.language));
let geoEnabled = store.getBool("bn_geo_enabled", true);
// BirdNET V3.0's scores mean something else than V2.4's: its settings start from BirdNET Live's defaults
let detectionThreshold = store.getFloat("bn_v3_threshold", 0.35);
if (!(detectionThreshold > 0 && detectionThreshold < 1)) detectionThreshold = 0.35; // Sanity check
let inputGain = store.getFloat("bn_input_gain", 1.0);
let sensitivity = store.getFloat("bn_sensitivity", 1.0);
let inferenceRate = store.getFloat("bn_inference_rate", 1.0);   // windows per second, 0.1-1 Hz
if (!(inferenceRate >= 0.1 && inferenceRate <= 1)) inferenceRate = 1.0;
let rumbleFilterFreq = store.getFloat("bn_rumble_freq", 200);
let geoThreshold = store.getFloat("bn_v3_geo_threshold", 0.03);
let birdboxEnabled = store.getBool("bn_birdbox_enabled", true); // BirdBox boxes on the spectrogram (on by default)
let birdboxConf = store.getFloat("bn_birdbox_conf", 0.15);  // BirdBox box confidence
let birdboxGap = store.getFloat("bn_birdbox_gap", 0.05);    // BirdBox phrase gap, seconds

/* ==========================================================================
   5. DOM ACCESSORS
   ========================================================================== */

const statusEl          = () => document.getElementById("statusText");
const recordButtonEl    = () => document.getElementById("recordButton");
const recordLabelTextEl = () => document.querySelector(".record-label-text");
const detectionsList    = () => document.getElementById("detectionsList");
const geoStatusEl       = () => document.getElementById("geoStatusText");
const geoCoordsEl       = () => document.getElementById("geoCoordsText");
const geoMainEl         = () => document.getElementById("geoMainStatus");
const birdboxMainEl     = () => document.getElementById("birdboxMainStatus");
const birdnetMainEl     = () => document.getElementById("birdnetMainStatus");
const birdboxStatusEl   = () => document.getElementById("birdboxStatusText");
const settingsToggleEl  = () => document.getElementById("settingsToggle");
const settingsDrawerEl  = () => document.getElementById("settingsDrawer");
const settingsOverlayEl = () => document.getElementById("settingsOverlay");

/* ==========================================================================
   6. INITIALIZATION (BOOT)
   ========================================================================== */

document.addEventListener("DOMContentLoaded", () => {
  updateColormap(colormapName);

  // Initialize Language
  const savedLang = store.get("bn_ui_lang");
  const browserLang = navigator.language.split("-")[0];
  const initialLang = savedLang || (["de", "en"].includes(browserLang) ? browserLang : "en");
  loadTranslations(initialLang);
  
  const isLive = !!document.getElementById("recordButton");
  const isExplore = !!document.getElementById("exploreList");

  // Only run if we are on Live or Explore pages
  if (!isLive && !isExplore) return;

  initDetector(isLive);
  setupSettingsToggle();
  initUIControls();

  if (isLive) {
    setupRecordButton();
    initSpectrogramCanvas(); // Initialize canvas size immediately to prevent layout shift
    initBirdBox();
    initTestFile();
    initResetSettings();
  }

  // Handle Geolocation Initialization
  if (geoEnabled) {
    getGeolocation();
  } else {
    updateGeoDisplay("status_geo_disabled", null);
    if (isExplore) renderExploreList(null);   // why there is no list, and the button to get one
  }
});

/* ==========================================================================
   7. DETECTION (BirdNET V3.0, js/birdnet/detector.js)
   ========================================================================== */

const detector = () => (detectorConnected ? window.BirdNETDetector : null);

/**
 * Connects the detection module once it has loaded. The Live page loads BirdNET V3.0
 * (about 65 MB, once; then from the cache), the geomodel (about 9 MB) and BirdBox
 * (about 19 MB), and can record once all three are there; Explore loads only the geomodel.
 */
function initDetector(isLive) {
  const connect = () => {
    const d = window.BirdNETDetector;
    if (!d || detectorConnected) return;
    detectorConnected = true;
    d.setThreshold(detectionThreshold);
    d.setSensitivity(sensitivity);
    d.setRate(inferenceRate);
    d.setGeoFilter(geoEnabled);
    d.onResult = onDetections;
    d.onAudio = (pcm) => { if (birdboxEnabled) birdBox()?.push(pcm); };
    d.onRateLowered = (rate) => {
      // As BirdNET Live does: the setting follows what the device can sustain
      inferenceRate = rate;
      store.set("bn_inference_rate", rate);
      const input = document.getElementById("inferenceRateRange");
      if (input) {
        input.value = rate;
        input.dispatchEvent(new Event("input"));
      }
    };
    d.setLabelLang(currentLabelLang).then(refreshSpeciesList, () => {});
    d.manifest().then((m) => { modelManifest = m; renderModelInfo(); }, () => {});
    if (geolocation) updateLocation();
    if (!isLive) {
      d.loadGeo().catch(() => {});
      return;
    }
    d.onStatus = (status) => {
      if (status.state === "loading") {
        // The models before this one are done, the ones after it still queued
        const at = MODEL_ORDER.indexOf(status.part);
        MODEL_ORDER.forEach((part, i) => {
          if (i < at) modelDownloads[part] = "done";
          else if (i === at) modelDownloads[part] = { loaded: status.loaded, total: status.total };
        });
      } else if (status.state === "ready") {
        MODEL_ORDER.forEach(part => { modelDownloads[part] = "done"; });
        detectorReady = true;
        if (!isListening) updateStatus("status_ready");
        const btn = recordButtonEl();
        if (btn) btn.disabled = false;
      } else if (status.state === "error") {
        downloadsFailed();
      }
      updateModelLines();
    };
    updateStatus("status_loading");
    d.load().catch(() => {});
  };
  if (window.BirdNETDetector) connect();
  else {
    window.addEventListener("birdnetdetector-ready", connect, { once: true });
    // The module did not load (offline before it was ever cached, or an old browser)
    window.addEventListener("load", () => {
      if (!detectorConnected) downloadsFailed();
    }, { once: true });
  }
}

/**
 * Each model's download on the Live page, in the order detector.load() fetches them:
 * "queued", { loaded, total } in bytes while it downloads, then "done" (or "error").
 * BirdNET, the first, starts as "loading" (downloaded, or started from the cache).
 * Until a model is done, its line under the status shows its download.
 */
const MODEL_ORDER = ["birdnet", "geo", "birdbox"];
const modelDownloads = { birdnet: "loading", geo: "queued", birdbox: "queued" };

/** A model line's text while its model downloads; null once it is done. */
function downloadText(part) {
  const state = modelDownloads[part];
  if (state === "queued" || state === "loading") return t(`main_${part}_${state}`);
  if (state && typeof state === "object") return t(`main_${part}_download`, formatMB(state.loaded, state.total), formatMB(state.total, state.total));
  return null;
}

/** A status line: a fixed text (translated again on a language change), or one with numbers. */
function setStatusLine(el, key, text) {
  if (!el || text === "") return;   // the translations are not loaded yet: keep the text there is
  if (text != null) {
    el.textContent = text;
    el.removeAttribute("data-i18n");
  } else {
    el.textContent = t(key) || el.textContent;
    el.setAttribute("data-i18n", key);
  }
}

function updateModelLines() {
  setStatusLine(birdnetMainEl(), modelDownloads.birdnet === "error" ? "main_birdnet_error" : "main_birdnet_active", downloadText("birdnet"));
  renderGeoMain();
  updateBirdBoxDisplay(birdboxStatus);
}

/** BirdNET could not load: its line says so; the others show their own state (BirdBox loads itself). */
function downloadsFailed() {
  modelDownloads.birdnet = "error";
  modelDownloads.geo = modelDownloads.birdbox = "done";
  updateStatus("status_worker_error");
  updateModelLines();
}

/** Megabytes for the loading line: whole ones, or one decimal for a file under 10 MB, in the app's language. */
function formatMB(bytes, total) {
  const digits = total < 10 * 1048576 ? 1 : 0;
  return new Intl.NumberFormat(currentUiLang, { minimumFractionDigits: digits, maximumFractionDigits: digits }).format(bytes / 1048576);
}

/**
 * Settings, Models: for each model its name, version, source (repository at the
 * pinned commit, linked to the file), file, SHA-256 of that file and download size,
 * from the models' manifest (scripts/fetch-models.mjs).
 */
let modelManifest = null;
function renderModelInfo() {
  const box = document.getElementById("modelInfo");
  if (!box || !modelManifest) return;
  const m = modelManifest;
  const models = [
    { icon: "bi-feather", info: m.v3, size: m.v3.model.size },
    { icon: "bi-geo-alt", info: m.geo, size: m.geo.model.size },
    { icon: "bi-bounding-box", info: m.birdbox, size: m.birdbox.model.size + m.birdbox.spectrogram.size },
  ];
  const el = (tag, cls, text) => {
    const node = document.createElement(tag);
    if (cls) node.className = cls;
    if (text != null) node.textContent = text;
    return node;
  };
  box.replaceChildren(...models.map(({ icon, info, size }) => {
    const card = el("div", "mb-3 p-3 bg-light rounded-3 small");
    const title = el("div", "fw-semibold mb-2");
    const i = el("i", `bi ${icon} me-1`);
    i.setAttribute("aria-hidden", "true");
    title.append(i, info.name);
    const list = el("dl");
    const row = (key, value) => {
      if (value == null) return;
      const dd = el("dd");
      dd.append(value);
      list.append(el("dt", null, t(key)), dd);
    };
    const src = info.source;
    row("lbl_model_version", info.version);
    if (src) {
      const link = el("a", null, `${src.repo.split("/").pop()} @ ${src.release || src.commit.slice(0, 7)}`);
      link.href = src.url;
      link.target = "_blank";
      link.rel = "noopener";
      row("lbl_model_source", link);
      row("lbl_model_file", el("code", null, src.file));
      row("lbl_model_sha256", el("code", null, src.sha256));
    }
    row("lbl_model_download", t("val_model_size", formatMB(size, size)));
    card.append(title, list);
    return card;
  }));
}

/** One analysed window: the list, the status line, and the species BirdBox may name boxes after. */
function onDetections({ detections, ms }) {
  if (!isListening) return;
  renderDetections(detections);
  updateStatus("status_listening_inference", Math.round(ms));
  birdBox()?.setHeard(detections.map(d => d.index));
}

/** The species list for Explore, with the location's scores. */
function refreshSpeciesList() {
  const d = detector();
  if (d && document.getElementById("exploreList")) renderExploreList(d.species());
}

/* ==========================================================================
   8. AUDIO ENGINE & INFERENCE LOOP
   ========================================================================== */

function setupRecordButton() {
  const btn = recordButtonEl();
  if (!btn) return;
  
  // Initially disable until model loads
  btn.disabled = true;

  // The pulse while listening (main.css) starts at the button's size and grows to
  // 0.75rem around it: the scale it starts at, for the button's size now (its label,
  // Start or Stop in the app's language, sets its width)
  if (window.ResizeObserver) {
    new ResizeObserver(() => {
      const w = btn.offsetWidth, h = btn.offsetHeight;
      if (!w || !h) return;
      const grow = 1.5 * (parseFloat(getComputedStyle(document.documentElement).fontSize) || 16);
      btn.style.setProperty("--pulse-sx", (w / (w + grow)).toFixed(4));
      btn.style.setProperty("--pulse-sy", (h / (h + grow)).toFixed(4));
    }).observe(btn, { box: "border-box" });
  }
  
  btn.addEventListener("click", async () => {
    if (!isListening) {
      await startListening();
    } else {
      stopListening();
    }
  });
}

// Each start counts up, and so does each stop. Starting waits for the microphone and the
// audio graph: a start that a stop (and maybe another start) came after in the meantime
// gives up there, and lets go of what it got after that stop, so only one graph runs.
let listenRun = 0;

// The microphone's audio reaches the page in chunks of 2048 samples, about 23 per second
// (audio-processor.js). When none has come for AUDIO_STALL_MS although the audio runs, or
// the microphone's track has ended, listening starts again with a new microphone stream.
// Seen in Chromium after the browser paused the audio for some 20 s: the microphone's node
// then gives nothing, though its track still says "live", and "Listening…" went on with
// no audio. When the new start brings no audio either, a second; then it stops and says so.
const AUDIO_STALL_MS = 3000;
const AUDIO_MAX_RESTARTS = 2;
let lastAudioAt = 0;
let audioWatchdog = 0;
let audioRestarts = 0;

async function startListening({ restart = false } = {}) {
  if (!detectorReady) {
    updateStatus("status_loading");
    return;
  }
  if (!restart) audioRestarts = 0;
  const run = ++listenRun, stale = () => run !== listenRun;
  try {
    isListening = true;
    
    // UI Updates
    const button = recordButtonEl();
    if (button) button.classList.add("recording");
    const label = recordLabelTextEl();
    if (label) {
      label.textContent = t("btn_stop");
      label.setAttribute("data-i18n", "btn_stop");
    }
    const spinner = document.getElementById("listeningIndicator");
    if (spinner) spinner.classList.remove("d-none");
    
    await requestWakeLock();
    if (stale()) return;

    let source;
    if (testFile) {
      // The file instead of the microphone: through the same graph, in real time, out loud
      const ctx = await newAudioContext();
      if (stale()) { ctx.close(); return; }
      audioContext = ctx;
      const buffer = await audioContext.decodeAudioData(testFile.data.slice(0));
      if (stale()) return;   // the stop closed the context
      const node = fileSource = source = audioContext.createBufferSource();
      node.buffer = buffer;
      node.connect(audioContext.destination);
      node.onended = () => {
        if (fileSource !== node || !isListening) return;
        stopListening();
        updateStatus("status_file_ended");
      };
    } else {
      updateStatus("status_requesting_mic");
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          channelCount: 1,
          sampleRate: SAMPLE_RATE,
          echoCancellation: false,
          noiseSuppression: false,
          autoGainControl: false
        }
      });
      if (stale()) { stream.getTracks().forEach(t => t.stop()); return; }
      currentStream = stream;
      const ctx = await newAudioContext();
      if (stale()) { ctx.close(); return; }   // the stop ended the stream
      audioContext = ctx;
      source = audioContext.createMediaStreamSource(currentStream);
    }

    if (!(await setupAudioGraph(source, stale))) return;
    fileSource?.start();
    if (!testFile) watchAudio(run);
    updateStatus("status_listening");
  } catch (e) {
    if (stale()) return;   // stopped while starting: nothing failed
    console.error(e);
    const failed = testFile ? "status_file_failed" : "status_mic_failed";
    stopListening(); // Cleanup UI state
    updateStatus(failed);
  }
}

async function newAudioContext() {
  const ctx = new AudioContext({ sampleRate: SAMPLE_RATE });
  // Resume if suspended (browser requirements)
  if (ctx.state === "suspended") await ctx.resume();
  return ctx;
}

/** The watchdog for start number `run` (see AUDIO_STALL_MS). */
function watchAudio(run) {
  clearInterval(audioWatchdog);
  lastAudioAt = performance.now();
  audioWatchdog = setInterval(() => {
    if (run !== listenRun || !isListening || !audioContext) { clearInterval(audioWatchdog); return; }
    if (document.hidden) return;   // listening stops then anyway (visibilitychange)
    if (audioContext.state !== "running") {
      // Paused by the browser or the system: try to go on, and count from when it runs
      audioContext.resume().catch(() => {});
      lastAudioAt = performance.now();
      return;
    }
    const ended = currentStream?.getAudioTracks().some(track => track.readyState === "ended");
    if (!ended && performance.now() - lastAudioAt < AUDIO_STALL_MS) return;
    restartListening(ended ? "the microphone ended" : `no audio for ${AUDIO_STALL_MS / 1000} s`);
  }, 1000);
}

async function restartListening(why) {
  clearInterval(audioWatchdog);
  stopListening();
  if (++audioRestarts > AUDIO_MAX_RESTARTS) {
    console.warn(`Audio: ${why}; stopped after ${AUDIO_MAX_RESTARTS} new starts`);
    updateStatus("status_mic_lost");
    return;
  }
  console.warn(`Audio: ${why}; starting again`);
  await startListening({ restart: true });
}

function stopListening() {
  listenRun++;   // a start still on its way gives up
  isListening = false;
  clearInterval(audioWatchdog);
  releaseWakeLock();
  
  // UI Updates
  const button = recordButtonEl();
  if (button) button.classList.remove("recording");
  const label = recordLabelTextEl();
  if (label) {
    label.textContent = t("btn_start");
    label.setAttribute("data-i18n", "btn_start");
  }
  const spinner = document.getElementById("listeningIndicator");
  if (spinner) spinner.classList.add("d-none");

  updateStatus("status_stopped");

  detector()?.stop();
  birdBox()?.stop();

  // Cleanup Audio
  if (fileSource) {
    const node = fileSource;
    fileSource = null;
    node.onended = null;
    try { node.stop(); } catch { /* not started */ }
    node.disconnect();
  }
  if (currentStream) {
    currentStream.getTracks().forEach(t => t.stop());
    currentStream = null;
  }
  if (workletNode) {
    workletNode.port.onmessage = null;
    workletNode.disconnect();
    workletNode = null;
  }
  if (gainNode) {
    gainNode.disconnect();
    gainNode = null;
  }
  if (highPassFilterNode) {
    highPassFilterNode.disconnect();
    highPassFilterNode = null;
  }
  if (audioContext) {
    stopSpectrogram();
    audioContext.close();
    audioContext = null;
  }
}

/**
 * The audio from `source` (microphone or test file) to the spectrogram, BirdNET and
 * BirdBox. False if listening cannot go on: the start became stale (`stale()`) while
 * the worklet loaded, or the browser has no AudioWorklet (its message stays).
 */
async function setupAudioGraph(source, stale) {
  // Create Gain Node (Hardware-like gain)
  gainNode = audioContext.createGain();
  gainNode.gain.value = inputGain;
  // Mono from here on: a stereo test file is mixed down (the microphone is mono already)
  gainNode.channelCount = 1;
  gainNode.channelCountMode = "explicit";
  
  // Create High-Pass Filter (Rumble Filter)
  highPassFilterNode = audioContext.createBiquadFilter();
  highPassFilterNode.type = "highpass";
  highPassFilterNode.frequency.value = rumbleFilterFreq;
  highPassFilterNode.Q.value = 0.707; // Butterworth

  // Connect Source -> Gain -> HighPass
  source.connect(gainNode);
  gainNode.connect(highPassFilterNode);

  // Start visualizer (Connect HighPass -> Spectrogram)
  startSpectrogram(highPassFilterNode);

  if (!audioContext.audioWorklet) {
    updateStatus("status_browser_old");
    return false;   // its message stays
  }

  // Use AudioWorklet for raw audio access (Replaces ScriptProcessor)
  try {
    const prefix = (window.PATH_PREFIX || "/");
    await audioContext.audioWorklet.addModule(prefix + "js/audio-processor.js");
    if (stale()) return false;   // the stop closed this graph; a newer start may have built its own

    workletNode = new AudioWorkletNode(audioContext, "audio-processor");

    // Handle audio data from the worklet
    workletNode.port.onmessage = (event) => {
      const input = event.data;
      lastAudioAt = performance.now();
      audioRestarts = 0;
      // BirdBox gets the detection's 32 kHz audio (onAudio, set in initDetector)
      detector()?.push(input);
    };

    // Connect Gain -> Worklet -> Destination
    // gainNode.connect(workletNode); // OLD
    highPassFilterNode.connect(workletNode);
    workletNode.connect(audioContext.destination);

    // BirdNET and BirdBox get the same audio (after gain and rumble filter)
    detector()?.start(audioContext.sampleRate);
    if (birdboxEnabled) startBirdBox();

  } catch (err) {
    if (stale()) return false;
    console.error("Failed to load AudioWorklet", err);
    updateStatus("status_audio_failed");
    return true;
  }
  return true;
}

/* ==========================================================================
   9. SPECTROGRAM VISUALIZATION
   ========================================================================== */

function initSpectrogramCanvas() {
  if (spectroCanvas) return;
  spectroCanvas = document.getElementById("liveSpectrogram");
  if (!spectroCanvas) return;

  // Create Axis Overlay if it doesn't exist
  if (!spectroAxisCanvas) {
    const parent = spectroCanvas.parentElement;
    if (parent) {
      parent.style.position = "relative"; // Ensure positioning context
      spectroAxisCanvas = document.createElement("canvas");
      spectroAxisCanvas.className = "spectro-axis-overlay";
      spectroAxisCanvas.style.position = "absolute";
      spectroAxisCanvas.style.top = "0";
      spectroAxisCanvas.style.left = "0";
      spectroAxisCanvas.style.pointerEvents = "none"; // Let clicks pass through
      spectroAxisCanvas.style.zIndex = "10"; // Above spectrogram
      parent.appendChild(spectroAxisCanvas);
      spectroAxisCtx = spectroAxisCanvas.getContext("2d");
    }
  }
  
  resizeSpectrogramCanvas();
  window.addEventListener("resize", resizeSpectrogramCanvas);
}

function resizeSpectrogramCanvas() {
  if (!spectroCanvas) return;
  const cssW = spectroCanvas.clientWidth || 600;
  const cssH = spectroCanvas.clientHeight || 220;
  // A resize that keeps the canvas's size (a phone's toolbar coming and going) changes nothing
  if (spectroCtx && cssW === spectroCanvas.width && cssH === spectroCanvas.height) return;

  // The picture so far, stretched to the new size: the canvas always shows the last
  // spectroDurationSec seconds from minFreq to maxFreq, so it still sits where its time
  // and frequency are, under BirdBox's boxes (before, a rotation left it at the old size
  // in a corner, and the boxes over black)
  let previous = null;
  if (spectroCtx && spectroCanvas.width && spectroCanvas.height) {
    previous = document.createElement("canvas");
    previous.width = spectroCanvas.width;
    previous.height = spectroCanvas.height;
    previous.getContext("2d").drawImage(spectroCanvas, 0, 0);
  }

  spectroCanvas.width = cssW;
  spectroCanvas.height = cssH;

  // Nothing reads its pixels back (a resize copies them with drawImage): the browser may
  // keep it on the GPU
  spectroCtx = spectroCanvas.getContext("2d");
  spectroCtx.fillStyle = "#000";
  spectroCtx.fillRect(0, 0, cssW, cssH);

  if (previous) spectroCtx.drawImage(previous, 0, 0, cssW, cssH);

  // Resize Axis Overlay (High DPI support)
  if (spectroAxisCanvas) {
    const dpr = window.devicePixelRatio || 1;
    // Set physical size based on DPR
    spectroAxisCanvas.width = Math.floor(cssW * dpr);
    spectroAxisCanvas.height = Math.floor(cssH * dpr);
    
    // Set CSS size to match layout
    spectroAxisCanvas.style.width = `${cssW}px`;
    spectroAxisCanvas.style.height = `${cssH}px`;
    
    // Scale context so drawing operations use CSS pixels
    spectroAxisCtx.scale(dpr, dpr);
    
    drawSpectrogramAxis();
  }

  spectroColumnSeconds = cssW > 0 ? spectroDurationSec / cssW : 0.05;
  lastSpectroColumnTime = audioContext ? audioContext.currentTime : 0;
}

function drawSpectrogramAxis() {
  if (!spectroAxisCtx || !spectroAxisCanvas) return;
  const ctx = spectroAxisCtx;
  // Use logical CSS dimensions for drawing
  const w = spectroAxisCanvas.clientWidth;
  const h = spectroAxisCanvas.clientHeight;

  ctx.clearRect(0, 0, w, h);
  
  // Background strip for legibility
  ctx.fillStyle = "rgba(0, 0, 0, 0.3)";
  ctx.fillRect(0, 0, 40, h);

  ctx.fillStyle = "rgba(255, 255, 255, 0.9)";
  ctx.font = "10px system-ui, -apple-system, sans-serif";
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";

  // As many steps as the setting asks for, but labels at least LABEL_GAP px apart: a low
  // spectrogram (a phone held sideways) gets fewer, which would overlap otherwise
  const LABEL_GAP = 20;
  const numSteps = Math.max(1, Math.min(spectroAxisTicks, Math.floor(h / LABEL_GAP)));
  const range = spectroMaxFreq - spectroMinFreq;

  for (let i = 0; i <= numSteps; i++) {
    const ratio = i / numSteps;
    const freq = spectroMinFreq + (range * ratio);
    // Canvas Y is inverted (0 is top/high freq); the edge ticks just inside the canvas
    const y = Math.min(h - 1, Math.max(1, Math.round(h - (ratio * h))));
    // The edge labels sit inside, above the bottom tick and below the top one; the others centred on theirs
    ctx.textBaseline = i === 0 ? "bottom" : i === numSteps ? "top" : "middle";
    ctx.fillText(`${(freq/1000).toFixed(1)}k`, 32, i === 0 ? y - 1 : i === numSteps ? y + 1 : y);
    
    // Tick mark
    ctx.fillStyle = "rgba(255,255,255,0.5)";
    ctx.fillRect(34, y, 6, 1);
    ctx.fillStyle = "rgba(255, 255, 255, 0.9)";
  }
}

function startSpectrogram(source) {
  initSpectrogramCanvas();
  if (!spectroCanvas) return;

  analyser = audioContext.createAnalyser();
  analyser.fftSize = SPECTRO_FFT_SIZE;
  analyser.smoothingTimeConstant = SPECTRO_SMOOTHING;
  source.connect(analyser);

  bufferLength = analyser.frequencyBinCount;
  dataArray = new Float32Array(bufferLength); // Use Float32 for dB

  lastSpectroColumnTime = audioContext.currentTime;
  if (!spectroColumnSeconds) {
    const w = spectroCanvas.width || 600;
    spectroColumnSeconds = spectroDurationSec / w;
  }
  if (!spectroAnimationId) {
    spectroAnimationId = requestAnimationFrame(drawSpectrogram);
  }
}

function stopSpectrogram() {
  if (spectroAnimationId) {
    cancelAnimationFrame(spectroAnimationId);
    spectroAnimationId = null;
  }
  if (analyser) {
    try { analyser.disconnect(); } catch (_) {}
    analyser = null;
  }
}

function updateColormap(name) {
  colormapLut = SPECTRO_COLORMAPS[name] || SPECTRO_COLORMAPS.magma;
}

/**
 * The frequency bin each pixel row shows, from startBin to endBin, for a canvas h pixels
 * high: bin i covers its rows from the top edge down (rounded outwards, so no row is left
 * out), and where two bins share a row, the higher one (drawn last before) shows.
 */
function spectrogramRows(h, startBin, endBin) {
  const key = `${h}:${startBin}:${endBin}`;
  if (spectroRows?.key === key) return spectroRows.bin;
  const bin = new Int32Array(h).fill(-1), binCount = endBin - startBin + 1;
  for (let i = startBin; i <= endBin; i++) {
    const relIndex = i - startBin;
    const yTop = Math.floor(h * (1 - (relIndex + 1) / binCount));
    const yBottom = Math.ceil(h * (1 - relIndex / binCount));
    for (let y = Math.max(0, yTop); y < Math.min(h, yBottom); y++) bin[y] = i;
  }
  spectroRows = { key, bin };
  return bin;
}

function drawSpectrogram() {
  spectroAnimationId = requestAnimationFrame(drawSpectrogram);
  if (!analyser || !audioContext) return;

  const w = spectroCanvas.width;
  const h = spectroCanvas.height;
  if (!w || !h) return;

  // Calculate scrolling
  if (!spectroColumnSeconds) {
    spectroColumnSeconds = spectroDurationSec / Math.max(1, w);
  }
  const audioNow = audioContext.currentTime;
  let columnsNeeded = Math.floor((audioNow - lastSpectroColumnTime) / spectroColumnSeconds);
  if (columnsNeeded <= 0) return;
  columnsNeeded = Math.min(columnsNeeded, w - 1);
  lastSpectroColumnTime += columnsNeeded * spectroColumnSeconds;

  analyser.getFloatFrequencyData(dataArray);

  // Shift canvas left
  spectroCtx.drawImage(
    spectroCanvas,
    columnsNeeded, 0, w - columnsNeeded, h,
    0, 0, w - columnsNeeded, h
  );

  // Frequency bin mapping
  const nyquist = SAMPLE_RATE / 2;
  const startBin = Math.max(0, Math.floor((spectroMinFreq / nyquist) * bufferLength));
  const endBin = Math.min(bufferLength - 1, Math.floor((spectroMaxFreq / nyquist) * bufferLength));
  const rowBin = spectrogramRows(h, startBin, endBin);

  // The new columns, all alike, as one image: each row's color looked up in the colormap's
  // table (colormaps.js), as the BirdNET website's spectrogram does, instead of a rectangle
  // per frequency bin, each with a color computed as text
  if (spectroColumns?.width !== columnsNeeded || spectroColumns.height !== h) {
    spectroColumns = spectroCtx.createImageData(columnsNeeded, h);
  }
  const px = spectroColumns.data, lut = colormapLut, range = spectroMaxDb - spectroMinDb;
  for (let y = 0; y < h; y++) {
    const i = rowBin[y];
    let r = 0, g = 0, b = 0;   // a row no bin covers stays black
    if (i >= 0) {
      // dB to 0..1, linear as in BirdNET Live, then to the table's 256 colors
      const norm = (dataArray[i] - spectroMinDb) / range;
      const k = 3 * (norm > 0 ? Math.min(255, Math.floor(norm * 256)) : 0);
      r = lut[k]; g = lut[k + 1]; b = lut[k + 2];
    }
    for (let c = 0, o = y * columnsNeeded * 4; c < columnsNeeded; c++, o += 4) {
      px[o] = r; px[o + 1] = g; px[o + 2] = b; px[o + 3] = 255;
    }
  }
  spectroCtx.putImageData(spectroColumns, w - columnsNeeded, 0);
}

/* ==========================================================================
   10. UI & RENDERING
   ========================================================================== */

function initUIControls() {
  // Geolocation Toggle
  const geoToggle = document.getElementById("geoToggle");
  if (geoToggle) {
    geoToggle.checked = geoEnabled;
    geoToggle.addEventListener("change", () => {
      geoEnabled = geoToggle.checked;
      store.set("bn_geo_enabled", geoEnabled);
      detector()?.setGeoFilter(geoEnabled);

      if (geoEnabled) {
        updateGeoDisplay("status_geo_requesting", null);
        getGeolocation();
      } else {
        geolocation = null;
        if (geoWatchId !== null) {
          navigator.geolocation.clearWatch(geoWatchId);
          geoWatchId = null;
        }
        updateGeoDisplay("status_geo_disabled", null);
        clearLocation();
        if (document.getElementById("exploreList")) renderExploreList(null);
        else renderDetections();
      }
    });
  }

  // Settings Sliders
  bindRange("geoThresholdRange", geoThreshold * 100, (v) => {
    geoThreshold = v / 100;
    store.set("bn_v3_geo_threshold", geoThreshold);
    if (document.getElementById("exploreList")) {
      renderExploreList(null); // Re-render cached list
    }
  }, (v) => `${Math.round(v)}%`);

  bindRange("durationRange", spectroDurationSec, (v) => {
    spectroDurationSec = v;
    if (spectroCanvas && spectroCanvas.width > 0) {
      spectroColumnSeconds = spectroDurationSec / spectroCanvas.width;
    }
  }, (v) => `${v}s`, "bn_spec_duration");

  bindRange("birdboxConfRange", birdboxConf * 100, (v) => {
    birdboxConf = v / 100;
    store.set("bn_birdbox_conf", birdboxConf);
    birdBox()?.setBoxes(birdboxConf, birdboxGap);
  }, (v) => `${Math.round(v)}%`);

  bindRange("birdboxGapRange", birdboxGap, (v) => {
    birdboxGap = v;
    store.set("bn_birdbox_gap", birdboxGap);
    birdBox()?.setBoxes(birdboxConf, birdboxGap);
  }, formatPhraseGap);

  bindRange("thresholdRange", detectionThreshold * 100, (v) => {
    detectionThreshold = v / 100;
    store.set("bn_v3_threshold", detectionThreshold);
    detector()?.setThreshold(detectionThreshold);
    renderDetections();
  }, (v) => `${Math.round(v)}%`);

  bindRange("inputGainRange", inputGain, (v) => {
    inputGain = v;
    // Apply gain immediately if listening
    if (gainNode) gainNode.gain.value = v;
  }, (v) => `${v.toFixed(1)}×`, "bn_input_gain");

  bindRange("rumbleFilterRange", rumbleFilterFreq, (v) => {
    rumbleFilterFreq = v;
    if (highPassFilterNode) highPassFilterNode.frequency.value = v;
  }, (v) => `${Math.round(v)} Hz`, "bn_rumble_freq");

  bindRange("sensitivityRange", sensitivity, (v) => {
    sensitivity = v;
    detector()?.setSensitivity(v);
  }, (v) => v.toFixed(1), "bn_sensitivity");

  bindRange("inferenceRateRange", inferenceRate, (v) => {
    inferenceRate = v;
    detector()?.setRate(v);
  }, (v) => `${v.toFixed(1)} Hz`, "bn_inference_rate");

  bindRange("minFreqRange", spectroMinFreq, (v) => {
    spectroMinFreq = Math.min(v, spectroMaxFreq - 100);
    drawSpectrogramAxis();
    return spectroMinFreq;
  }, (v) => `${Math.round(v)} Hz`, "bn_spec_min_freq");

  bindRange("maxFreqRange", spectroMaxFreq, (v) => {
    spectroMaxFreq = Math.max(v, spectroMinFreq + 100);
    drawSpectrogramAxis();
    return spectroMaxFreq;
  }, (v) => `${Math.round(v)} Hz`, "bn_spec_max_freq");

  bindRange("axisTicksRange", spectroAxisTicks, (v) => {
    spectroAxisTicks = v;
    drawSpectrogramAxis();
  }, (v) => `${v}`, "bn_spec_axis_ticks");

  bindRange("minDbRange", spectroMinDb, (v) => {
    spectroMinDb = Math.min(v, spectroMaxDb - 10);
    return spectroMinDb;
  }, (v) => `${v} dB`, "bn_spec_min_db");

  bindRange("maxDbRange", spectroMaxDb, (v) => {
    spectroMaxDb = Math.max(v, spectroMinDb + 10);
    return spectroMaxDb;
  }, (v) => `${v} dB`, "bn_spec_max_db");

  // Dropdowns
  const colormapSelect = document.getElementById("colormapSelect");
  if (colormapSelect) {
    colormapSelect.value = colormapName;
    colormapSelect.addEventListener("change", () => {
      colormapName = colormapSelect.value;
      store.set("bn_colormap", colormapName);
      updateColormap(colormapName);
    });
  }

  const uiLangSelect = document.getElementById("uiLangSelect");
  if (uiLangSelect) {
    uiLangSelect.value = currentUiLang;
    uiLangSelect.addEventListener("change", () => {
      loadTranslations(uiLangSelect.value);
    });
  }

  const langSelect = document.getElementById("labelLangSelect");
  if (langSelect) {
    langSelect.innerHTML = SUPPORTED_LABEL_LANGS
      .map(code => {
        const label = LANG_LABELS[code] || code;
        const sel = code === currentLabelLang ? " selected" : "";
        return `<option value="${code}"${sel}>${label}</option>`;
      })
      .join("");
    langSelect.addEventListener("change", () => {
      currentLabelLang = langSelect.value;
      store.set("bn_lang", currentLabelLang);
      latestDetections = [];
      renderDetections([]);
      birdBox()?.setLabelLang(currentLabelLang);
      detector()?.setLabelLang(currentLabelLang).then(refreshSpeciesList, () => {});
    });
  }
}

function bindRange(id, initialValue, onChange, format, storageKey) {
  const input = document.getElementById(id);
  const label = document.querySelector(`[id='${id.replace("Range", "Value")}']`);
  if (!input) return;
  if (typeof initialValue === "number") {
    input.value = initialValue;
  }
  const setLabel = (val) => {
    if (label) label.textContent = format ? format(val) : val;
  };
  setLabel(parseFloat(input.value));
  input.addEventListener("input", () => {
    // onChange may keep another value than the slider's (a minimum below its maximum): it
    // returns it, and the slider, its label and the store show that one
    const kept = onChange(parseFloat(input.value), input);
    const val = typeof kept === "number" ? kept : parseFloat(input.value);
    if (val !== parseFloat(input.value)) input.value = val;
    setLabel(val);
    if (storageKey) store.set(storageKey, val);
  });
}

function setupSettingsToggle() {
  const toggle = settingsToggleEl();
  const drawer = settingsDrawerEl();
  const overlay = settingsOverlayEl();
  const closeBtn = document.getElementById("settingsClose");
  const closeBtnBottom = document.getElementById("settingsCloseBottom");

  if (!toggle || !drawer) return;

  const setState = (open) => {
    // Manage focus to avoid "aria-hidden" violation
    if (!open) {
      // If closing and focus is inside, move it back to toggle
      if (drawer.contains(document.activeElement)) {
        toggle.focus();
      }
    }

    toggle.setAttribute("aria-expanded", open ? "true" : "false");
    drawer.setAttribute("aria-hidden", open ? "false" : "true");
    drawer.classList.toggle("open", open);
    document.body.classList.toggle("drawer-open", open);
    if (overlay) {
      overlay.classList.toggle("active", open);
      overlay.setAttribute("aria-hidden", open ? "false" : "true");
    }

    if (open) {
      // If opening, move focus to close button
      if (closeBtn) closeBtn.focus();
    }
  };

  setState(false);

  toggle.addEventListener("click", () => {
    const open = !drawer.classList.contains("open");
    setState(open);
  });

  if (overlay) overlay.addEventListener("click", () => setState(false));
  if (closeBtn) closeBtn.addEventListener("click", () => setState(false));
  if (closeBtnBottom) closeBtnBottom.addEventListener("click", () => setState(false));
  
  document.addEventListener("keydown", (evt) => {
    if (evt.key === "Escape") setState(false);
  });

  setupDrawerSwipe(drawer, overlay, () => setState(false));
}

/**
 * A swipe to the right closes the settings: the drawer follows the finger, and closes
 * when let go past 30% of its width or with a flick; otherwise it goes back. Not from a
 * slider, a dropdown or a text field (a slider moved to the right must not close it),
 * and not when the finger first moves up or down: that scrolls the settings.
 */
function setupDrawerSwipe(drawer, overlay, close) {
  const IGNORE = "input, select, textarea, [contenteditable]";
  let swipe = null;
  const reset = () => {
    drawer.style.transition = "";
    drawer.style.transform = "";
    if (overlay) {
      overlay.style.transition = "";
      overlay.style.opacity = "";
    }
  };
  drawer.addEventListener("touchstart", (e) => {
    swipe = null;
    if (e.touches.length !== 1 || !drawer.classList.contains("open") || e.target.closest(IGNORE)) return;
    const t = e.touches[0];
    swipe = { x: t.clientX, y: t.clientY, dx: 0, horizontal: null, recent: [] };
  }, { passive: true });
  drawer.addEventListener("touchmove", (e) => {
    if (!swipe || e.touches.length !== 1) return;
    const t = e.touches[0], dx = t.clientX - swipe.x, dy = t.clientY - swipe.y;
    if (swipe.horizontal === null) {
      if (Math.abs(dx) < 10 && Math.abs(dy) < 10) return;   // not yet clear which way
      swipe.horizontal = dx > 0 && Math.abs(dx) > 1.2 * Math.abs(dy);
      if (!swipe.horizontal) { swipe = null; return; }
      drawer.style.transition = "none";
      if (overlay) overlay.style.transition = "none";
    }
    swipe.dx = Math.max(0, dx);
    const now = performance.now();
    swipe.recent.push([now, swipe.dx]);
    while (swipe.recent.length > 2 && now - swipe.recent[0][0] > 100) swipe.recent.shift();   // the last 100 ms
    drawer.style.transform = `translateX(${swipe.dx}px)`;
    if (overlay) overlay.style.opacity = String(1 - swipe.dx / drawer.offsetWidth);
  }, { passive: true });
  drawer.addEventListener("touchend", () => {
    if (!swipe?.horizontal) { swipe = null; return; }
    const { dx, recent } = swipe;
    swipe = null;
    // A flick: over 0.5 px per ms to the right at the end
    const [t0, x0] = recent[0], [t1, x1] = recent[recent.length - 1];
    const flick = dx > 30 && t1 > t0 && (x1 - x0) / (t1 - t0) > 0.5;
    reset();   // with its transition back: from where the finger left it, closed or open
    if (dx > 0.3 * drawer.offsetWidth || flick) close();
  });
  drawer.addEventListener("touchcancel", () => {
    if (swipe?.horizontal) reset();
    swipe = null;
  });
}

/**
 * Renders the list of detected species (Live View).
 * Uses DOM diffing to prevent flickering of images.
 */
function renderDetections(pooled) {
  if (Array.isArray(pooled)) latestDetections = pooled;
  const container = detectionsList();
  if (!container) return;
  
  const useGeoFilter = geoEnabled && !!geolocation;
  // The detection's list is final (threshold, location filter, top 10); a higher
  // threshold set since the last window already applies
  const top = (latestDetections || []).filter(p => p.confidence >= detectionThreshold);

  // Empty State
  if (!top.length) {
    container.innerHTML = `
      <div class="col-12 text-center text-muted py-5">
        <i class="bi bi-soundwave fs-1 d-block mb-3 opacity-25"></i>
        <p>${t("msg_no_detections", Math.round(detectionThreshold * 100))}</p>
      </div>
    `;
    return;
  }

  // Clear empty state message if present
  if (container.querySelector(".text-center.text-muted")) {
    container.innerHTML = "";
  }

  // Diffing Strategy: Map existing cards by species key
  const existingCards = new Map();
  Array.from(container.children).forEach(child => {
    const key = child.dataset.species;
    if (key) existingCards.set(key, child);
  });

  const newKeys = new Set();

  top.forEach((p, index) => {
    const confPct = (p.confidence * 100).toFixed(1);
    const geoInfo = useGeoFilter && typeof p.geoscore === "number"
      ? t("lbl_geo_score", (p.geoscore * 100).toFixed(1))
      : "";
    const commonName = p.commonNameI18n || p.commonName || `Class ${p.index}`;
    const scientificName = p.scientificName || "";
    const key = scientificName || `idx-${p.index}`;
    const imgUrl = speciesImageUrl(scientificName);

    newKeys.add(key);
    let cardCol = existingCards.get(key);

    if (cardCol) {
      // UPDATE existing card (text only)
      const badge = cardCol.querySelector(".badge");
      if (badge) badge.textContent = `${confPct}%`;
      
      const geoDiv = cardCol.querySelector(".geo-info");
      if (geoDiv) {
        if (geoInfo) geoDiv.innerHTML = `<i class="bi bi-geo-alt me-1"></i>${geoInfo}`;
        else geoDiv.innerHTML = "";
      }
      container.appendChild(cardCol); // Re-order
    } else {
      // CREATE new card
      cardCol = document.createElement("div");
      cardCol.className = "col-md-6 col-lg-4 fade-in";
      cardCol.dataset.species = key;
      cardCol.innerHTML = `
        <div class="card h-100 border-0 shadow-sm overflow-hidden">
          <div class="d-flex h-100">
            <div class="flex-shrink-0 position-relative" style="width: 90px; background-color: #f8f9fa;">
              <img src="${imgUrl}"
                   alt="${commonName}"
                   loading="lazy"
                   style="width: 100%; height: 100%; object-fit: cover;"
                   onerror="${PHOTO_ONERROR}">
            </div>
            <div class="card-body py-2 px-3 flex-grow-1" style="min-width: 0;">
              <div class="d-flex justify-content-between align-items-start mb-1">
                <h6 class="card-title mb-0 fw-bold text-primary text-truncate me-2" style="min-width: 0; font-size: 0.95rem;" title="${commonName}">${commonName}</h6>
                <span class="badge bg-primary bg-opacity-10 text-primary border border-primary border-opacity-10 flex-shrink-0">
                  ${confPct}%
                </span>
              </div>
              ${scientificName ? `<div class="text-muted fst-italic small mb-2 text-truncate" style="font-size: 0.8rem;">${scientificName}</div>` : ""}
              <div class="small text-muted border-top pt-2 mt-1 geo-info">
                ${geoInfo ? `<i class="bi bi-geo-alt me-1"></i>${geoInfo}` : ""}
              </div>
              ${photoCreditHtml(p.photoCredit)}
            </div>
          </div>
        </div>
      `;
      container.appendChild(cardCol);
    }
  });

  // Remove old cards
  existingCards.forEach((node, key) => {
    if (!newKeys.has(key)) node.remove();
  });
}

/**
 * Explore without a location's scores. Geolocation off: what the list needs, and a
 * button that switches it on (the settings' switch, so it is stored the same way).
 * Waiting for the position or the geomodel: a spinner. The position failed: a button
 * to ask again.
 */
function renderExploreNoLocation(container) {
  if (geoEnabled && !geoFailed) {
    container.innerHTML = `
      <div class="col-12 text-center py-5 text-muted">
        <div class="spinner-border mb-3" role="status"></div>
        <p>${t("status_geo_requesting")}</p>
      </div>`;
    return;
  }
  const [msg, btn] = geoEnabled ? ["msg_explore_geo_failed", "btn_geo_retry"] : ["msg_explore_geo_disabled", "btn_enable_geo"];
  container.innerHTML = `
    <div class="col-12 text-center py-5 text-muted">
      <i class="bi bi-geo-alt-slash fs-1 d-block mb-3 opacity-25"></i>
      <p>${t(msg)}</p>
      <button type="button" class="btn btn-primary" id="exploreGeoBtn"><i class="bi bi-geo-alt me-1" aria-hidden="true"></i>${t(btn)}</button>
    </div>`;
  container.querySelector("#exploreGeoBtn").addEventListener("click", () => {
    const toggle = document.getElementById("geoToggle");
    if (toggle && !toggle.checked) {
      toggle.checked = true;
      toggle.dispatchEvent(new Event("change"));   // stores it and asks for the position
    } else {
      getGeolocation();   // on already: ask again
    }
    renderExploreList(null);
  });
}

/**
 * Renders the list of local species (Explore View).
 */
function renderExploreList(list) {
  if (list) lastSpeciesList = list;
  const sourceList = list || lastSpeciesList;

  const container = document.getElementById("exploreList");
  if (!container) return;
  // No scores for a location yet: why, and what to do
  if (!geoEnabled || !geoApplied) {
    renderExploreNoLocation(container);
    return;
  }
  if (!sourceList) return;

  const sorted = sourceList
    .filter(item => item.geoscore >= geoThreshold) 
    .sort((a, b) => b.geoscore - a.geoscore);

  container.innerHTML = "";
  
  if (sorted.length === 0) {
    container.innerHTML = `<div class="col-12 text-center text-muted py-5">${t("msg_explore_no_species", Math.round(geoThreshold * 100))}<br>${t("msg_explore_lower_threshold")}</div>`;
    return;
  }

  sorted.forEach(bird => {
    const scorePct = (bird.geoscore * 100).toFixed(1);
    const common = bird.commonNameI18n || bird.commonName;
    const imgUrl = speciesImageUrl(bird.scientificName);
    
    const col = document.createElement("div");
    col.className = "col-md-6 col-lg-4";
    col.innerHTML = `
      <div class="card h-100 border-0 shadow-sm overflow-hidden">
        <div class="d-flex h-100">
          <div class="flex-shrink-0 position-relative" style="width: 90px; background-color: #f8f9fa;">
            <img src="${imgUrl}"
                 alt="${common}"
                 loading="lazy"
                 style="width: 100%; height: 100%; object-fit: cover;"
                 onerror="${PHOTO_ONERROR}">
          </div>
          <div class="card-body py-2 px-3 flex-grow-1" style="min-width: 0;">
            <div class="d-flex justify-content-between align-items-start mb-1">
              <div class="overflow-hidden me-2">
                <h6 class="card-title mb-0 fw-bold text-dark text-truncate" style="font-size: 0.95rem;" title="${common}">${common}</h6>
                <div class="text-muted fst-italic small mt-1 text-truncate" style="font-size: 0.8rem;">${bird.scientificName}</div>
              </div>
              <span class="badge bg-light text-dark border flex-shrink-0">
                ${scorePct}%
              </span>
            </div>
            <div class="mt-3">
              <div class="progress" style="height: 4px;">
                <div class="progress-bar bg-success" role="progressbar" style="width: ${scorePct}%" aria-valuenow="${scorePct}" aria-valuemin="0" aria-valuemax="100"></div>
              </div>
            </div>
            ${photoCreditHtml(bird.photoCredit)}
          </div>
        </div>
      </div>
    `;
    container.appendChild(col);
  });
}

/* ==========================================================================
   11. GEOLOCATION
   ========================================================================== */

// Main page line for each geolocation state
const GEO_MAIN_KEYS = {
  status_geo_acquired: "main_geo_active",
  status_geo_disabled: "main_geo_off",
  status_geo_requesting: "main_geo_waiting",
  status_geo_waiting: "main_geo_waiting",
  status_geo_failed: "main_geo_failed",
  status_geo_unsupported: "main_geo_failed",
};

// Whether the geomodel's scores for the current location are in use (updateLocation)
let geoApplied = false;

// The last geolocation state (updateGeoDisplay), for the main page's line
let geoKey = "status_geo_waiting";

function updateGeoDisplay(key, coords) {
  const status = geoStatusEl();
  const coordsEl = geoCoordsEl();
  if (status) {
    status.textContent = t(key);
    status.setAttribute("data-i18n", key);
  }
  geoKey = key;
  renderGeoMain();
  if (coordsEl) {
    coordsEl.textContent = coords
      ? `${coords.lat.toFixed(4)}, ${coords.lon.toFixed(4)} (±${Math.round(coords.accuracy)}m)`
      : "—";
  }
}

/** The main page's geo line: the geomodel's download, then the filter's state. */
function renderGeoMain() {
  // With a location, the filter is only active once the geomodel has scored it
  const key = geoKey === "status_geo_acquired" && !geoApplied ? "main_geo_waiting" : GEO_MAIN_KEYS[geoKey];
  if (key) setStatusLine(geoMainEl(), key, downloadText("geo"));
}

function getGeolocation() {
  if (!navigator.geolocation) {
    geoFailed = true;
    updateGeoDisplay("status_geo_unsupported", null);
    return;
  }
  if (geoWatchId !== null) {
    navigator.geolocation.clearWatch(geoWatchId);
    geoWatchId = null;
  }
  updateGeoDisplay("status_geo_requesting", null);
  geoFailed = false;

  geoWatchId = navigator.geolocation.watchPosition(
    (pos) => {
      geoFailed = false;   // a position after an error before the first
      geolocation = {
        lat: pos.coords.latitude,
        lon: pos.coords.longitude,
        accuracy: pos.coords.accuracy,
        timestamp: pos.timestamp
      };
      updateGeoDisplay("status_geo_acquired", geolocation);
      updateLocation();
    },
    (err) => {
      // A watch reports a timeout when no new position came in time, as for a phone lying
      // still: the last position stays, and so does the location filter. Only a refusal,
      // or an error before any position, means there is none.
      if (geolocation && err.code !== 1 /* PERMISSION_DENIED */) {
        console.info(`Geolocation: ${err.message || `error ${err.code}`}; keeping the last position`);
        return;
      }
      console.warn("Geolocation error", err.code, err.message);
      geolocation = null;
      geoFailed = true;
      updateGeoDisplay("status_geo_failed", null);
      clearLocation();
      if (document.getElementById("exploreList")) renderExploreList(null);
    },
    {
      enableHighAccuracy: true,
      maximumAge: 15000,
      timeout: 20000
    }
  );
}

/** The geomodel's scores for the location and this week: the location filter, and Explore's list. */
async function updateLocation() {
  const d = detector();
  if (!d || !geolocation || !geoEnabled) return;
  const { lat, lon } = geolocation;
  try {
    await d.setLocation(lat, lon);
  } catch (e) {
    console.error("Geomodel:", e);
    return;
  }
  // The filter was switched off, or the position lost, while the geomodel ran
  if (!geoEnabled || !geolocation) {
    clearLocation();
  } else if (!geoApplied) {
    geoApplied = true;
    updateGeoDisplay("status_geo_acquired", geolocation);
  }
  refreshSpeciesList();
}

/** No location filter (switched off, or no position): until the geomodel scores a new location. */
function clearLocation() {
  geoApplied = false;
  detector()?.clearLocation();
}

/* ==========================================================================
   12. BIRDBOX (optional boxes on the spectrogram)
   The detection runs in js/birdbox/ (ES modules, loaded on the Live page
   only), which sets window.BirdBoxLive; this section connects it to the page.
   ========================================================================== */

let birdboxConnected = false;
let birdboxStatus = { state: "off" };

const birdBox = () => (birdboxConnected ? window.BirdBoxLive : null);

/**
 * Developer option: test with an audio file. Start then plays it instead of the
 * microphone. The file stays in memory for this page, and a line on the main page
 * says it is in use.
 */
function initTestFile() {
  const input = document.getElementById("testFileInput");
  if (!input) return;
  input.addEventListener("change", async () => {
    const file = input.files?.[0];
    if (isListening) stopListening();   // the next Start uses the new choice
    testFile = file ? { name: file.name, data: await file.arrayBuffer() } : null;
    updateTestFileDisplay();
  });
  // The sample soundscape, from the models folder (and the model cache after the first time)
  const sampleBtn = document.getElementById("testSampleBtn");
  const sampleError = document.getElementById("testSampleError");
  sampleBtn?.addEventListener("click", async () => {
    const d = detector();
    if (!d) return;
    sampleBtn.disabled = true;
    sampleError?.classList.add("d-none");
    try {
      const sample = await d.sample();
      if (isListening) stopListening();
      testFile = sample;
      input.value = "";
      updateTestFileDisplay();
    } catch (err) {
      console.warn("Sample soundscape:", err);
      sampleError?.classList.remove("d-none");
    } finally {
      sampleBtn.disabled = false;
    }
  });
  document.getElementById("testFileClear")?.addEventListener("click", () => {
    if (isListening) stopListening();
    testFile = null;
    input.value = "";
    updateTestFileDisplay();
  });
  updateTestFileDisplay();
}

/** Developer: every setting back to its default (the app's keys only; the models are in the cache storage). */
function initResetSettings() {
  document.getElementById("resetSettingsBtn")?.addEventListener("click", () => {
    if (!window.confirm(t("msg_reset_settings_confirm"))) return;
    if (isListening) stopListening();
    Object.keys(localStorage).filter(k => k.startsWith("bn_")).forEach(k => localStorage.removeItem(k));
    location.reload();
  });
}

function updateTestFileDisplay() {
  const name = testFile?.name || "";
  document.getElementById("testFileActive")?.classList.toggle("d-none", !testFile);
  const nameEl = document.getElementById("testFileName");
  if (nameEl) nameEl.textContent = name;
  document.getElementById("testFileMain")?.classList.toggle("d-none", !testFile);
  const main = document.getElementById("testFileMainText");
  if (main) main.textContent = testFile ? t("main_test_file", name) : "";
}

function initBirdBox() {
  const toggle = document.getElementById("birdboxToggle");
  if (toggle) {
    toggle.checked = birdboxEnabled;
    toggle.addEventListener("change", () => setBirdBoxEnabled(toggle.checked));
  }
  updateBirdBoxDisplay(birdboxStatus);
  updateBirdBoxSettings();
  // Links within the settings: to the BirdBox section, and back to its switch
  document.querySelectorAll(".settings-jump[data-jump]").forEach(link => {
    link.addEventListener("click", (e) => {
      const target = document.getElementById(link.dataset.jump);
      if (!target) return;
      e.preventDefault();
      target.scrollIntoView({ behavior: "smooth", block: "center" });
      if (target.matches("input")) target.focus({ preventScroll: true });
    });
  });

  const connect = () => {
    const bb = window.BirdBoxLive;
    if (!bb || birdboxConnected) return;
    birdboxConnected = true;
    bb.init({
      parent: spectroCanvas ? spectroCanvas.parentElement : null,
      view: spectrogramView,
      onStatus: updateBirdBoxDisplay,
    });
    bb.setLabelLang(currentLabelLang);
    bb.setBoxes(birdboxConf, birdboxGap);
    if (birdboxEnabled) {
      bb.enable();
      if (isListening && audioContext) startBirdBox(bb);
    }
  };
  if (window.BirdBoxLive) connect();
  else {
    window.addEventListener("birdboxlive-ready", connect, { once: true });
    // The module did not load (offline before it was ever cached, or an old browser)
    window.addEventListener("load", () => {
      if (!birdboxConnected && birdboxEnabled) updateBirdBoxDisplay({ state: "error", message: "" });
    }, { once: true });
  }
}

/** BirdBox starts listening, on the detection's audio at 32 kHz (detector.onAudio). */
function startBirdBox(bb = birdBox()) {
  const d = detector();
  if (bb && d) bb.start(d.sampleRate);
}

function setBirdBoxEnabled(on) {
  birdboxEnabled = on;
  store.set("bn_birdbox_enabled", on);
  updateBirdBoxSettings();
  const bb = birdBox();
  if (!bb) {
    updateBirdBoxDisplay(on ? { state: "error", message: "" } : { state: "off" });
    return;
  }
  if (on) {
    bb.enable();
    if (isListening && audioContext) startBirdBox(bb);
  } else {
    bb.disable();
  }
}

/** BirdBox's section in the settings: greyed out, with a note, while BirdBox is off. */
function updateBirdBoxSettings() {
  const fields = document.getElementById("birdboxSettingsFields");
  const note = document.getElementById("birdboxOffNote");
  if (fields) fields.disabled = !birdboxEnabled;
  if (note) note.hidden = birdboxEnabled;
  // The phrase gap's value has a word in it at 0 ("off"), in the app's language
  const gap = document.getElementById("birdboxGapValue");
  if (gap) gap.textContent = formatPhraseGap(birdboxGap);
}

function formatPhraseGap(v) {
  return v > 0 ? `${v.toFixed(2)} s` : (t("lbl_birdbox_gap_off") || "off");
}

/** The live spectrogram as BirdBox draws on it: its right edge is now. */
function spectrogramView() {
  if (!spectroCanvas) return null;
  // Its size in CSS pixels, which resizeSpectrogramCanvas gives its bitmap too: reading
  // clientWidth instead would make the browser bring styles and layout up to date first,
  // on every frame BirdBox draws
  const width = spectroCanvas.width;
  const height = spectroCanvas.height;
  return {
    width,
    height,
    secondsPerPx: spectroColumnSeconds || spectroDurationSec / Math.max(1, width),
    minFreq: spectroMinFreq,
    maxFreq: spectroMaxFreq,
    labelLeft: 42, // the frequency axis (drawSpectrogramAxis) takes the left 40 px
  };
}

/** BirdBox's state on the main page and in the settings. */
function updateBirdBoxDisplay(status) {
  birdboxStatus = status || { state: "off" };
  let key, text;
  switch (birdboxStatus.state) {
    case "loading":
      // A percentage only when BirdBox downloads by itself; starting from the cache, none
      if (birdboxStatus.pct > 0) {
        key = "main_birdbox_loading";
        text = t(key, birdboxStatus.pct);
      } else {
        key = "main_birdbox_starting";
      }
      break;
    case "ready":
    case "active":
      key = "main_birdbox_active";
      break;
    case "error":
      key = "main_birdbox_error";
      if (birdboxStatus.message) console.warn("BirdBox:", birdboxStatus.message);
      break;
    default:
      key = "main_birdbox_off";
  }
  // While the Live page downloads BirdBox's model with the others, the line shows that
  const download = downloadText("birdbox");
  for (const el of [birdboxMainEl(), birdboxStatusEl()]) setStatusLine(el, key, download ?? text);
}

/* ==========================================================================
   13. SYSTEM UTILITIES
   ========================================================================== */

// Wake Lock (Keep screen on while recording)
let wakeLock = null;
let wakeLockRequested = false;

async function requestWakeLock() {
  if (!('wakeLock' in navigator)) return;
  try {
    const lock = await navigator.wakeLock.request('screen');
    // One lock at a time: a start that was overtaken may get its lock after a newer one
    if (wakeLock && wakeLock !== lock) wakeLock.release().catch(() => {});
    wakeLock = lock;
    wakeLockRequested = true;
    lock.addEventListener('release', () => {
      if (wakeLock !== lock) return;
      wakeLock = null;
      wakeLockRequested = false;
    });
    if (!isListening) releaseWakeLock();   // stopped while it was requested
  } catch (e) {
    console.warn("Wake Lock request failed:", e);
  }
}

function releaseWakeLock() {
  if (wakeLock) {
    wakeLock.release().catch(()=>{});
    wakeLock = null;
    wakeLockRequested = false;
  }
}

// Lifecycle Management
document.addEventListener("visibilitychange", () => {
  if (document.visibilityState === "hidden" && isListening) {
    stopListening();
  }
});

window.addEventListener("pagehide", () => {
  if (isListening) {
    stopListening();
  }
});
