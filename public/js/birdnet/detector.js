/**
 * BirdNET V3.0 live detection, as BirdNET Live runs it in its live mode
 * (birdnet-team/birdnet-live-app, lib/features/inference/ and lib/features/live/):
 *
 * - The microphone's audio is converted to 32 kHz as it arrives and kept for
 *   KEEP_SECONDS.
 * - A 3 s window is analysed each time the audio has moved on by one hop: one
 *   second at the default rate of 1 Hz (realtime_inference_scheduler.dart). The
 *   windows come in order; when the model runs a whole hop behind for three
 *   windows in a row, each later than the last, after cycles that took a hop or
 *   longer, the rate drops by 0.3 Hz, down to 0.1 Hz (inference_window_driver.dart).
 * - Each window's scores go through post-process.js: sensitivity, pooling, score
 *   multipliers, support gate, threshold, top 10, then the adaptive location filter.
 * - The geomodel (BirdNET+ Geomodel V4.0) scores how often each species is
 *   encountered at the location and week, for the filter and for Explore.
 *
 * BirdNET V3.0 runs in one worker, shared with BirdBox (birdbox/v3-service.js),
 * and the geomodel in a small one of its own.
 *
 * The page (app.js, a classic script) uses it through window.BirdNETDetector.
 */
import { fetchAsset, fetchJson, getManifest, isCached } from '../birdbox/model-store.js';
import { OrtPool } from '../birdbox/ort-pool.js';
import { StreamConverter } from '../birdbox/resample.js';
import { v3, SR } from '../birdbox/v3-service.js';
import { catalog } from '../birdbox/species.js';
import { Pooler, RATE, abundantFrom, adaptiveGeoFilter, geoWeek, loweredRate } from './post-process.js';

const WINDOW_SECONDS = 3;
const WINDOW = WINDOW_SECONDS * SR;
const KEEP_SECONDS = 30;          // audio kept: windows that fall further behind are skipped
const PRIORITY = 10;              // before BirdBox's boxes (5) in the shared worker
const MIN_DELAY_MS = 20;          // a cycle takes at least this long (BirdNET Live's shortest wakeup)
const RETRY_MS = 2000;            // after a failed window, wait this long

class Detector {
  constructor() {
    this.status = { state: 'idle' };
    this.onStatus = null;      // (status) => void
    this.onResult = null;      // ({ detections, ms }) => void
    this.onRateLowered = null; // (rate) => void
    this.onAudio = null;       // (pcm) => void: the audio as converted to 32 kHz, for BirdBox
    this.sampleRate = SR;      // onAudio's
    this.threshold = 0.35;
    this.sensitivity = 1;
    this.rate = RATE.max;
    this.geoFilter = true;
    this.geo = null;           // { scores: Float32Array by label index (NaN: unknown), neutral }
    this.session = null;
    this.loading = null;
    this.geoLoading = null;
    this.geoPool = null;
  }

  _setStatus(status) {
    this.status = status;
    this.onStatus?.(status);
  }

  /* ---------------- models ---------------- */

  /**
   * BirdNET V3.0, then the geomodel, with their labels: downloaded (or restored from
   * the cache) and started; then BirdBox's model, downloaded into the cache only (its
   * worker starts when BirdBox is switched on). Status while downloading: { state:
   * 'loading', part: 'birdnet' | 'geo' | 'birdbox', loaded, total } in bytes. The
   * geomodel and BirdBox come along even while their switches are off, so switching
   * them on later is instant and also works offline.
   */
  load() {
    if (!this.loading) {
      const progress = (part, size) => p => {
        if (!p.cached) this._setStatus({ state: 'loading', part, loaded: p.loaded, total: p.total || size });
      };
      // Set at once: loadGeo() waits for it, so a location that arrives early does not
      // start the geomodel's download alongside BirdNET's
      const birdnet = this.birdnetStep = (async () => {
        const m = await getManifest();
        // From the cache, BirdNET only starts: no "0 of 65 MB" then
        if (!(await isCached(m.v3.model))) this._setStatus({ state: 'loading', part: 'birdnet', loaded: 0, total: m.v3.model.size });
        await catalog.load();
        await v3.ensure(progress('birdnet', m.v3.model.size));
      })();
      const run = this.loading = (async () => {
        await birdnet;
        const m = await getManifest();
        // The same download as loadGeo's (model-store shares it), with its progress
        await fetchAsset(m.geo.model, progress('geo', m.geo.model.size));
        await this.loadGeo();
        // BirdBox's two files, one after the other, as one download
        const parts = [m.birdbox.spectrogram, m.birdbox.model];
        const total = parts.reduce((sum, e) => sum + e.size, 0), report = progress('birdbox', total);
        let done = 0;
        for (const entry of parts) {
          await fetchAsset(entry, p => report({ ...p, loaded: done + p.loaded, total }));
          done += entry.size;
        }
        this._setStatus({ state: 'ready' });
      })();
      run.catch(err => {
        if (this.loading === run) this.loading = null;
        console.error('BirdNET:', err);
        this._setStatus({ state: 'error', message: err.message });
      });
    }
    return this.loading;
  }

  /** The geomodel and the labels (Explore needs no more); on the Live page, after BirdNET (load). */
  loadGeo() {
    if (!this.geoLoading) {
      const run = this.geoLoading = (async () => {
        await this.birdnetStep?.catch(() => {});
        const m = (await getManifest()).geo;
        const [model, index] = await Promise.all([fetchAsset(m.model), fetchJson(m.index), catalog.load()]);
        const pool = new OrtPool({ name: 'birdnet-geo', size: 1 });
        await pool.start(model, { input: m.input, output: m.output, sessionConfig: m.sessionConfig });
        this.geoPool = pool;
        this.geoIndex = index;
      })();
      run.catch(err => {
        if (this.geoLoading === run) this.geoLoading = null;
        console.error('BirdNET geomodel:', err);
      });
    }
    return this.geoLoading;
  }

  /** The location's (and this week's) chance of each species; until then and after clearLocation(), no filter. */
  async setLocation(lat, lon, date = new Date()) {
    await this.loadGeo();
    const r = await this.geoPool.run('run', { data: Float32Array.from([lat, lon, geoWeek(date)]), dims: [1, 3] });
    // The geomodel knows more species than BirdNET (-1): only BirdNET's count, also for
    // what an abundant species scores here, as on BirdNET Live's build pruned to them
    const scores = new Float32Array(catalog.count).fill(NaN), own = [];
    this.geoIndex.forEach((label, k) => {
      if (label < 0) return;
      scores[label] = r.scores[k];
      own.push(r.scores[k]);
    });
    this.geo = { scores, neutral: abundantFrom(own) };
  }

  clearLocation() {
    this.geo = null;
  }

  /**
   * The sample soundscape, for the developer option that tests with a file: its name
   * and bytes, checked and kept in the model cache like the models.
   */
  async sample() {
    const m = await getManifest();
    return { name: m.sample.file.path.split('/').pop(), data: await fetchAsset(m.sample.file) };
  }

  /** The models' manifest: names, versions, sources and sizes (the settings list them). */
  manifest() {
    return getManifest();
  }

  /** Every species with its location score (null without a location), in the label language. */
  species() {
    if (!catalog.count) return [];
    const sound = catalog.classes.indexOf('Sound');
    const list = [];
    for (let i = 0; i < catalog.count; i++) {
      if (catalog.cls[i] === sound) continue;
      const g = this.geo ? this.geo.scores[i] : NaN;
      list.push(this._describe(i, { geoscore: Number.isNaN(g) ? null : g }));
    }
    return list;
  }

  _describe(index, extra) {
    return {
      index,
      scientificName: catalog.sci[index],
      commonName: catalog.en[index],
      commonNameI18n: catalog.name(index),
      isSound: catalog.cls[index] === catalog.classes.indexOf('Sound'),
      photoCredit: catalog.credit(index),
      ...extra,
    };
  }

  /** Common names in the app's label language. */
  setLabelLang(lang) {
    return catalog.setLabelLang(lang);
  }

  /* ---------------- settings ---------------- */

  setThreshold(v) { if (v > 0 && v < 1) this.threshold = v; }
  setSensitivity(v) { if (v > 0) this.sensitivity = v; }
  setGeoFilter(on) { this.geoFilter = !!on; }

  /** Windows per second (0.1-1 Hz). The next window is due one hop after the last. */
  setRate(rate) {
    if (!(rate >= RATE.min && rate <= RATE.max)) return;
    this.rate = rate;
    const s = this.session;
    if (!s) return;
    s.hop = Math.round(SR / rate);
    if (s.written > s.nextEnd) s.nextEnd = s.written;
    s.lateTakes = 0;
  }

  /* ---------------- listening ---------------- */

  /** Listening starts, with audio at `sampleRate`, which push() hands in as it comes. */
  start(sampleRate) {
    this.stop();
    this.session = {
      converter: new StreamConverter(sampleRate, SR),
      ring: new Float32Array(KEEP_SECONDS * SR), written: 0,
      hop: Math.round(SR / this.rate), nextEnd: WINDOW,
      pooler: new Pooler(), busy: false, retryAt: 0,
      lateTakes: 0, prevLate: 0, lastCycleMs: null,
    };
  }

  stop() {
    if (!this.session) return;
    this.session = null;
    v3.cancel('detect');
  }

  /** Audio as it arrives, at the sample rate given to start(). */
  push(pcm) {
    const s = this.session;
    if (!s) return;
    const out = s.converter.process(pcm);
    const n = s.ring.length;
    for (let i = 0, w = s.written % n; i < out.length; i++, w = (w + 1) % n) s.ring[w] = out[i];
    s.written += out.length;
    this._pump(s);
    // BirdBox needs the same 32 kHz audio: converted once for both, as in the BirdNET website
    if (out.length) this.onAudio?.(out);
  }

  /** Samples from..to-1 (to - from <= the ring's length) of the session's 32 kHz audio. */
  _read(s, from, to) {
    const n = s.ring.length, out = new Float32Array(to - from);
    for (let i = from, k = 0; i < to; i++, k++) out[k] = s.ring[i % n];
    return out;
  }

  /** The next window, once its audio is in and the model is free. */
  _pump(s) {
    if (s.busy || this.session !== s || !v3.pool || performance.now() < s.retryAt) return;
    // Windows whose audio is already gone are skipped, not replaced by newer audio
    const oldest = s.written - s.ring.length;
    while (s.nextEnd - WINDOW < oldest) s.nextEnd += s.hop;
    if (s.written < s.nextEnd) return;
    const end = s.nextEnd, start = end - WINDOW;
    s.nextEnd += s.hop;
    this._trackBacklog(s, s.written - end);
    this._run(s, start, this._read(s, start, end));
  }

  /**
   * Lower the rate once the schedule has fallen behind for good: a whole hop late,
   * three windows in a row, each later than the last, after cycles that each took a
   * hop or longer (so a backlog that something else caused does not count).
   */
  _trackBacklog(s, late) {
    const growing = late >= s.prevLate;
    s.prevLate = late;
    const slow = s.lastCycleMs != null && s.lastCycleMs * SR / 1000 >= s.hop;
    if (late < s.hop || !growing || !slow) { s.lateTakes = 0; return; }
    if (++s.lateTakes < RATE.lateWindowsBeforeDownshift) return;
    s.lateTakes = 0;
    const lowered = loweredRate(this.rate);
    if (lowered >= this.rate) return;
    console.info(`BirdNET: analysis ran ${(late / SR).toFixed(1)} s behind the microphone; lowering the rate from ${this.rate} to ${lowered} Hz`);
    this.setRate(lowered);
    this.onRateLowered?.(lowered);
  }

  async _run(s, start, audio) {
    s.busy = true;
    const t0 = performance.now();
    let scores;
    try {
      scores = await v3.scoreWindow(audio, { gen: 'detect', priority: PRIORITY });
    } catch (err) {
      if (this.session !== s || err.cancelled) return;
      console.error('BirdNET:', err);
      s.busy = false;
      s.retryAt = performance.now() + RETRY_MS;
      setTimeout(() => this._pump(s), RETRY_MS + 10);
      return;
    }
    if (this.session !== s) return;
    const ms = performance.now() - t0;
    s.lastCycleMs = ms + MIN_DELAY_MS;
    this.onResult?.({ detections: this._detections(s, scores, start / SR), ms });
    s.busy = false;
    this._pump(s);
  }

  /** One window's scores to the list: pooled with the windows before, filtered by the location. */
  _detections(s, scores, t) {
    let found = s.pooler.push(scores, t, { threshold: this.threshold, sensitivity: this.sensitivity, multipliers: catalog.factor });
    const sound = catalog.classes.indexOf('Sound'), isSound = i => catalog.cls[i] === sound;
    const geo = this.geo;
    if (geo) {
      if (this.geoFilter) found = adaptiveGeoFilter(found, i => (Number.isNaN(geo.scores[i]) ? undefined : geo.scores[i]), geo.neutral, this.threshold, isSound);
      // Only species both models know (BirdNET Live does this whatever the filter)
      found = found.filter(d => isSound(d.index) || !Number.isNaN(geo.scores[d.index]));
    }
    return found.map(d => this._describe(d.index, {
      confidence: d.confidence,
      geoscore: geo && !Number.isNaN(geo.scores[d.index]) ? geo.scores[d.index] : null,
    }));
  }
}

const detector = new Detector();
window.BirdNETDetector = detector;
window.dispatchEvent(new Event('birdnetdetector-ready'));
