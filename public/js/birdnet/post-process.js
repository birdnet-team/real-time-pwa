/**
 * BirdNET V3.0 scores to the live detection list, as BirdNET Live does it in
 * its live mode (birdnet-team/birdnet-live-app, lib/features/inference/):
 *
 * - sensitivity (post_processor.dart applySensitivity)
 * - temporal pooling over the last windows, "adaptive_lme_peak", the app's
 *   default (inference_service.dart _postProcessOutput): log-mean-exp over at
 *   most 5 windows of the last 10 s, the score multipliers of labels known for
 *   false positives, a support gate (a species new to the list needs two
 *   windows at a support score, or one at 98 %), the threshold, the top 10,
 *   and each species' best recent window as its score
 * - the adaptive location filter, the app's default (species_filter.dart
 *   geoAdaptive, with geo_abundance.dart for its neutral occurrence)
 *
 * Pure functions and one class with the pooling state, no DOM: the tests run it in Node.
 */

/* ---------------- defaults: BirdNET Live's model_config.json ---------------- */

export const POOLING = {
  maxWindows: 5,
  alpha: 5.0,
  maxAgeSeconds: 10.0,
  minSupportWindows: 2,
  supportThresholdFraction: 0.6,
  supportThresholdFloor: 0.25,
  veryHighImmediateThreshold: 0.98,
};
export const TOP_K = 10;
export const DEFAULT_THRESHOLD = 0.35;      // BirdNET Live's confidence threshold
export const DEFAULT_GEO_THRESHOLD = 0.03;  // the geomodel's threshold (Explore)

const sigmoid = x => (x >= 20 ? 1 : x <= -20 ? 0 : 1 / (1 + Math.exp(-x)));

/** Sensitivity shifts a score's logit by (sensitivity - 1) x 5; 1.0 leaves it. */
export function applySensitivity(p, sensitivity) {
  if (sensitivity === 1) return p;
  const pp = Math.min(1 - 1e-7, Math.max(1e-7, p));
  return sigmoid(Math.log(pp / (1 - pp)) + (sensitivity - 1) * 5);
}

function sensitized(scores, sensitivity) {
  if (sensitivity === 1) return scores;
  const out = new Float32Array(scores.length);
  for (let i = 0; i < scores.length; i++) out[i] = applySensitivity(scores[i], sensitivity);
  return out;
}

/** Log-mean-exp of each class over the windows: between their mean (alpha 0) and their max (alpha large). */
export function logMeanExp(windows, alpha = POOLING.alpha) {
  if (!windows.length) return new Float32Array(0);
  if (windows.length === 1) return Float32Array.from(windows[0]);
  const n = windows[0].length, out = new Float32Array(n);
  for (let c = 0; c < n; c++) {
    let sum = 0;
    for (const w of windows) sum += Math.exp(alpha * w[c]);
    out[c] = Math.log(sum / windows.length) / alpha;
  }
  return out;
}

/** The score a window must reach to support a species: 60 % of the threshold, at least 0.25. */
export function supportThreshold(threshold, p = POOLING) {
  return Math.min(1, Math.max(p.supportThresholdFloor, threshold * p.supportThresholdFraction));
}

/**
 * The pooling state of one listening session. push() takes the scores of each
 * window, in order, and returns the detections: [{ index, confidence }], best first.
 */
export class Pooler {
  constructor(params = POOLING) {
    this.p = params;
    this.recent = [];          // { t: window start in seconds, scores: raw }
    this.confirmed = new Set();   // the species of the last list: the support gate lets them stay
  }

  reset() {
    this.recent = [];
    this.confirmed.clear();
  }

  /**
   * @param {Float32Array} raw  the model's scores for one window
   * @param {number} t  the window's start, in seconds of the session
   * @param {{ threshold: number, sensitivity?: number, multipliers?: Float32Array, topK?: number }} opts
   */
  push(raw, t, { threshold, sensitivity = 1, multipliers = null, topK = TOP_K }) {
    const p = this.p;
    this.recent.push({ t, scores: raw });
    while (this.recent.length > p.maxWindows) this.recent.shift();
    const windows = this.recent
      .filter(w => t - w.t >= 0 && t - w.t <= p.maxAgeSeconds)
      .map(w => sensitized(w.scores, sensitivity));

    const pooled = logMeanExp(windows, p.alpha);
    if (multipliers) for (let i = 0; i < pooled.length; i++) pooled[i] *= multipliers[i];

    // Support gate: a species not on the last list needs support in enough windows
    const support = supportThreshold(threshold, p), latest = windows[windows.length - 1];
    const passes = i => {
      if (p.minSupportWindows <= 1 || this.confirmed.has(i)) return true;
      if (latest[i] >= p.veryHighImmediateThreshold) return true;
      let n = 0;
      for (const w of windows) if (w[i] >= support && ++n >= p.minSupportWindows) return true;
      return false;
    };

    let found = [];
    for (let i = 0; i < pooled.length; i++) {
      if (pooled[i] > 0 && pooled[i] >= threshold && passes(i)) found.push({ index: i, confidence: pooled[i] });
    }
    found.sort((a, b) => b.confidence - a.confidence);
    found = found.slice(0, topK);

    // Each species is shown with its best recent window (after the multipliers)
    for (const d of found) {
      let peak = d.confidence;
      for (const w of windows) {
        const s = w[d.index] * (multipliers ? multipliers[d.index] : 1);
        if (s > peak) peak = s;
      }
      d.confidence = Math.min(1, Math.max(0, peak));
    }
    found.sort((a, b) => b.confidence - a.confidence);

    this.confirmed = new Set(found.map(d => d.index));
    return found;
  }
}

/* ---------------- location ---------------- */

/** The geomodel's week, 1-48: four weeks to the month, as BirdNET Live counts them. */
export function geoWeek(date = new Date()) {
  return date.getMonth() * 4 + Math.min(3, Math.floor((date.getDate() - 1) / 7)) + 1;
}

const ABUNDANCE_INCLUSION = 0.03;
const SHARE_ABUNDANT = 0.08;
const FLOOR_ABUNDANT = 0.20;

/**
 * The lowest location score of an "abundant" species here: the top 8 % of the
 * species the geomodel expects (from 3 %), at least 0.20. With none, 0.7.
 */
export function abundantFrom(geoScores) {
  const sorted = [];
  for (const v of geoScores) if (v >= ABUNDANCE_INCLUSION) sorted.push(v);
  if (!sorted.length) return 0.7;
  sorted.sort((a, b) => b - a);
  const rank = Math.min(sorted.length, Math.max(1, Math.ceil(SHARE_ABUNDANT * sorted.length))) - 1;
  return Math.max(FLOOR_ABUNDANT, sorted[rank]);
}

const IMMUNITY = 0.99, SHAPE = 1.1, NEUTRAL_CAP = 0.90, EPS = 1e-9;
const logit = x => {
  const c = Math.min(1 - EPS, Math.max(EPS, x));
  return Math.log(c / (1 - c));
};

/**
 * BirdNET Live's adaptive location filter: a detection's evidence is its score's
 * logit plus how much likelier than an abundant species the location makes it,
 * weighted less the surer the audio is (not at all from 99 %). It stays if the
 * evidence reaches the threshold's logit. Sound classes are not filtered.
 *
 * @param {{index:number, confidence:number}[]} detections
 * @param {(index:number) => number|undefined} geoScore  the location score of a label, undefined if unknown
 * @param {number} neutral  abundantFrom(all location scores), capped at 0.9 here
 * @param {(index:number) => boolean} isSound
 */
export function adaptiveGeoFilter(detections, geoScore, neutral, threshold, isSound) {
  const neutralOcc = Math.min(neutral, NEUTRAL_CAP);
  const t = Math.min(0.9, Math.max(0.01, threshold));
  const lt = logit(t), li = logit(IMMUNITY), ln = logit(neutralOcc), span = li - lt;
  return detections.filter(d => {
    if (isSound(d.index) || d.confidence >= IMMUNITY) return true;
    const geo = geoScore(d.index) ?? neutralOcc;
    const lc = logit(d.confidence);
    const ramp = Math.min(1, Math.max(0, (li - lc) / span));
    return lc + Math.pow(ramp, SHAPE) * (logit(geo) - ln) >= lt;
  });
}

/* ---------------- inference rate ---------------- */

export const RATE = {
  min: 0.1,                // Hz: the slider's first step, and the floor of the automatic downshift
  max: 1.0,                // Hz: the slider's last step, BirdNET Live's live-mode default
  downshiftStep: 0.3,      // Hz lowered each time the model cannot keep up
  lateWindowsBeforeDownshift: 3,
};

/** One step below `rate`, on the 0.1 Hz grid, never below the floor. */
export function loweredRate(rate) {
  const tenths = Math.round((rate - RATE.downshiftStep) * 10);
  return Math.max(Math.round(RATE.min * 10), tenths) / 10;
}
