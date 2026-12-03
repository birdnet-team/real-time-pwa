/**
 * The detection list's post-processing (public/js/birdnet/post-process.js), against
 * what BirdNET Live's code gives for the same scores.
 */
import test from 'node:test';
import assert from 'node:assert/strict';
import {
  Pooler, abundantFrom, adaptiveGeoFilter, applySensitivity, geoWeek, logMeanExp, loweredRate, supportThreshold,
} from '../public/js/birdnet/post-process.js';

const close = (a, b, eps = 1e-6) => assert.ok(Math.abs(a - b) < eps, `${a} != ${b}`);
const scores = (n, set) => { const s = new Float32Array(n); for (const [i, v] of Object.entries(set)) s[i] = v; return s; };

test('sensitivity shifts the logit by (s - 1) x 5', () => {
  assert.equal(applySensitivity(0.3, 1), 0.3);
  close(applySensitivity(0.5, 1.2), 1 / (1 + Math.exp(-1)));
  close(applySensitivity(0.5, 0.8), 1 / (1 + Math.exp(1)));
});

test('log-mean-exp lies between the mean and the max', () => {
  const pooled = logMeanExp([Float32Array.of(0, 0.2), Float32Array.of(1, 0.2)], 5);
  close(pooled[0], Math.log((1 + Math.exp(5)) / 2) / 5, 1e-6);
  close(pooled[1], 0.2, 1e-6);
  assert.deepEqual([...logMeanExp([Float32Array.of(0.4)])], [Float32Array.of(0.4)[0]]);
});

test('support threshold: 60 % of the threshold, at least 0.25', () => {
  assert.equal(supportThreshold(0.35), 0.25);
  close(supportThreshold(0.8), 0.48);
});

test('a new species needs two supporting windows, or one at 98 %', () => {
  const p = new Pooler(), opts = { threshold: 0.35 };
  assert.deepEqual(p.push(scores(4, { 1: 0.6, 2: 0.99 }), 0, opts).map(d => d.index), [2]);
  // Window 2: species 1 has two windows at >= 0.25 now
  const second = p.push(scores(4, { 1: 0.6, 2: 0.99 }), 1, opts);
  assert.deepEqual(second.map(d => d.index), [2, 1]);
});

test('a listed species stays without new support while its pooled score holds', () => {
  const p = new Pooler(), opts = { threshold: 0.35 };
  p.push(scores(2, { 0: 0.9 }), 0, opts);
  p.push(scores(2, { 0: 0.9 }), 1, opts);
  // One weak window: the pooled score is still above the threshold, and the gate lets it stay
  const d = p.push(scores(2, { 0: 0.1 }), 2, opts);
  assert.deepEqual(d.map(x => x.index), [0]);
  // Shown with its best recent window
  close(d[0].confidence, 0.9, 1e-6);
});

test('windows older than 10 s are not pooled', () => {
  const p = new Pooler(), opts = { threshold: 0.35 };
  p.push(scores(1, { 0: 0.9 }), 0, opts);
  // 11 s later: only this window counts, and one window at 0.5 is no support yet
  assert.deepEqual(p.push(scores(1, { 0: 0.5 }), 11, opts), []);
});

test('score multipliers apply before the threshold, and to the shown score', () => {
  const p = new Pooler(), multipliers = Float32Array.of(1, 0.5);
  const opts = { threshold: 0.35, multipliers };
  p.push(scores(2, { 0: 0.6, 1: 0.6 }), 0, opts);
  const d = p.push(scores(2, { 0: 0.6, 1: 0.6 }), 1, opts);
  assert.deepEqual(d.map(x => x.index), [0]);
  const q = new Pooler();
  q.push(scores(2, { 1: 0.9 }), 0, opts);
  const e = q.push(scores(2, { 1: 0.9 }), 1, opts);
  close(e[0].confidence, 0.45, 1e-6);
});

test('at most 10 species, best first', () => {
  const p = new Pooler(), set = {};
  for (let i = 0; i < 15; i++) set[i] = 0.4 + i * 0.03;
  p.push(scores(15, set), 0, { threshold: 0.35 });
  const d = p.push(scores(15, set), 1, { threshold: 0.35 });
  assert.equal(d.length, 10);
  assert.deepEqual(d.map(x => x.index), [14, 13, 12, 11, 10, 9, 8, 7, 6, 5]);
});

test('geomodel week: four to the month, 1-48', () => {
  assert.equal(geoWeek(new Date(2026, 0, 1)), 1);
  assert.equal(geoWeek(new Date(2026, 0, 8)), 2);
  assert.equal(geoWeek(new Date(2026, 10, 30)), 44);
  assert.equal(geoWeek(new Date(2026, 11, 31)), 48);
});

test('abundant: top 8 % of the expected species, at least 0.2', () => {
  assert.equal(abundantFrom([]), 0.7);
  assert.equal(abundantFrom([0.01, 0.02]), 0.7);
  assert.equal(abundantFrom([0.1, 0.05]), 0.2);
  const many = Array.from({ length: 100 }, (_, i) => (100 - i) / 100);   // 1.00 .. 0.01
  assert.equal(abundantFrom(many), 0.93);   // rank ceil(0.08 x 98) = 8 among the 98 from 0.03
});

test('adaptive location filter', () => {
  const geo = { 0: 0.0001, 1: 0.95, 2: 0.0001 };
  const keep = (dets, threshold = 0.35) => adaptiveGeoFilter(dets, i => geo[i], 0.5, threshold, i => i === 2).map(d => d.index);
  // A rare species at a middling score goes; a common one stays
  assert.deepEqual(keep([{ index: 0, confidence: 0.6 }, { index: 1, confidence: 0.6 }]), [1]);
  // From 99 % the audio wins
  assert.deepEqual(keep([{ index: 0, confidence: 0.995 }]), [0]);
  // Sound classes are not filtered
  assert.deepEqual(keep([{ index: 2, confidence: 0.4 }]), [2]);
  // Unknown to the geomodel: neutral, so the threshold alone decides
  assert.deepEqual(keep([{ index: 7, confidence: 0.4 }]), [7]);
  assert.deepEqual(keep([{ index: 7, confidence: 0.3 }]), []);
});

test('rate downshift: 0.3 Hz a step, down to 0.1 Hz', () => {
  assert.equal(loweredRate(1.0), 0.7);
  assert.equal(loweredRate(0.7), 0.4);
  assert.equal(loweredRate(0.4), 0.1);
  assert.equal(loweredRate(0.1), 0.1);
  assert.equal(loweredRate(0.3), 0.1);
});
