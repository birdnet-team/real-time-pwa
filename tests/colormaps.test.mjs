/**
 * The spectrogram's colormaps (public/js/colormaps.js) are d3-scale-chromatic's, which
 * the page drew with before: viridis, magma, inferno and plasma give d3's color at every
 * level, turbo and cubehelix d3's color at the middle of each of the 256 steps.
 */
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { runInNewContext } from 'node:vm';
import * as d3 from 'd3';

const source = readFileSync(new URL('../public/js/colormaps.js', import.meta.url), 'utf8');
const tables = runInNewContext(`${source}; SPECTRO_COLORMAPS`);
const D3 = {
  viridis: d3.interpolateViridis, magma: d3.interpolateMagma, inferno: d3.interpolateInferno,
  plasma: d3.interpolatePlasma, turbo: d3.interpolateTurbo, cubehelix: d3.interpolateCubehelixDefault,
};
// What app.js does with a level from 0 to 1
const entry = (lut, level) => {
  const k = 3 * (level > 0 ? Math.min(255, Math.floor(level * 256)) : 0);
  return [lut[k], lut[k + 1], lut[k + 2]];
};
const rgb = c => { const { r, g, b } = d3.rgb(c); return [r, g, b].map(Math.round); };

test('every colormap of the settings has a table of 256 colors', () => {
  assert.deepEqual(Object.keys(tables).sort(), Object.keys(D3).sort());
  for (const lut of Object.values(tables)) assert.equal(lut.length, 768);
});

test('viridis, magma, inferno and plasma are d3\'s colors at every level', () => {
  for (const name of ['viridis', 'magma', 'inferno', 'plasma']) {
    for (let i = 0; i <= 4096; i++) {
      const level = i / 4096;
      assert.deepEqual(entry(tables[name], level), rgb(D3[name](level)), `${name} at ${level}`);
    }
  }
});

test('turbo and cubehelix are d3\'s colors in the middle of each step', () => {
  for (const name of ['turbo', 'cubehelix']) {
    for (let i = 0; i < 256; i++) {
      assert.deepEqual(entry(tables[name], (i + 0.5) / 256), rgb(D3[name]((i + 0.5) / 256)), `${name} at step ${i}`);
    }
  }
});
