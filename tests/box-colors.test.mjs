/**
 * The colors of the species on the spectrogram (public/js/birdbox/box-colors.js): they follow
 * what is on screen, so two species share one only when more are on screen than there are colors.
 */
import test from 'node:test';
import assert from 'node:assert/strict';
import { BoxColors } from '../public/js/birdbox/box-colors.js';

const PALETTE = ['a', 'b', 'c'];

test('the first species get the colors in order', () => {
  const c = new BoxColors(PALETTE);
  assert.deepEqual([...c.frame([1, 2, 3])], [[1, 'a'], [2, 'b'], [3, 'c']]);
});

test('a species keeps its color while it stays on screen', () => {
  const c = new BoxColors(PALETTE);
  c.frame([1, 2]);
  const second = c.frame([2, 1, 3]);
  assert.equal(second.get(1), 'a');
  assert.equal(second.get(2), 'b');
  assert.equal(second.get(3), 'c');
});

test('a new species gets the color unused for the longest', () => {
  const c = new BoxColors(PALETTE);
  c.frame([1, 2]);           // 1: a, 2: b
  c.frame([2]);              // 1 leaves: a was last on screen in frame 1
  c.frame([2, 3]);           // 3 takes c, never used
  assert.equal(c.frame([2, 3, 4]).get(4), 'a');   // a is free and unused longest
});

test('a species that returns gets its color back if it is free', () => {
  const c = new BoxColors(PALETTE);
  c.frame([1, 2]);
  c.frame([2]);
  assert.equal(c.frame([1, 2]).get(1), 'a');
});

test('a species that returns gets another color if its own was taken', () => {
  const c = new BoxColors(PALETTE);
  c.frame([1, 2, 3]);        // a, b, c
  c.frame([2, 3]);           // 1 leaves, a is free
  c.frame([2, 3, 4]);        // 4 takes a
  const back = c.frame([2, 3, 4, 1]);   // more than three on screen: 1 shares
  assert.equal(back.get(4), 'a', 'the species on screen keeps its color');
  assert.ok(PALETTE.includes(back.get(1)));
  const later = c.frame([3, 1]);        // 2 and 4 have left: 1 can have a free color of its own again
  assert.notEqual(later.get(1), later.get(3));
});

test('many species, never more on screen than colors: no two on screen share one', () => {
  const c = new BoxColors(['a', 'b', 'c', 'd', 'e', 'f', 'g', 'h']);
  let seed = 7;
  const rnd = n => ((seed = (Math.imul(seed, 1103515245) + 12345) >>> 0) % n);
  let screen = [];
  for (let f = 0; f < 2000; f++) {
    // a sliding screen of up to 8 species from 40: some leave, some arrive
    screen = screen.filter(() => rnd(10) > 0);
    while (screen.length < 8 && rnd(3) === 0) {
      const sp = rnd(40);
      if (!screen.includes(sp)) screen.push(sp);
    }
    const colors = c.frame(screen);
    assert.equal(new Set(colors.values()).size, screen.length, `frame ${f}: ${screen.length} species, ${new Set(colors.values()).size} colors`);
  }
});

test('more species on screen than colors: every one gets a color', () => {
  const c = new BoxColors(PALETTE);
  const colors = c.frame([1, 2, 3, 4, 5]);
  assert.equal(colors.size, 5);
  for (const v of colors.values()) assert.ok(PALETTE.includes(v));
});

test('clear forgets every species', () => {
  const c = new BoxColors(PALETTE);
  c.frame([1, 2]);
  c.clear();
  assert.equal(c.frame([2]).get(2), 'a');
});
