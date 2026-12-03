/**
 * The colors of the species on the spectrogram. They follow what is visible: a species
 * that appears gets a color that no species on screen has, the one unused for the
 * longest; a species keeps its color while it stays on screen, and gets it back when it
 * returns, if no species on screen has taken it meanwhile. So two species share a color
 * only when more species are on screen than there are colors, however many a recording
 * has. The first species get the colors in the palette's order.
 */
export class BoxColors {
  /** @param {string[]} palette */
  constructor(palette) {
    this.palette = palette;
    this.clear();
  }

  /** Forget every species (BirdBox off). */
  clear() {
    this.of = new Map();                                  // species -> its color, also while off screen
    this.lastSeen = new Map(this.palette.map(c => [c, -Infinity]));   // color -> the frame it was last on screen
    this.onScreen = new Set();                            // the species of the last frame
    this.frameNo = 0;
    this.overflow = 0;
  }

  /**
   * The colors of one frame.
   * @param {Iterable<*>} species  the species on screen (no duplicates needed)
   * @returns {Map<*, string>} species -> color
   */
  frame(species) {
    const visible = [...new Set(species)];
    this.frameNo++;
    // Species already on screen keep their color first, so a returning species cannot take it
    visible.sort((a, b) => this.onScreen.has(b) - this.onScreen.has(a));
    const taken = new Map(), out = new Map(), needs = [];
    for (const sp of visible) {
      const c = this.of.get(sp);
      if (c && !taken.has(c)) {
        taken.set(c, sp);
        out.set(sp, c);
      } else {
        needs.push(sp);
      }
    }
    for (const sp of needs) {
      const free = this.palette.filter(c => !taken.has(c));
      let c;
      if (free.length) {
        // The color unused for the longest; among unused ones, the palette's order
        c = free.reduce((best, x) => (this.lastSeen.get(x) < this.lastSeen.get(best) ? x : best));
        taken.set(c, sp);
      } else {
        // More species on screen than colors: they share, in turn
        c = this.palette[this.overflow++ % this.palette.length];
      }
      this.of.set(sp, c);
      out.set(sp, c);
    }
    for (const c of taken.keys()) this.lastSeen.set(c, this.frameNo);
    this.onScreen = new Set(visible);
    return out;
  }
}
