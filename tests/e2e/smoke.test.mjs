/**
 * Smoke test of the built site (_site) in headless Chromium, as a user would use it:
 * the Live page loads its model, listens to a chaffinch through a fake microphone and
 * lists it; BirdBox (where the app has it) names a box after it; Explore lists the
 * species of the location; and after one visit, the app does all of this offline.
 * Any page error or console error fails the test.
 *
 * The recording: "Fringilla coelebs.ogg" by Oona Räisänen (Mysid), a Common Chaffinch
 * singing in southern Finland, 19 May 2007, public domain:
 * https://commons.wikimedia.org/wiki/File:Fringilla_coelebs.ogg
 * It is downloaded once, checked by SHA-256 and kept in _models/test-audio/. The test
 * listens from Chemnitz, where chaffinches stay all year, so the location filter keeps
 * the species whatever the week.
 *
 * Usage: npm run build && npm run test:e2e
 */
import test from 'node:test';
import assert from 'node:assert/strict';
import { createServer } from 'node:http';
import { createReadStream, existsSync, mkdirSync, readFileSync, statSync, writeFileSync } from 'node:fs';
import { createHash } from 'node:crypto';
import { dirname, extname, join, normalize, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { chromium } from 'playwright';

const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '..', '..');
const SITE = join(ROOT, '_site');
const PREFIX = '/real-time-pwa/';
const SPECIES = 'Fringilla coelebs';
const LOCATION = { latitude: 50.83, longitude: 12.92 };   // Chemnitz
const ABSENT = 'Haemorhous mexicanus';   // House Finch, North American: not expected in Chemnitz
const AUDIO = {
  url: 'https://upload.wikimedia.org/wikipedia/commons/f/f9/Fringilla_coelebs.ogg',
  sha256: '16cabff3d59a5f62293571c13045c19dad13696012376602086d4f59d7b7e884',
  path: join(ROOT, '_models', 'test-audio', 'Fringilla_coelebs.ogg'),
};
const MODEL_TIMEOUT = 180_000;   // first load: the model is downloaded (from the local server)
const DETECT_TIMEOUT = 90_000;

const sha256 = buf => createHash('sha256').update(buf).digest('hex');

async function testAudio() {
  if (existsSync(AUDIO.path) && sha256(readFileSync(AUDIO.path)) === AUDIO.sha256) return readFileSync(AUDIO.path);
  // Wikimedia asks automated clients to name themselves
  const res = await fetch(AUDIO.url, { headers: { 'User-Agent': 'real-time-pwa-ci/1.0 (https://github.com/birdnet-team/real-time-pwa)' } });
  if (!res.ok) throw new Error(`test audio: HTTP ${res.status}`);
  const buf = Buffer.from(await res.arrayBuffer());
  if (sha256(buf) !== AUDIO.sha256) throw new Error('test audio: checksum mismatch');
  mkdirSync(dirname(AUDIO.path), { recursive: true });
  writeFileSync(AUDIO.path, buf);
  return buf;
}

const TYPES = {
  '.html': 'text/html', '.js': 'text/javascript', '.mjs': 'text/javascript', '.css': 'text/css',
  '.json': 'application/json', '.webmanifest': 'application/manifest+json', '.wasm': 'application/wasm',
  '.png': 'image/png', '.webp': 'image/webp', '.svg': 'image/svg+xml', '.woff2': 'font/woff2', '.woff': 'font/woff',
};

/** _site as GitHub Pages serves it, under the path prefix. */
function serve() {
  const server = createServer((req, res) => {
    const url = new URL(req.url, 'http://localhost');
    if (!url.pathname.startsWith(PREFIX)) { res.writeHead(404).end(); return; }
    let path = normalize(join(SITE, decodeURIComponent(url.pathname.slice(PREFIX.length))));
    if (!path.startsWith(SITE)) { res.writeHead(403).end(); return; }
    if (existsSync(path) && statSync(path).isDirectory()) path = join(path, 'index.html');
    if (!existsSync(path)) { res.writeHead(404).end(); return; }
    res.writeHead(200, { 'Content-Type': TYPES[extname(path)] || 'application/octet-stream', 'Cache-Control': 'no-cache' });
    createReadStream(path).pipe(res);
  });
  return new Promise(ok => server.listen(0, '127.0.0.1', () => ok(server)));
}

/** The page's microphone: the recording, in a loop. */
const fakeMicrophone = b64 => `
  navigator.mediaDevices.getUserMedia = async () => {
    const bytes = Uint8Array.from(atob(${JSON.stringify(b64)}), c => c.charCodeAt(0));
    const ctx = new AudioContext({ sampleRate: 48000 });
    const src = ctx.createBufferSource();
    src.buffer = await ctx.decodeAudioData(bytes.buffer);
    src.loop = true;
    const dest = ctx.createMediaStreamDestination();
    src.connect(dest);
    src.start();
    return dest.stream;
  };`;

test('Live, BirdBox, Explore and offline in Chromium', { timeout: 10 * 60_000 }, async t => {
  assert.ok(existsSync(join(SITE, 'index.html')), '_site is not built: run npm run build first');
  const audio = await testAudio();
  const server = await serve();
  const base = `http://127.0.0.1:${server.address().port}${PREFIX}`;
  const browser = await chromium.launch({
    // WebGL in software, for a model that needs it
    args: ['--use-fake-ui-for-media-stream', '--autoplay-policy=no-user-gesture-required', '--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'],
  });
  const stopServer = () => new Promise(ok => { server.closeAllConnections(); server.close(() => ok()); });
  t.after(async () => { await browser.close(); if (server.listening) await stopServer(); });

  const context = await browser.newContext({ permissions: ['geolocation', 'microphone'], geolocation: LOCATION, viewport: { width: 1100, height: 900 } });
  // Species photos come from an outside server: not part of this test
  await context.route('https://birdnet.cornell.edu/**', r => r.abort());
  await context.addInitScript(fakeMicrophone(audio.toString('base64')));
  const problems = [];
  context.on('weberror', e => problems.push(`page error: ${e.error().message}`));
  const watch = page => page.on('console', m => {
    // A resource that did not load (the photos above) is the browser's message, not the app's
    if (m.type() === 'error' && !/Failed to load resource/.test(m.text())) problems.push(`console error: ${m.text()}`);
  });
  context.on('page', watch);
  const page = await context.newPage();

  const listen = async label => {
    await page.waitForFunction(() => !document.getElementById('recordButton')?.disabled, null, { timeout: MODEL_TIMEOUT });
    await page.click('#recordButton');
    await page.locator(`#detectionsList [data-species="${SPECIES}"]`).waitFor({ timeout: DETECT_TIMEOUT });
    t.diagnostic(`${label}: ${await page.textContent('#statusText')}`);
  };
  const stop = () => page.click('#recordButton');

  await t.test('Live page lists the chaffinch', async () => {
    await page.goto(base);
    await listen('online');
  });

  await t.test('BirdBox names a box after it', async t2 => {
    if (!(await page.locator('#birdboxToggle').count())) { t2.skip('no BirdBox in this version'); return; }
    // On by default since v0.4.31: switch it on only in a version where it starts off
    if (!(await page.isChecked('#birdboxToggle'))) {
      await page.click('#settingsToggle');
      await page.click('label[for="birdboxToggle"]');
      await page.click('#settingsClose');
    }
    // The boxes are drawn on a canvas: ask BirdBox whether it named one (the recording
    // has no other bird, so a named box is the chaffinch)
    await page.waitForFunction(() => {
      const L = window.BirdBoxLive, s = L?.session;
      return !!s && s.songs.some(b => L._suggested(s, b) >= 0);
    }, null, { timeout: DETECT_TIMEOUT });
  });

  await stop();

  await t.test('Explore lists the species of the location', async () => {
    await page.goto(`${base}explore/`);
    // Until the location's scores arrive, a version may list every species: wait for the filtered list
    await page.waitForFunction(([here, absent]) => {
      const text = document.getElementById('exploreList')?.textContent || '';
      return text.includes(here) && !text.includes(absent);
    }, [SPECIES, ABSENT], { timeout: MODEL_TIMEOUT });
    t.diagnostic(`Explore: ${await page.locator('#exploreList .card').count()} species`);
  });

  await t.test('offline after one visit', async () => {
    await page.goto(base);
    await page.evaluate(() => navigator.serviceWorker.ready);
    // The site is gone: Playwright's offline mode would not stop the service worker's own requests
    await stopServer();
    await page.reload();
    await listen('offline');
    await stop();
  });

  assert.deepEqual(problems, []);
});
