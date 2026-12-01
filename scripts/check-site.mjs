#!/usr/bin/env node
/**
 * Consistency checks on the source and the built site (_site), run by CI after
 * `npm run build`. Each catches a mistake that is easy to make by hand and that
 * nothing else notices until a user does:
 *
 * 1. Translations: every language file has the same keys, and every key the pages
 *    (data-i18n) and app.js (t("…"), updateStatus("…")) use exists in English.
 * 2. Offline: every file on the service worker's precache list (CORE_URLS) is in the
 *    build, and every script, stylesheet and language file of the build is on it.
 *    A file missing there is not available offline, and the app breaks without a
 *    network (as the audio worklet did).
 * 3. Updates: with BASE_SHA set (CI, for a pull request), a change to the app's files
 *    must raise APP_VERSION in sw.js, or browsers keep serving the old files.
 *
 * Usage: node scripts/check-site.mjs   (BASE_SHA=<commit> for check 3)
 */
import { execFileSync } from 'node:child_process';
import { existsSync, readdirSync, readFileSync, statSync } from 'node:fs';
import { join, relative, resolve, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';

const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const SITE = join(ROOT, '_site');
const errors = [];
const fail = msg => errors.push(msg);

const walk = dir => readdirSync(dir, { withFileTypes: true }).flatMap(d => {
  const p = join(dir, d.name);
  return d.isDirectory() ? walk(p) : [p];
});

/* ---------------- 1. translations ---------------- */

const LOCALES = join(ROOT, 'public', 'locales');
const locales = Object.fromEntries(readdirSync(LOCALES).filter(f => f.endsWith('.json')).map(f => {
  try {
    return [f.slice(0, -5), JSON.parse(readFileSync(join(LOCALES, f), 'utf8'))];
  } catch (err) {
    fail(`public/locales/${f}: not valid JSON (${err.message})`);
    return [f.slice(0, -5), {}];
  }
}));
const en = locales.en || {};
for (const [lang, table] of Object.entries(locales)) {
  if (lang === 'en') continue;
  const missing = Object.keys(en).filter(k => !(k in table));
  const extra = Object.keys(table).filter(k => !(k in en));
  if (missing.length) fail(`public/locales/${lang}.json: missing ${missing.join(', ')}`);
  if (extra.length) fail(`public/locales/${lang}.json: not in en.json: ${extra.join(', ')}`);
}

const used = new Map();   // key -> first file using it
const use = (key, file) => { if (!used.has(key)) used.set(key, file); };
for (const file of walk(join(ROOT, 'src')).filter(f => f.endsWith('.njk'))) {
  for (const m of readFileSync(file, 'utf8').matchAll(/data-i18n="([^"]+)"/g)) use(m[1], relative(ROOT, file));
}
for (const file of walk(join(ROOT, 'public', 'js')).filter(f => f.endsWith('.js'))) {
  const text = readFileSync(file, 'utf8');
  for (const m of text.matchAll(/\b(?:t|updateStatus)\(\s*["']([a-z0-9_]+)["']/g)) use(m[1], relative(ROOT, file));
  for (const m of text.matchAll(/data-i18n="([a-z0-9_]+)"/g)) use(m[1], relative(ROOT, file));
}
for (const [key, file] of used) if (!(key in en)) fail(`${file}: translation key "${key}" is not in public/locales/en.json`);

/* ---------------- 2. offline: the service worker's precache list ---------------- */

const sw = readFileSync(join(ROOT, 'public', 'sw.js'), 'utf8');
const listMatch = sw.match(/const CORE_URLS = (\[[\s\S]*?\]);/);
if (!listMatch) {
  fail('public/sw.js: no CORE_URLS list found');
} else if (!existsSync(SITE)) {
  fail('_site: not built (run npm run build first)');
} else {
  const core = JSON.parse(listMatch[1].replace(/,\s*\]$/, ']'));
  for (const url of core) {
    const path = join(SITE, url.endsWith('/') || url === './' ? join(url, 'index.html') : url);
    if (!existsSync(path)) fail(`public/sw.js: CORE_URLS has "${url}", which the build does not contain`);
  }
  const listed = new Set(core);
  const needed = walk(SITE)
    .map(p => relative(SITE, p).split('\\').join('/'))
    .filter(p => /^(js|css|locales)\//.test(p) && /\.(js|mjs|css|json)$/.test(p));
  for (const p of needed) if (!listed.has(p)) fail(`public/sw.js: "${p}" is not in CORE_URLS, so it is not available offline`);
}

/* ---------------- 3. updates: APP_VERSION ---------------- */

const base = process.env.BASE_SHA;
if (base) {
  const git = (...args) => execFileSync('git', args, { cwd: ROOT, encoding: 'utf8' });
  // The checkout against the base: in CI the pull request merged onto its base, so its changes
  const changed = git('diff', '--name-only', base).split('\n').filter(Boolean);
  const appFiles = changed.filter(f => /^(public|src)\//.test(f));
  const version = text => text.match(/const APP_VERSION = "([^"]+)"/)?.[1];
  let before = null;
  try { before = version(git('show', `${base}:public/sw.js`)); } catch { /* new file */ }
  const now = version(sw);
  if (appFiles.length && before && now === before) {
    fail(`public/sw.js: the app's files changed (${appFiles.slice(0, 3).join(', ')}${appFiles.length > 3 ? ', …' : ''}), but APP_VERSION is still "${now}"; raise it so browsers fetch the new files`);
  }
}

if (errors.length) {
  for (const e of errors) console.log(process.env.GITHUB_ACTIONS ? `::error::${e}` : `✗ ${e}`);
  process.exit(1);
}
console.log(`Site checks passed: ${Object.keys(locales).length} languages, ${used.size} translation keys, precache list${base ? ', APP_VERSION' : ''}.`);
