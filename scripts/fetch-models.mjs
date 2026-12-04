#!/usr/bin/env node
/**
 * Fetch and prepare the app's ONNX models.
 *
 * Ported from the BirdNET website (birdnet-team/birdnet-website, scripts/fetch-models.mjs
 * on the dev branch), reduced to what this app needs: BirdNET+ V3.0 and the BirdNET+
 * Geomodel, which detect the species, and the BirdBox Just-Bird model, which draws the
 * boxes. BirdNET+ V3.0 is BirdNET Live's own build (BNL, birdnet-team/birdnet-live-app):
 * the same audio model, labels, common names and score multipliers as the app. The
 * geomodel is a release of its own repository (birdnet-team/geomodel).
 * The models are too large to keep in this repository, so they are pulled from a pinned
 * birdnet-live-app commit, a geomodel release and a pinned BirdBox commit at build time,
 * verified by SHA-256, and written to _models/dist/ (gitignored). Eleventy copies that folder to /models/ in
 * the built site. Downloads are cached in _models/upstream/, so repeated builds are
 * offline and fast; CI caches the whole _models folder.
 *
 * Derived files:
 *   v3/labels.json        species table for the V3.0 audio model
 *   v3/names/<lang>.json  localized common names, aligned with labels.json
 *   v3/credits.json       the species photos' credits (author, license, source), aligned
 *                         with labels.json
 *   geo/<model>.onnx      the geomodel, unchanged
 *   geo/index.json        for each geomodel output, the audio model's label index (-1:
 *                         a species the audio model does not have)
 *   birdbox/<model>.spectrogram.onnx, birdbox/<model>.detect.onnx
 *                         the two streaming graphs stored in the BirdBox model:
 *                         audio to spectrogram frames, and frames to the boxes
 *                         of each 3 s window, which takes each window's noise
 *                         floor as an input (weights untouched)
 *   sample/<file>.flac    the BirdNET website's sample soundscape (2 min, 32 kHz), for the
 *                         developer option that tests with an audio file
 *   manifest.json         sizes and SHA-256 of everything the app loads, and each
 *                         model's source (repository, commit or release, file), shown in
 *                         the settings
 *
 * Usage: node scripts/fetch-models.mjs [--force]
 */

import { execFile } from 'node:child_process';
import { createHash } from 'node:crypto';
import { createReadStream, existsSync, mkdirSync, readdirSync, readFileSync, renameSync, rmSync, statSync, writeFileSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const OUT = join(ROOT, '_models');
const UPSTREAM = join(OUT, 'upstream');
const DIST = join(OUT, 'dist');
const FORCE = process.argv.includes('--force');

// Pinned upstream sources. Bump a commit (and the expected hashes) to update, and the
// versions and citations on the About page (src/about.njk) with them.
// BirdNET Live: its main branch with the November 2026 models (BirdNET+ V3.0 BNL, taxonomy v0.5)
const LIVE_APP = { repo: 'birdnet-team/birdnet-live-app', commit: 'c61c2ba5036d73f102cca9b54557184aee7dedab' };
// BirdNET+ Geomodel: its release v4.0 (the tag's commit), the INT8 ONNX file: weights stored
// as int8, computed in float32, within about 0.05 of the FP16 file at half its size
const GEOMODEL = { repo: 'birdnet-team/geomodel', commit: 'f7b140f0b8cbb5effa3ef46af412348d9df43247', release: 'v4.0' };
// BirdBox: its release v2.2.0. Just-Bird's weights are those of v2.1.0; its graph computes the
// spectrogram in two stages of matrix products (BirdBox #83), about 15% faster per window.
const BIRDBOX = { repo: 'birdnet-team/BirdBox', commit: '6a014745be9a5a8854c6de0ba3b82cd98833cec4', version: '2.2.0' };
// BirdNET website: the commit that added its sample soundscape, BirdNET-Analyzer's example
// recording (birdnet_analyzer/example/soundscape.wav) at 32 kHz
const WEBSITE = { repo: 'birdnet-team/birdnet-website', commit: 'd70c211f91ba30b903d33466002fbacb78b181ec' };

const encodePath = path => path.split('/').map(encodeURIComponent).join('/');
const raw = (src, path) => `https://raw.githubusercontent.com/${src.repo}/${src.commit}/${encodePath(path)}`;
// A file stored with Git LFS: raw.githubusercontent.com would give its pointer, not the file
const lfs = (src, path) => `https://media.githubusercontent.com/media/${src.repo}/${src.commit}/${encodePath(path)}`;
const asset = (src, name) => `https://github.com/${src.repo}/releases/download/${src.release}/${encodeURIComponent(name)}`;

// The audio model as BirdNET Live ships it: pruned to the 10,048 species its geo-model
// (V3.0.5) knows (plus 16 sound classes), rewritten for on-device speed
const V3_MODEL = 'BirdNET+_V3.0_Global_10K_FP16_BNL.onnx';
const V3_LABELS = 'BirdNET+_V3.0_Global_10K_FP16_BNL_Labels.csv';
const V3_BLACKLIST = 'BirdNET+_V3.0_Global_10K_FP16_BNL_ScoreBlacklist.json';
const TAXONOMY = 'taxonomy.csv';   // BirdNET Live's taxonomy: the common names in other languages
const GEO_MODEL = 'BirdNET+_Geomodel_V4.0_Global_17K_INT8.onnx';
const GEO_LABELS = 'BirdNET+_Geomodel_V4.0_Global_17K_Labels.txt';
const BIRDBOX_MODEL = 'Just-Bird_fp16.onnx';
const SAMPLE = 'BirdNET_soundscape_32kHz.flac';

// Where a model comes from, for the settings' model list: repository, commit (or
// release) and file
const source = (src, dir, name, sha256) => ({
  repo: src.repo, commit: src.commit, file: name, sha256,
  url: `https://github.com/${src.repo}/blob/${src.commit}/${encodePath(`${dir}/${name}`)}`,
});
const releaseSource = (src, name, sha256) => ({
  repo: src.repo, commit: src.commit, release: src.release, file: name, sha256,
  url: `https://github.com/${src.repo}/releases/tag/${src.release}`,
});

const FILES = {
  v3Model: { url: lfs(LIVE_APP, `assets/models/${V3_MODEL}`), name: V3_MODEL, sha256: 'fa5611f56f8f84c0f36d6a40aed1e21e3abcf67340779dca084f4cccab8d1231' },
  v3Labels: { url: raw(LIVE_APP, `assets/models/${V3_LABELS}`), name: V3_LABELS, sha256: '755942fd8c919ed532b88604a01e402e61ecb951e12e5371f963b4793c22646d' },
  v3Blacklist: { url: raw(LIVE_APP, `assets/models/${V3_BLACKLIST}`), name: V3_BLACKLIST, sha256: '015e4b70aac84519a4173b78e6485527e0d6d676e3346153cf81a5b1893ef3d6' },
  geoModel: { url: asset(GEOMODEL, GEO_MODEL), name: GEO_MODEL, sha256: '2fb2e30c276dbc67015d1b89e2daf8726525a3bc834ee9d641650846e15b6641' },
  geoLabels: { url: asset(GEOMODEL, GEO_LABELS), name: GEO_LABELS, sha256: 'd29ac5169565bc26c89ec406bc969937622f0e41500ef9a40b959a1ec5e83615' },
  taxonomy: { url: raw(LIVE_APP, `assets/models/${TAXONOMY}`), name: TAXONOMY, sha256: '7616d9a810e27ea8969f1bc9a205fae0d63c0500640ef0f199ce809a4639e4d2' },
  birdboxModel: { url: raw(BIRDBOX, `docs/models/${BIRDBOX_MODEL}`), name: BIRDBOX_MODEL, sha256: 'a74cee9f5c2cfb1f79e201df1bb669f544f5225a56f3d01448716fba7129e71f' },
  sample: { url: raw(WEBSITE, `public/audio/${SAMPLE}`), name: SAMPLE, sha256: '50c09b9e683cfdf81c40a522c3d86317419a714591f073d80c2101f390527526' },
};

// Species groups (labels column class). The model's non-animal classes
// (gun, chainsaw, siren, ...) form one group, Sound.
const CLASS_ORDER = ['Aves', 'Amphibia', 'Insecta', 'Arachnida', 'Mammalia', 'Reptilia', 'Actinopterygii', 'Sound'];
const SOUND_GROUPS = new Set(['Anthropogenic', 'Geophony', 'Music']);

// Species name languages: the taxonomy's common_name_<lang> columns. Languages with
// poor coverage are left out; missing names fall back to English.
const MIN_NAME_COVERAGE = 0.4;

/* ------------------------------------------------------------------ */
/* Downloads                                                           */
/* ------------------------------------------------------------------ */

function sha256File(path) {
  return new Promise((res, rej) => {
    const h = createHash('sha256');
    createReadStream(path).on('data', d => h.update(d)).on('end', () => res(h.digest('hex'))).on('error', rej);
  });
}

const sha256 = buf => createHash('sha256').update(buf).digest('hex');

/**
 * The bytes at a URL. Zenodo's bot protection answers Node's own HTTP client with
 * 403 ("unusual traffic") on some networks while it serves curl, so a 403 is tried
 * once more with curl where there is one. The caller checks the SHA-256 either way.
 */
async function fetchBytes(url) {
  const res = await fetch(url);
  if (res.ok) return Buffer.from(await res.arrayBuffer());
  if (res.status !== 403) throw new Error(`HTTP ${res.status}`);
  await res.body?.cancel();
  return new Promise((resolve, reject) => {
    execFile('curl', ['--fail', '--silent', '--show-error', '--location', '--retry', '2', url],
      { encoding: 'buffer', maxBuffer: 1 << 30 },
      (err, stdout, stderr) => (err
        ? reject(new Error(err.code === 'ENOENT' ? 'HTTP 403, and no curl to try instead' : `HTTP 403, and curl: ${String(stderr).trim() || err.message}`))
        : resolve(stdout)));
  });
}

async function download(file) {
  const dest = join(UPSTREAM, file.name);
  const meta = dest + '.url';
  // Cached copies are only trusted for the same pinned URL (and hash, if known)
  if (!FORCE && existsSync(dest) && existsSync(meta) && readFileSync(meta, 'utf8') === file.url) {
    if (!file.sha256 || (await sha256File(dest)) === file.sha256) return dest;
  }
  for (let attempt = 1; ; attempt++) {
    try {
      process.stdout.write(`  downloading ${file.name} ... `);
      const buf = await fetchBytes(file.url);
      if (file.sha256 && sha256(buf) !== file.sha256) {
        throw new Error(`SHA-256 mismatch (got ${sha256(buf)}, expected ${file.sha256})`);
      }
      writeFileSync(dest + '.part', buf);
      renameSync(dest + '.part', dest);
      writeFileSync(meta, file.url);
      console.log(`${(buf.length / 1048576).toFixed(1)} MB`);
      return dest;
    } catch (err) {
      console.log(`failed: ${err.message}`);
      if (attempt >= 3) throw new Error(`Could not download ${file.url}: ${err.message}`);
      await new Promise(r => setTimeout(r, 2000 * attempt));
    }
  }
}

/* ------------------------------------------------------------------ */
/* CSV helpers                                                         */
/* ------------------------------------------------------------------ */

function parseCsv(text, delimiter = ',') {
  const rows = [];
  let row = [], field = '', quoted = false;
  for (let i = 0; i < text.length; i++) {
    const c = text[i];
    if (quoted) {
      if (c === '"') {
        if (text[i + 1] === '"') { field += '"'; i++; } else quoted = false;
      } else field += c;
    } else if (c === '"') quoted = true;
    else if (c === delimiter) { row.push(field); field = ''; }
    else if (c === '\n' || c === '\r') {
      if (c === '\r' && text[i + 1] === '\n') i++;
      row.push(field); field = '';
      if (row.length > 1 || row[0] !== '') rows.push(row);
      row = [];
    } else field += c;
  }
  if (field !== '' || row.length) { row.push(field); rows.push(row); }
  const [header, ...data] = rows;
  return data.map(r => Object.fromEntries(header.map((h, i) => [h.trim(), (r[i] ?? '').trim()])));
}

/* ------------------------------------------------------------------ */
/* Minimal protobuf reader/writer for ONNX ModelProto surgery          */
/* ------------------------------------------------------------------ */

function readVarint(buf, pos) {
  let result = 0n, shift = 0n;
  for (;;) {
    const b = buf[pos++];
    result |= BigInt(b & 0x7f) << shift;
    if (!(b & 0x80)) return [result, pos];
    shift += 7n;
  }
}

function encodeVarint(value) {
  let v = BigInt(value);
  const out = [];
  do {
    let b = Number(v & 0x7fn);
    v >>= 7n;
    if (v) b |= 0x80;
    out.push(b);
  } while (v);
  return Buffer.from(out);
}

/** Iterate the top-level fields of a protobuf message. */
function* fields(buf, start = 0, end = buf.length) {
  let pos = start;
  while (pos < end) {
    const tagStart = pos;
    let tag;
    [tag, pos] = readVarint(buf, pos);
    const field = Number(tag >> 3n), wire = Number(tag & 7n);
    let valueStart = pos, valueEnd, varint;
    if (wire === 0) { [varint, pos] = readVarint(buf, pos); valueEnd = pos; }
    else if (wire === 1) { pos += 8; valueEnd = pos; }
    else if (wire === 5) { pos += 4; valueEnd = pos; }
    else if (wire === 2) {
      let len;
      [len, pos] = readVarint(buf, pos);
      valueStart = pos;
      pos += Number(len);
      valueEnd = pos;
    } else throw new Error(`Unsupported protobuf wire type ${wire}`);
    yield { field, wire, tagStart, valueStart, valueEnd, end: pos, varint };
  }
}

const str = (buf, f) => buf.toString('utf8', f.valueStart, f.valueEnd);
const lenField = (field, payload) => Buffer.concat([encodeVarint((field << 3) | 2), encodeVarint(payload.length), payload]);
const varintField = (field, value) => Buffer.concat([encodeVarint(field << 3), encodeVarint(value)]);

function parseNode(buf, f) {
  const node = { inputs: [], outputs: [], op: '' };
  for (const g of fields(buf, f.valueStart, f.valueEnd)) {
    if (g.field === 1) node.inputs.push(str(buf, g));
    else if (g.field === 2) node.outputs.push(str(buf, g));
    else if (g.field === 4) node.op = str(buf, g);
  }
  return node;
}

function parseTensor(buf, f) {
  const t = { dims: [], dataType: 0, name: '', raw: null };
  for (const g of fields(buf, f.valueStart, f.valueEnd)) {
    if (g.field === 1) {
      if (g.wire === 0) t.dims.push(Number(g.varint));
      else for (let p = g.valueStart; p < g.valueEnd;) { const [v, n] = readVarint(buf, p); t.dims.push(Number(v)); p = n; }
    } else if (g.field === 2) t.dataType = Number(g.varint);
    else if (g.field === 8) t.name = str(buf, g);
    else if (g.field === 9) t.raw = buf.subarray(g.valueStart, g.valueEnd);
  }
  return t;
}

/** Nodes (with their bytes) and initializers of a GraphProto. */
function parseGraph(buf) {
  const nodes = [], inits = new Map();
  for (const f of fields(buf)) {
    if (f.field === 1) nodes.push({ ...parseNode(buf, f), record: buf.subarray(f.tagStart, f.end) });
    else if (f.field === 5) inits.set(parseTensor(buf, f).name, buf.subarray(f.tagStart, f.end));
  }
  return { nodes, inits, producers: new Map(nodes.flatMap(n => n.outputs.map(o => [o, n]))) };
}

/** The nodes `roots` depend on, and the tensors they read that no node produces (or that are in `stop`). */
function ancestors(graph, roots, stop = new Set()) {
  const nodes = new Set(), leaves = new Set(), seen = new Set(), todo = [...roots];
  while (todo.length) {
    const name = todo.pop();
    if (!name || seen.has(name)) continue;
    seen.add(name);
    const node = stop.has(name) ? null : graph.producers.get(name);
    if (!node) { leaves.add(name); continue; }
    nodes.add(node);
    todo.push(...node.inputs);
  }
  return { nodes, leaves };
}

/** The model's metadata_props as an object. */
function modelMetadata(model) {
  const out = {};
  for (const f of fields(model)) {
    if (f.field !== 14) continue;
    let key = null, value = '';
    for (const g of fields(model, f.valueStart, f.valueEnd)) {
      if (g.field === 1) key = str(model, g);
      else if (g.field === 2) value = str(model, g);
    }
    if (key != null) out[key] = value;
  }
  return out;
}

/**
 * stream_detect with each window's noise floor as an input, so the page computes it
 * (RollingFloor in birdbox-stream.js) and the network needs only the windows' own
 * frames. The same as floorCut in BirdBox's docs/javascripts/demo/onnx-graph.js: the
 * floor, (n_mels, windows, 1), is the interpolated percentile the graph takes from the
 * sorted frames of the floor window (TopK), and enters the image as the input of the
 * first Transpose after the TopK. The nodes only the floor needs go, and with them the
 * inputs only they read (sound). An Identity node gives the input its name, `floor`.
 *
 * @returns the function, cut; null if it has no single TopK leading to a Transpose
 */
function floorCut(fn) {
  const consumers = new Map();
  for (const n of fn.nodes) for (const t of n.inputs) (consumers.get(t) || consumers.set(t, []).get(t)).push(n);
  const topk = fn.nodes.filter(n => n.op === 'TopK');
  if (topk.length !== 1) return null;
  let cut = null;
  const seen = new Set(), queue = [topk[0]];
  while (queue.length && !cut) {
    for (const t of queue.shift().outputs) {
      for (const n of consumers.get(t) || []) {
        if (seen.has(n)) continue;
        seen.add(n);
        if (n.op === 'Transpose') { cut = n.inputs[0]; break; }
        queue.push(n);
      }
      if (cut) break;
    }
  }
  if (!cut) return null;
  const graph = { producers: new Map(fn.nodes.flatMap(n => n.outputs.map(o => [o, n]))) };
  const { nodes, leaves } = ancestors(graph, fn.outputs, new Set([cut]));
  if ([...nodes].some(n => n.op === 'TopK')) return null;   // the floor is still computed somewhere else
  const identity = Buffer.concat([lenField(1, Buffer.from('floor')), lenField(2, Buffer.from(cut)), lenField(4, Buffer.from('Identity'))]);
  return {
    ...fn,
    nodes: [{ op: 'Identity', inputs: ['floor'], outputs: [cut], record: lenField(1, identity) }, ...fn.nodes.filter(n => nodes.has(n))],
    inputs: [...fn.inputs.filter(t => leaves.has(t)), 'floor'],
  };
}

/**
 * The streaming graphs of a BirdBox model with a rolling noise floor, as two
 * models the demo runs in turn (birdbox-stream.js):
 *
 *   spectrogram(audio) -> db (n_mels, frames), sound (frames)
 *   detect(db, first_frame, times, conf, floor) -> raw, the boxes of the windows
 *       starting at `times`, before window fusion, with their floors from the page
 *       (floorCut)
 *
 * BirdBox's export stores them in the model as ONNX functions (domain
 * birdbox.stream). Their other inputs are tensors of the model: weights of its
 * segment Loop body, and the DFT kernel its graph builds. Those become
 * initializers and leading nodes here. A window's rows equal those of the whole
 * graph, so the demo can show boxes a few seconds of audio at a time, and while
 * a recording is still in progress.
 */
function streamGraphs(model) {
  const functions = new Map();
  for (const f of fields(model)) {
    if (f.field !== 25) continue;   // FunctionProto: name 1, input 4, output 5, node 7, domain 10
    const fn = { name: '', domain: '', inputs: [], outputs: [], nodes: [] };
    for (const g of fields(model, f.valueStart, f.valueEnd)) {
      if (g.field === 1) fn.name = str(model, g);
      else if (g.field === 10) fn.domain = str(model, g);
      else if (g.field === 4) fn.inputs.push(str(model, g));
      else if (g.field === 5) fn.outputs.push(str(model, g));
      else if (g.field === 7) fn.nodes.push({ ...parseNode(model, g), record: lenField(1, model.subarray(g.valueStart, g.valueEnd)) });
    }
    if (fn.domain === 'birdbox.stream') functions.set(fn.name, fn);
  }
  const spectrogram = functions.get('stream_spectrogram'), detect = functions.get('stream_detect');
  if (!spectrogram || !detect) throw new Error('BirdBox: the model has no streaming graphs');

  const graphField = [...fields(model)].find(f => f.field === 7);
  if (!graphField) throw new Error('No graph in ModelProto');
  const graphBytes = model.subarray(graphField.valueStart, graphField.valueEnd), top = parseGraph(graphBytes);
  const loopField = [...fields(graphBytes)].find(f => f.field === 1 && parseNode(graphBytes, f).op === 'Loop');
  if (!loopField) throw new Error('BirdBox: no segment Loop');
  let body = null;
  for (const a of fields(graphBytes, loopField.valueStart, loopField.valueEnd)) {
    if (a.field !== 5) continue;   // AttributeProto, field 6 = graph
    const g = [...fields(graphBytes, a.valueStart, a.valueEnd)].find(x => x.field === 6);
    if (g) body = parseGraph(graphBytes.subarray(g.valueStart, g.valueEnd));
  }
  if (!body) throw new Error('BirdBox: the segment Loop has no body');

  // ValueInfoProto { name, type { tensor_type { elem_type, shape } } }; without dims the shape stays open
  const ELEM = { float32: 1, int64: 7, bool: 9 };
  const valueInfo = (name, type, dims) => {
    if (!type) return lenField(1, Buffer.from(name));
    const shape = dims ? [lenField(2, Buffer.concat(dims.map(d => lenField(1, varintField(1, d)))))] : [];
    return Buffer.concat([lenField(1, Buffer.from(name)), lenField(2, lenField(1, Buffer.concat([varintField(1, ELEM[type]), ...shape])))]);
  };
  const build = (fn, types) => {
    const weights = fn.inputs.filter(name => body.inits.has(name));
    const outer = fn.inputs.filter(name => !body.inits.has(name) && (top.producers.has(name) || top.inits.has(name)));
    const prelude = ancestors(top, outer);
    const inputs = fn.inputs.filter(name => !weights.includes(name) && !outer.includes(name));
    const unknown = inputs.filter(name => !types[name]);
    if (unknown.length) throw new Error(`BirdBox: ${fn.name} reads ${unknown.join(', ')}, which the model does not have`);
    const graph = Buffer.concat([
      ...top.nodes.filter(n => prelude.nodes.has(n)).map(n => n.record),
      ...fn.nodes.map(n => n.record),
      lenField(2, Buffer.from(fn.name)),
      ...weights.map(name => body.inits.get(name)),
      ...[...prelude.leaves].filter(name => top.inits.has(name)).map(name => top.inits.get(name)),
      ...inputs.map(name => lenField(11, valueInfo(name, ...types[name]))),
      ...fn.outputs.map(name => lenField(12, valueInfo(name))),
    ]);
    return Buffer.concat([model.subarray(0, graphField.tagStart), lenField(7, graph), model.subarray(graphField.end)]);
  };
  const floored = floorCut(detect);
  if (!floored) throw new Error('BirdBox: stream_detect could not be cut at the noise floor (floorCut)');
  return {
    spectrogram: build(spectrogram, { audio: ['float32'] }),
    detect: build(floored, { db: ['float32'], first_frame: ['int64', []], times: ['float32'], conf: ['float32'], floor: ['float32'] }),
  };
}

/* ------------------------------------------------------------------ */
/* Main                                                                */
/* ------------------------------------------------------------------ */

function writeIfChanged(path, data) {
  mkdirSync(dirname(path), { recursive: true });
  const buf = Buffer.isBuffer(data) ? data : Buffer.from(data);
  if (existsSync(path) && statSync(path).size === buf.length && sha256(readFileSync(path)) === sha256(buf)) return;
  writeFileSync(path, buf);
}


function entry(relPath) {
  const buf = readFileSync(join(DIST, relPath));
  return { path: relPath, size: buf.length, sha256: sha256(buf) };
}

async function main() {
  console.log('Preparing BirdNET V3.0 and BirdBox models (_models/dist)');
  mkdirSync(UPSTREAM, { recursive: true });
  const paths = {};
  for (const [key, file] of Object.entries(FILES)) paths[key] = await download(file);
  // Downloads of earlier model versions would ride along in the build cache
  const current = new Set(Object.values(FILES).flatMap(f => [f.name, `${f.name}.url`]));
  for (const name of readdirSync(UPSTREAM)) if (!current.has(name)) rmSync(join(UPSTREAM, name));

  // --- V3.0 audio model + labels -------------------------------------------
  const labels = parseCsv(readFileSync(paths.v3Labels, 'utf8'), ';');
  labels.forEach((l, i) => { if (+l.idx !== i) throw new Error(`V3 labels: idx ${l.idx} at row ${i}`); });
  const groupOf = l => (SOUND_GROUPS.has(l.class) ? 'Sound' : l.class);
  const present = new Set(labels.map(groupOf));
  const classes = [...CLASS_ORDER.filter(c => present.has(c)), ...[...present].filter(c => !CLASS_ORDER.includes(c)).sort()];
  // [scientific name, English common name, class index]
  const v3Species = labels.map(l => [l.sci_name, l.com_name || l.sci_name, classes.indexOf(groupOf(l))]);
  // Score multipliers for labels known for false positives, by English common name as in
  // BirdNET Live, which multiplies the scores with them before any threshold
  const index = new Map(labels.map((l, i) => [l.com_name, i]));
  const blacklist = Object.entries(JSON.parse(readFileSync(paths.v3Blacklist, 'utf8'))).map(([name, factor]) => {
    if (!index.has(name)) throw new Error(`V3 score blacklist: no label "${name}"`);
    if (!(factor >= 0 && factor <= 1)) throw new Error(`V3 score blacklist: ${name}: ${factor}`);
    return [index.get(name), factor];
  });

  writeIfChanged(join(DIST, 'v3', V3_MODEL), readFileSync(paths.v3Model));
  writeIfChanged(join(DIST, 'v3', 'labels.json'), JSON.stringify({ classes, species: v3Species, blacklist }));
  // Common names in other languages, from the taxonomy, by BirdNET ID
  const taxonomy = parseCsv(readFileSync(paths.taxonomy, 'utf8'));
  const taxon = new Map(taxonomy.map(t => [t.birdnet_id, t]));
  const nameLangs = Object.keys(taxonomy[0]).filter(c => c.startsWith('common_name_') && c !== 'common_name_alt').map(c => c.slice(12));
  const names = {};
  for (const lang of nameLangs) {
    if (lang === 'en') continue;   // English is the base list itself
    const column = `common_name_${lang}`;
    let found = 0;
    const list = labels.map(l => {
      const name = taxon.get(l.birdnet_id)?.[column] || '';
      if (name) found++;
      return name;
    });
    if (found / labels.length < MIN_NAME_COVERAGE) continue;
    writeIfChanged(join(DIST, 'v3', 'names', `${lang}.json`), JSON.stringify(list));
    names[lang] = { coverage: +(found / labels.length).toFixed(3) };
  }
  // Photo credits, by label: [author, license, source], or null for a label without a
  // photo. The app shows the taxonomy's image proxy's photo of each species, the one this
  // taxonomy credits (BirdNET Live shows the same photos with the same credits).
  const credits = labels.map(l => {
    const t = taxon.get(l.birdnet_id);
    return t?.image_url ? [t.image_author || '', t.image_license || '', t.image_source || ''] : null;
  });
  writeIfChanged(join(DIST, 'v3', 'credits.json'), JSON.stringify(credits));

  // --- Geomodel: which species to expect where and when ----------------------
  // Its outputs follow its own label list, matched to the audio model's by BirdNET ID.
  // It knows more species than the audio model (-1: not one of the audio model's).
  const audioIndex = new Map(labels.map((l, i) => [l.birdnet_id, i]));
  const geoIndex = readFileSync(paths.geoLabels, 'utf8').split(/\r?\n/).filter(Boolean).map(line => {
    const [id] = line.split('\t');
    return audioIndex.has(id) ? audioIndex.get(id) : -1;
  });
  // The location filter leaves out an animal without a location score: every one needs one
  const located = new Set(geoIndex.filter(i => i >= 0));
  const unlocated = labels.filter((l, i) => groupOf(l) !== 'Sound' && !located.has(i));
  if (unlocated.length) throw new Error(`Geomodel labels: ${unlocated.length} species of the audio model are missing, e.g. ${unlocated.slice(0, 3).map(l => l.birdnet_id).join(', ')}`);
  writeIfChanged(join(DIST, 'geo', GEO_MODEL), readFileSync(paths.geoModel));
  writeIfChanged(join(DIST, 'geo', 'index.json'), JSON.stringify(geoIndex));

  // --- BirdBox: its two streaming graphs -------------------------------------
  // The app runs BirdBox as a stream and merges the boxes of the windows itself
  // (birdbox-fusion.js).
  const birdbox = readFileSync(paths.birdboxModel), birdboxMeta = modelMetadata(birdbox), stream = streamGraphs(birdbox);
  const floorWindow = +birdboxMeta.floor_window_seconds, frameOrigin = +birdboxMeta.frame_origin;
  if (!(floorWindow > 0) || !Number.isInteger(frameOrigin)) throw new Error('BirdBox: the model has no rolling noise floor');
  const birdboxName = BIRDBOX_MODEL.replace(/\.onnx$/, '');
  writeIfChanged(join(DIST, 'birdbox', `${birdboxName}.spectrogram.onnx`), stream.spectrogram);
  writeIfChanged(join(DIST, 'birdbox', `${birdboxName}.detect.onnx`), stream.detect);

  // --- Sample soundscape, unchanged ------------------------------------------
  writeIfChanged(join(DIST, 'sample', SAMPLE), readFileSync(paths.sample));

  // --- Manifest -----------------------------------------------------------
  const manifest = {
    sources: {
      birdnetLive: `https://github.com/${LIVE_APP.repo}/tree/${LIVE_APP.commit}/assets/models`,
      birdbox: `https://github.com/${BIRDBOX.repo}/tree/${BIRDBOX.commit}/docs/models`,
    },
    v3: {
      name: 'BirdNET+ V3.0 Global 10K FP16 BNL',
      // The file of Zenodo record 24362980, BirdNET+ V3.0 v3.0.1 (BirdNET+_V3.0_Global_10K_BNL.zip)
      version: '3.0.1',
      sampleRate: 32000,
      species: labels.length,
      classes,
      source: source(LIVE_APP, 'assets/models', V3_MODEL, FILES.v3Model.sha256),
      model: entry(`v3/${V3_MODEL}`),
      labels: entry('v3/labels.json'),
      names: Object.fromEntries(Object.entries(names).map(([lang, info]) => [lang, { ...entry(`v3/names/${lang}.json`), ...info }])),
      credits: entry('v3/credits.json'),
      input: 'input',
      output: 'predictions',
    },
    geo: {
      name: 'BirdNET+ Geomodel V4.0 Global 17K INT8',
      version: '4.0',
      species: located.size,      // of the audio model's
      outputs: geoIndex.length,
      source: releaseSource(GEOMODEL, GEO_MODEL, FILES.geoModel.sha256),
      model: entry(`geo/${GEO_MODEL}`),
      index: entry('geo/index.json'),
      input: 'input',
      output: 'probabilities',
      // Its int8 weights are turned into float32 once, when the session is created,
      // not on every run (about 2.5 times faster, the same scores)
      sessionConfig: { 'session.disable_quant_qdq': '1' },
    },
    birdbox: {
      name: 'BirdBox Just-Bird (FP16)',
      version: BIRDBOX.version,
      source: source(BIRDBOX, 'docs/models', BIRDBOX_MODEL, FILES.birdboxModel.sha256),
      sampleRate: 32000,
      model: entry(`birdbox/${birdboxName}.detect.onnx`),
      spectrogram: entry(`birdbox/${birdboxName}.spectrogram.onnx`),
      classNames: { 0: 'bird' },
      merge: 'fusion',
      defaultConf: 0.15,
      defaultPhraseGap: 0.05,
      clipSeconds: 3,
      clipHopSeconds: 1.5,
      floorWindowSeconds: floorWindow,
      frameOrigin,
    },
    sample: {
      name: 'BirdNET sample soundscape',
      file: entry(`sample/${SAMPLE}`),
      source: source(WEBSITE, 'public/audio', SAMPLE, FILES.sample.sha256),
    },
  };
  writeIfChanged(join(DIST, 'manifest.json'), JSON.stringify(manifest, null, 2));

  // Remove stale derived files from earlier model versions
  for (const dir of ['v3', 'geo', 'birdbox', 'sample']) {
    const keep = new Set(Object.values(manifest[dir]).flatMap(v => v && typeof v === 'object' ? (v.path ? [v.path] : Object.values(v).map(x => x?.path)) : []).filter(Boolean));
    const walk = rel => readdirSync(join(DIST, rel), { withFileTypes: true }).forEach(d => {
      const p = `${rel}/${d.name}`;
      if (d.isDirectory()) walk(p);
      else if (!keep.has(p)) rmSync(join(DIST, p));
    });
    walk(dir);
  }
  const total = manifest.v3.model.size + manifest.geo.model.size + manifest.birdbox.model.size + manifest.birdbox.spectrogram.size;
  console.log(`Models ready: ${(total / 1048576).toFixed(1)} MB of ONNX models, ${Object.keys(names).length + 1} name languages`);
}

main().catch(err => {
  console.error(`\nfetch-models: ${err.message}`);
  process.exit(1);
});
