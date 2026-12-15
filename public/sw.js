/**
 * BirdBox Live - Service Worker
 * Handles offline caching of app assets, model files, and species images.
 * Implements different caching strategies based on resource type.
 */

/* =========================================================================
   1. CONFIGURATION & VERSIONING
   ========================================================================== */

const APP_VERSION = "v0.4.36";   // Increment on app code changes
const ORT_VERSION = "1.30.0";    // onnxruntime-web, which runs the models (package.json)

const APP_CACHE_NAME = `birdnet-app-${APP_VERSION}`;
const IMAGE_CACHE_NAME = "birdnet-images-v2";
// ONNX Runtime Web: fetched on first use, then kept
const ORT_CACHE_NAME = `birdnet-ort-${ORT_VERSION}`;
// BirdNET V3.0, its geomodel and BirdBox: js/birdbox/model-store.js fetches, checks and keeps them itself
const BIRDBOX_MODEL_CACHE_NAME = "birdbox-live-models-v1";
// Name prefixes of every cache this app has created, current and earlier versions
// ("birdnet-model-" held BirdNET V2.4 until v0.3.0, "real-time-pwa-birdbox-models-" the
// models until v0.4.34, when the app was still called Real Time PWA: activate deletes them).
// Other apps on the same origin (birdnet-team.github.io) share the cache storage,
// so cleanup and purge must only ever touch these.
const OWN_CACHE_PREFIXES = ["birdnet-app-", "birdnet-model-", "birdnet-images-", "birdnet-rt-", "birdnet-ort-", "real-time-pwa-birdbox-models-", "birdbox-live-models-"];

const ENABLE_CACHING = true;
const FORCE_CLEAR_ON_ACTIVATE = false;

/* =========================================================================
   2. ASSET MANIFESTS
   ========================================================================== */

// Core Application Assets (UI, Logic, Styles)
const CORE_URLS = [
  "./",
  "explore/",
  "about/",
  "legal/",
  "share/",
  "favicon.png",
  "manifest.webmanifest",
  "img/birdnet-logo-circle.png",
  "img/qrcode.png",
  "img/dummy.webp",
  "css/main.css",
  "vendor/bootstrap/bootstrap.min.css",
  "vendor/bootstrap-icons/bootstrap-icons.css",
  "vendor/bootstrap-icons/fonts/bootstrap-icons.woff2",
  "vendor/bootstrap-icons/fonts/bootstrap-icons.woff",
  "vendor/bootstrap/bootstrap.bundle.min.js",
  "js/app.js",
  "js/colormaps.js",
  "js/audio-processor.js",
  "js/birdnet/detector.js",
  "js/birdnet/post-process.js",
  "js/birdbox/birdbox-fusion.js",
  "js/birdbox/birdbox-live.js",
  "js/birdbox/box-colors.js",
  "js/birdbox/birdbox-service.js",
  "js/birdbox/birdbox-stream.js",
  "js/birdbox/birdbox-worker.js",
  "js/birdbox/config.js",
  "js/birdbox/model-store.js",
  "js/birdbox/ort-pool.js",
  "js/birdbox/ort-worker.js",
  "js/birdbox/region-cut.js",
  "js/birdbox/resample.js",
  "js/birdbox/species.js",
  "js/birdbox/v3-service.js",
  "locales/en.json",
  "locales/de.json",
  "locales/fr.json",
  "locales/it.json",
  "locales/es.json",
  "locales/pt.json",
  "locales/nl.json",
  "locales/ru.json"
];

/* =========================================================================
   3. LIFECYCLE EVENTS
   ========================================================================== */

self.addEventListener("install", (event) => {
  self.skipWaiting(); // Activate immediately
  if (!ENABLE_CACHING) return;

  event.waitUntil((async () => {
    // Cache App Core: from the server, not the browser's HTTP cache, which may
    //    still hold files of the previous version (GitHub Pages lets it keep them 10 minutes)
    const appCache = await caches.open(APP_CACHE_NAME);
    await appCache.addAll(CORE_URLS.map(url => new Request(url, { cache: "reload" })));
  })());
});

self.addEventListener("activate", (event) => {
  event.waitUntil((async () => {
    if (!ENABLE_CACHING || FORCE_CLEAR_ON_ACTIVATE) {
      await purgeAllCaches();
    } else {
      // Cleanup old caches
      const keep = new Set([APP_CACHE_NAME, IMAGE_CACHE_NAME, ORT_CACHE_NAME, BIRDBOX_MODEL_CACHE_NAME]);
      const keys = await ownCacheKeys();
      await Promise.all(keys.filter(k => !keep.has(k)).map(k => caches.delete(k)));
    }
    clients.claim(); // Take control of clients immediately
  })());
});

/* =========================================================================
   4. FETCH STRATEGIES
   ========================================================================== */

self.addEventListener("fetch", (event) => {
  const { request } = event;
  if (request.method !== "GET") return;

  const url = new URL(request.url);

  // A. External species images (BirdNET Species Metadata API) -> Cache First
  if (url.href.startsWith("https://birdnet.cornell.edu/taxonomy/api/image/")) {
    event.respondWith(handleImageFetch(request));
    return;
  }

  if (!ENABLE_CACHING) {
    event.respondWith(fetch(request).catch(() => new Response("Offline", { status: 503 })));
    return;
  }

  // Determine relative path for local assets
  const scopePath = new URL(self.registration.scope).pathname;
  let rel = url.pathname.startsWith(scopePath)
    ? url.pathname.slice(scopePath.length)
    : url.pathname.replace(/^\/+/, "");

  // B. Core App Assets -> Stale-While-Revalidate
  if (CORE_URLS.includes(rel)) {
    event.respondWith(handleStaleWhileRevalidate(request, APP_CACHE_NAME, rel));
    return;
  }

  // C. ONNX Runtime Web -> Cache First, cached on first use
  if (rel.startsWith("vendor/onnxruntime-web/")) {
    event.respondWith(handleCacheFirst(request, ORT_CACHE_NAME, rel));
    return;
  }

  // D. Navigation/Others -> Network First with Fallback
  event.respondWith(handleNetworkFirst(request));
});

/* =========================================================================
   5. STRATEGY IMPLEMENTATIONS
   ========================================================================== */

async function handleImageFetch(request) {
  const cache = await caches.open(IMAGE_CACHE_NAME);
  const cached = await cache.match(request);
  if (cached) return cached;
  
  try {
    const net = await fetch(request);
    if (net.ok) cache.put(request, net.clone());
    return net;
  } catch {
    return new Response("", { status: 404 }); // Fail silently
  }
}

async function handleCacheFirst(request, cacheName, relPath) {
  const cache = await caches.open(cacheName);
  const cached = await cache.match(relPath || request);
  if (cached) return cached;
  
  const net = await fetch(request);
  if (net.ok) cache.put(relPath || request, net.clone());
  return net;
}

async function handleStaleWhileRevalidate(request, cacheName, relPath) {
  const cache = await caches.open(cacheName);
  const cached = await cache.match(relPath || request);
  
  const fetchPromise = fetch(request).then(networkResponse => {
    if (networkResponse.ok) {
      cache.put(relPath || request, networkResponse.clone());
    }
    return networkResponse;
  }).catch(() => { /* ignore network errors if cached */ });

  return cached ? asRequested(cached) : fetchPromise;
}

/**
 * A cached response as the answer to this request. A response straight from the cache
 * carries the URL it was stored under, without the request's query string, and a worker
 * started from it sees that URL as its location and loses its parameters (as BirdNET
 * V2.4's worker did, until v0.3.0). A new Response has no URL, so the browser gives it
 * the request's.
 */
function asRequested(response) {
  return new Response(response.body, { status: response.status, statusText: response.statusText, headers: response.headers });
}

// The repository, and with it the site, moves from /real-time-pwa/ to /BirdBox-Live/ (the app
// is renamed BirdBox Live). Once the old address answers 404, an installed copy opens the same
// page at the new one instead of GitHub's 404 page.
const NEW_PATH = "/BirdBox-Live/";

async function handleNetworkFirst(request) {
  try {
    const response = await fetch(request);
    if (request.mode === "navigate" && response.status === 404) {
      const scopePath = new URL(self.registration.scope).pathname;
      const url = new URL(request.url);
      if (scopePath !== NEW_PATH && url.pathname.startsWith(scopePath)) {
        return Response.redirect(new URL(NEW_PATH + url.pathname.slice(scopePath.length) + url.search, url.origin).href, 302);
      }
    }
    return response;
  } catch {
    // Fallback to root for navigation only: a script or data file must fail, not get the page
    if (request.mode !== "navigate") return Response.error();
    const cache = await caches.open(APP_CACHE_NAME);
    const fallback = await cache.match("./");
    return fallback || Response.error();
  }
}

/* =========================================================================
   6. UTILITIES
   ========================================================================== */

async function ownCacheKeys() {
  const keys = await caches.keys();
  return keys.filter(k => OWN_CACHE_PREFIXES.some(prefix => k.startsWith(prefix)));
}

async function purgeAllCaches() {
  const keys = await ownCacheKeys();
  await Promise.all(keys.map(k => caches.delete(k)));
  console.log("[SW] Caches purged.");
}

self.addEventListener("message", (event) => {
  // The version shown at the bottom of every page
  if (event.data && event.data.type === "GET_VERSION") {
    event.ports[0]?.postMessage({ version: APP_VERSION });
    return;
  }
  if (event.data && event.data.type === "PURGE_CACHES") {
    purgeAllCaches().then(() => {
      event.source && event.source.postMessage({ type: "PURGE_DONE" });
    });
  }
});
