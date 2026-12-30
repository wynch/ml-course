// Every URL here is relative to this script, so the reader caches correctly
// whether it is served from a domain root or from /ml-course/reader/.
// Stamped by scripts/build_reader.py; equals the page's <meta name="build">.
const BUILD = "__BUILD__";
const CACHE_PREFIX = "ml-course-reader-v";
// Set by hand, never from BUILD: a new name makes every device fetch the whole
// offline list (about 70 MB, 83 with a translation) again.
const CACHE = `${CACHE_PREFIX}16`;
// Each language has its own shell, app and course text (build_reader.py).
const LANGS = ["fr", "es"];
const LOCAL_SHELLS = LANGS.flatMap((lang) => [`./index.${lang}.html`, `./app.${lang}.js`, `./course-content.${lang}.js`]);
const CORE = ["./", "./index.html", "./styles.css", "./app.js", "./course-content.js", "./manifest.webmanifest", "./offline-assets.json", "./favicon.svg", "./favicon.ico", "./apple-touch-icon.png", ...LOCAL_SHELLS];
const HOME = new URL("./", self.location).href;
// The shell and the module list must match the latest publish whenever the
// network answers; the cache only stands in offline.
const FRESH = new Set(["./", "./index.html", "./app.js", "./course-content.js", "./styles.css", "./manifest.webmanifest", "./offline-assets.json", ...LOCAL_SHELLS].map((path) => new URL(path, self.location).href));
const REVALIDATE = /\.(?:html|js|css|json)$/;

// Files go down a few at a time, in the order offline-assets.json lists them:
// the shell, then explorables, quizzes, research, moves, the model house and
// games, then lessons, then the rest. A phone that runs out of room or cuts the install short loses the tail
// of the list, never the visualizations.
const BATCH = 6;

// offline-assets.json is either a flat list (older builds) or groups in
// priority order. A group tagged with a language is left out: the reader
// fetches it when it runs in that language.
function assetList(manifest) {
  if (Array.isArray(manifest)) return manifest;
  return (manifest.groups || []).filter((group) => !group.lang).flatMap((group) => group.urls);
}

// The cached shell to show when a navigation fails offline: the one in the
// language the address names, else the English one.
async function offlineShell(url) {
  const lang = new URL(url).pathname.match(/\.([a-z]{2})\.html$/)?.[1];
  const local = LANGS.includes(lang) && await caches.match(new URL(`./index.${lang}.html`, self.location).href);
  return local || (await caches.match(HOME)) || Response.error();
}

async function warm(urls, again = true) {
  const cache = await caches.open(CACHE);
  const queue = [...new Set(urls)];
  const failed = [];
  for (let start = 0; start < queue.length; start += BATCH) {
    let full = false;
    await Promise.all(queue.slice(start, start + BATCH).map(async (url) => {
      try {
        const response = await fetch(url, { cache: "reload" });
        if (response.ok) await cache.put(url, response);
        else failed.push(url);
      } catch (error) {
        // One optional asset must not prevent the rest of the reader installing.
        if (error && error.name === "QuotaExceededError") full = true;
        else failed.push(url);
      }
    }));
    // Out of room: what is saved stays saved; the rest stays online-only.
    if (full) return;
  }
  // Among thousands of files a server refuses one now and then: one more try.
  if (again && failed.length) await warm(failed, false);
}

async function fetchAndStore(request, init) {
  // A navigate-mode Request cannot be rebuilt with a RequestInit, so it is
  // refetched by URL.
  const response = await fetch(request.mode === "navigate" ? request.url : request, init);
  // A navigation must not be answered with a followed redirect.
  if (request.mode === "navigate" && response.redirected) return Response.redirect(response.url, 302);
  if (response.ok) {
    const cache = await caches.open(CACHE);
    await cache.put(request.url, response.clone());
  }
  return response;
}

async function networkFirst(request) {
  try {
    return await fetchAndStore(request, { cache: "no-cache" });
  } catch {
    const cached = await caches.match(request.url);
    if (cached) return cached;
    if (request.mode === "navigate") return offlineShell(request.url);
    return Response.error();
  }
}

// sw.js changes on every publish, so this runs once per publish. It refreshes
// the shell, then fetches only the listed files the cache lacks: a file already
// saved is not fetched again here, but refreshes on use (FRESH network-first,
// the rest of the reader stale-while-revalidate).
self.addEventListener("install", (event) => {
  event.waitUntil((async () => {
    await warm(CORE);
    try {
      const response = await fetch("./offline-assets.json", { cache: "no-cache" });
      if (response.ok) {
        const cache = await caches.open(CACHE);
        const saved = new Set((await cache.keys()).map((request) => request.url.split("#")[0]));
        await warm(assetList(await response.json())
          .map((path) => new URL(path, self.location).href)
          .filter((url) => !saved.has(url)));
      }
    } finally {
      await self.skipWaiting();
    }
  })());
});

self.addEventListener("activate", (event) => {
  event.waitUntil((async () => {
    // The reader shares its origin (wynch.github.io) with other sites, so only
    // this reader's own older caches are deleted.
    const names = await caches.keys();
    await Promise.all(names
      .filter((name) => name.startsWith(CACHE_PREFIX) && name !== CACHE)
      .map((name) => caches.delete(name)));
    await self.clients.claim();
    // A home-screen app on iOS resumes without navigating, so open pages hear
    // about the new version from here.
    const windows = await self.clients.matchAll({ type: "window" });
    windows.forEach((client) => client.postMessage({ type: "ACTIVATED", version: BUILD }));
  })());
});

self.addEventListener("message", (event) => {
  const data = event.data;
  if (!data) return;
  if (data.type === "SKIP_WAITING") {
    self.skipWaiting();
    return;
  }
  if (data.type === "GET_VERSION") {
    const reply = { type: "VERSION", version: BUILD, cache: CACHE };
    if (event.ports && event.ports[0]) event.ports[0].postMessage(reply);
    else if (event.source) event.source.postMessage(reply);
  }
});

self.addEventListener("fetch", (event) => {
  const request = event.request;
  if (request.method !== "GET") return;
  const url = new URL(request.url);
  if (url.origin !== self.location.origin) return;
  const key = url.origin + url.pathname;
  if (request.mode === "navigate" || FRESH.has(key)) {
    event.respondWith(networkFirst(request));
    return;
  }
  event.respondWith((async () => {
    const cached = await caches.match(request);
    if (cached) {
      if (key.startsWith(HOME) && REVALIDATE.test(url.pathname)) {
        event.waitUntil(fetchAndStore(request, { cache: "no-cache" }).catch(() => {}));
      }
      return cached;
    }
    try {
      return await fetchAndStore(request);
    } catch {
      return Response.error();
    }
  })());
});
