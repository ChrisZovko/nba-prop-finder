/* Keeps the last board on the phone, so the app opens without a signal.
   The network always goes first, because prices go stale. */
const STORE = 'prop-finder-1';
const SHELL = ['./', 'index.html', 'engine.js', 'proof.js', 'app.js', 'data.json', 'manifest.webmanifest', 'icon-180.png', 'icon-192.png'];

self.addEventListener('install', event => {
  event.waitUntil(caches.open(STORE).then(store => store.addAll(SHELL)).then(() => self.skipWaiting()));
});

self.addEventListener('activate', event => {
  const old = caches.keys().then(names => Promise.all(names.filter(n => n !== STORE).map(n => caches.delete(n))));
  event.waitUntil(old.then(() => self.clients.claim()));
});

self.addEventListener('fetch', event => {
  const { request } = event;
  if (request.method !== 'GET' || new URL(request.url).origin !== location.origin) return;
  event.respondWith(fetch(request).then(reply => {
    if (reply.ok) {
      const copy = reply.clone();
      event.waitUntil(caches.open(STORE).then(store => store.put(request, copy)));
    }
    return reply;
  }).catch(() => caches.match(request, { ignoreSearch: true })));
});
