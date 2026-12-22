const cacheName = 'kenggo-play-4558c6205f5fb5d4072a3353258582b036c133fbf6f9a35d2f03c3978ba279a1'
const root = self.registration.scope
const notices = new URL('licenses.txt', root).href

self.addEventListener('install', event => {
  event.waitUntil((async () => {
    const cache = await caches.open(cacheName)
    await cache.addAll([root, notices].map(url => new Request(url, {cache: 'reload'})))
    await self.skipWaiting()
  })())
})

self.addEventListener('activate', event => {
  event.waitUntil((async () => {
    const keys = await caches.keys()
    await Promise.all(keys.filter(k => k.startsWith('kenggo-play-') && k !== cacheName).map(k => caches.delete(k)))
    await self.clients.claim()
  })())
})

self.addEventListener('fetch', event => {
  const url = new URL(event.request.url)
  url.hash = url.search = ''
  const key = ['KengGo.html', 'index.html'].some(name => url.href === root + name) ? root : url.href
  if (event.request.method !== 'GET' || (key !== root && key !== notices)) return
  event.respondWith((async () => {
    const cache = await caches.open(cacheName)
    return await cache.match(key) || fetch(event.request)
  })())
})
