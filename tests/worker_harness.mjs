// Test adapter for a dedicated worker: serve the local build as fetch responses.
// The inference implementation is imported unchanged from dist.
import {parentPort} from 'node:worker_threads'
import {readFile} from 'node:fs/promises'
globalThis.self=globalThis
self.location={href:new URL('../dist/worker.mjs',import.meta.url).href,origin:'https://example.invalid'}
self.postMessage=message=>parentPort.postMessage(message)
globalThis.fetch=async url=>new Response(await readFile(new URL(url,self.location.href)))
await import('../dist/worker.mjs')
parentPort.on('message',data=>self.onmessage({data}))
