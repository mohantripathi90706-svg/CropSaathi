// Cache only shipped, versioned, same-origin assets. Camera frames are never requests.
const version='__RELEASE__'
const assets=/*ASSETS*/{}
const prefix='cropsaathi-shell-'
const shell=prefix+version
const large=p=>p.endsWith('.onnx')||p.endsWith('.wasm')
const locationFor=path=>new URL(path,self.registration.scope).href
const cacheKey=path=>large(path)?'cropsaathi-weights-'+assets[path]:shell
async function save(path){
  const url=locationFor(path)
  const response=await fetch(path==='index.html'?locationFor(''):url,{cache:'no-cache'})
  if(!response.ok)throw Error('Asset unavailable')
  // The host can add per-request security scripts to HTML. Check the page's
  // release marker there, and verify binary digests for all static assets.
  if(path==='index.html'){
    if(!(await response.clone().text()).includes('name="crop-release" content="'+version+'"'))
      throw Error('Unexpected shell')
  }else{
    const digest=await crypto.subtle.digest('SHA-256',await response.clone().arrayBuffer())
    if(Array.from(new Uint8Array(digest),x=>x.toString(16).padStart(2,'0')).join('')!==assets[path])throw Error('Invalid asset')
  }
  const cache=await caches.open(cacheKey(path))
  try{await cache.put(url,response.clone())}catch{/* Inference still works without persistent storage. */}
  return response
}
self.addEventListener('install',event=>{
  event.waitUntil(Promise.all(Object.keys(assets).filter(p=>!large(p)).map(save)))
})
self.addEventListener('activate',event=>{
  const keep=new Set(Object.keys(assets).map(cacheKey))
  event.waitUntil((async()=>{
    for(const name of await caches.keys()){
      if((name.startsWith(prefix)||name.startsWith('cropsaathi-weights-'))&&!keep.has(name))await caches.delete(name)
    }
    await clients.claim()
  })())
})
self.addEventListener('fetch',event=>{
  if(event.request.method!=='GET'||!event.request.url.startsWith(self.registration.scope))return
  const path=event.request.url.slice(self.registration.scope.length).split('?')[0]||'index.html'
  if(!Object.hasOwn(assets,path))return
  event.respondWith((async()=>{
    const entry=await caches.match(locationFor(path),{cacheName:cacheKey(path)})
    return entry || save(path).catch(()=>fetch(event.request))
  })())
})
