import {preprocess,decide,verify} from './core.mjs'
let current
async function init(spec){
  const runtime=import('./ort.wasm.min.mjs')
  const res=await fetch('./'+spec.file)
  if(!res.ok)throw Error('download')
  const bytes=new Uint8Array(spec.bytes)
  const reader=res.body.getReader()
  let offset=0
  for(;;){
    const {done,value}=await reader.read()
    if(done)break
    bytes.set(value,offset)
    offset+=value.length
    postMessage({progress:Math.round(offset/spec.bytes*90)})
  }
  if(offset!==spec.bytes)throw Error('download')
  await verify(bytes,spec.sha256)
  const ort=await runtime
  ort.env.wasm.numThreads=1
  ort.env.wasm.wasmPaths=new URL('./',self.location.href).href
  const session=await ort.InferenceSession.create(bytes,{executionProviders:['wasm']})
  if(session.inputNames[0]!==spec.input || session.outputNames[0]!==spec.output)throw Error('contract')
  return {session,ort}
}
self.onmessage=async ({data:{image,crop,spec}})=>{
  try{
    const {tensor,blank}=preprocess(image,spec)
    if(blank){postMessage({result:{status:'blank'}});return}
    if(!current){postMessage({progress:0});current=init(spec)}
    const {session,ort}=await current
    postMessage({progress:95})
    const start=performance.now()
    const input=new ort.Tensor('float32',tensor,[1,3,spec.size,spec.size])
    const out=(await session.run({[spec.input]:input}))[spec.output]
    const elapsed=Math.round(performance.now()-start)
    const result=decide(out.data,crop,spec)
    input.dispose()
    out.dispose()
    postMessage({result:{...result,elapsed}})
  }catch(error){
    current=null
    postMessage({error:error.message==='integrity'?'integrity':'load'})
  }
}
