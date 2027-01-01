// Run the same WASM build shipped to phones without a browser or remote model service.
import * as ort from '../dist/ort.wasm.min.mjs'
import {preprocess, decide, verify} from '../dist/core.mjs'
import fs from 'node:fs'
import assert from 'node:assert/strict'
import path from 'node:path'
const tmp=process.argv[2]
const spec=JSON.parse(fs.readFileSync('dist/release.json'))
const model=fs.readFileSync('dist/'+spec.file)
await verify(model,spec.sha256)
ort.env.wasm.numThreads=1
ort.env.wasm.wasmPaths=new URL('../dist/',import.meta.url).href
const session=await ort.InferenceSession.create(model,{executionProviders:['wasm']})
const cases=JSON.parse(fs.readFileSync(path.join(tmp,'cases.json')))
const results=[]
for(const tc of cases){
  const buffer=fs.readFileSync(path.join(tmp,tc.image+'.f32'))
  const reference=new Float32Array(buffer.buffer,buffer.byteOffset,buffer.byteLength/4)
  const {tensor,blank}=preprocess({...tc,data:fs.readFileSync(path.join(tmp,tc.image+'.rgba'))},spec)
  assert(!blank)
  let difference=0
  for(let i=0;i<tensor.length;i++)difference=Math.max(difference,Math.abs(tensor[i]-reference[i]))
  assert(difference<1e-6,tc.image+' pixels differ '+difference)
  if(!tc.expected)continue
  const input=new ort.Tensor('float32',tensor,[1,3,224,224])
  const start=performance.now()
  const output=(await session.run({[spec.input]:input}))[spec.output]
  const elapsed=performance.now()-start
  const pred=decide(output.data,tc.crop,spec)
  const maxDelta=Math.max(...tc.logits.map((x,i)=>Math.abs(x-output.data[i])))
  assert(maxDelta<1e-4,'logit drift '+maxDelta)
  assert.equal(pred.status,'ok')
  assert.equal(pred.label,tc.expected)
  assert.equal(decide(output.data,'rice',spec).status,'crop_mismatch')
  results.push({sample:tc.image,expected:tc.expected,observed:pred.label,score:pred.score,
    max_delta:maxDelta,cpu_ms:tc.cpu_ms,wasm_ms:Math.round(elapsed*100)/100})
  input.dispose()
  output.dispose()
}
await session.release()
const report={model:spec.version,sha256:spec.sha256,preprocess_cases:cases.length,samples:results}
fs.mkdirSync('results',{recursive:true})
fs.writeFileSync('results/parity.json',JSON.stringify(report,null,2)+'\n')
console.table(results)
