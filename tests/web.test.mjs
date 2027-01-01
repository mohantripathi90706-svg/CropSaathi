import test from 'node:test'
import assert from 'node:assert/strict'
import fs from 'node:fs'
import {decide,preprocess,verify} from '../dist/core.mjs'
import {outcomes,cropNames} from '../dist/text.mjs'
const spec=JSON.parse(fs.readFileSync('dist/release.json'))
const labels=['rice_brown_spot','rice_leaf_blast','rice_healthy','tomato_healthy']
const classify=(p,crop='rice')=>decide(p.map(Math.log),crop,{...spec,labels})
test('mismatch, margin and score follow Python policy without leaking a rejected label',()=>{
  assert.deepEqual(classify([.45,.40,.10,.05],'tomato'),{status:'crop_mismatch'})
  assert.deepEqual(classify([.45,.40,.10,.05]),{status:'close_call'})
  assert.deepEqual(classify([.50,.20,.20,.10]),{status:'low_confidence'})
  assert.equal(classify([.90,.05,.03,.02]).label,'rice_brown_spot')
})
test('invalid logits fail closed',()=>{
  assert.throws(()=>decide([1,2],'rice',spec))
  assert.throws(()=>decide(spec.labels.map(()=>NaN),'rice',spec))
})
test('every class is mapped in Hindi and English',()=>{
  for(const label of spec.labels){
    const [crop,...suffix]=label.split('_')
    assert.equal(cropNames[crop].length,2)
    assert.equal(outcomes[suffix.join('_')].length,4)
  }
})
test('blank and impossible input cannot yield a prediction',()=>{
  assert(preprocess({width:256,height:256,data:new Uint8Array(256*256*4)},spec).blank)
  assert.throws(()=>preprocess({width:0,height:5,data:[]},spec))
})
test('corrupt model fails integrity verification',async()=>{
  await assert.rejects(verify(new Uint8Array([1,2,3]),spec.sha256),/integrity/)
})
test('markup, photos, font and icon links resolve locally',()=>{
  const html=fs.readFileSync('dist/index.html','utf8')
  for(const [,asset] of html.matchAll(/(?:src|href)="\.\/([^"]+)"/g))assert(fs.existsSync('dist/'+asset),asset)
  for(const [,icon] of html.matchAll(/href="#(i-[a-z-]+)"/g))assert(html.includes('id="'+icon+'"'),icon)
  for(const [,file] of fs.readFileSync('dist/style.css','utf8').matchAll(/url\(([^)]+)\)/g))assert(fs.existsSync('dist/'+file),file)
})
test('cache version identifies the app shell even when the host appends a script',()=>{
  const version=fs.readFileSync('dist/sw.js','utf8').match(/const version='([a-f0-9]{16})'/)[1]
  const html=fs.readFileSync('dist/index.html','utf8').replace('</body>','<script></script></body>')
  assert(html.includes('name="crop-release" content="'+version+'"'))
})

test('packaged worker reports progress, withholds weak inputs, and returns a live prediction',async()=>{
  const {Worker}=await import('node:worker_threads')
  const worker=new Worker(new URL('./worker_harness.mjs',import.meta.url))
  async function scan(image,crop){
    return new Promise((resolve,reject)=>{
      const progress=[]
      const listener=message=>{
        if(message.progress!=null){progress.push(message.progress);return}
        worker.off('message',listener)
        if(message.error)reject(Error(message.error))
        else resolve({...message.result,progress})
      }
      worker.on('message',listener)
      worker.once('error',reject)
      worker.postMessage({spec,image,crop})
    })
  }
  try{
    const pixels=new Uint8ClampedArray(224*224*4)
    const image={data:pixels,width:224,height:224}
    assert.equal((await scan(image,'maize')).status,'blank')
    for(let i=0;i<pixels.length;i++)pixels[i]=(11*i+3)%256
    const r=await scan(image,'maize')
    assert(Number.isFinite(r.elapsed))
    assert(r.progress.includes(95))
    assert(['ok','close_call','low_confidence','crop_mismatch'].includes(r.status))
    assert.equal((await scan(image,'maize')).status,r.status)
  }finally{await worker.terminate()}
})
