import {cropNames,outcomes} from './text.mjs'

const $ = id => document.getElementById(id)
const crops = [...document.querySelectorAll('input[name=crop]')]
const modal = $('modal')
const body = $('body')
const language = $('language')
const historyKey='cropsaathi.checks.v1'
const repo='https://github.com/mohantripathi90706-svg/CropSaathi'
function read(key,fallback){
  try{return JSON.parse(localStorage.getItem(key))??fallback}catch{return fallback}
}
function write(key,value){
  try{localStorage.setItem(key,JSON.stringify(value));return true}catch{return false}
}
let hi=read('cropsaathi.hi',false)===true
let checks=read(historyKey,[])
if(!Array.isArray(checks))checks=[]
let spec, photoURL, pixels, example=false, latest, worker, timer, stream, request=0, stage
let errorText, page='form'
const t=(en,hin)=>hi?hin:en
const cropName=key=>cropNames[key]?.[+hi]||''
const selected=()=>crops.find(c=>c.checked)?.value
const summary=r=>outcomes[r.status==='ok'?r.label.slice(r.crop.length+1):r.status]||outcomes.low_confidence
const tr=[...document.querySelectorAll('[data-hi]')].map(el=>[el,el.textContent])

function translate(){
  document.documentElement.lang=language.value=hi?'hi':'en'
  for(const [el,en] of tr) el.textContent=t(en,el.dataset.hi)
  document.title=t('CropSaathi · Leaf health check','CropSaathi · पत्ते की जाँच')
  if(latest)renderResult()
  if(stage)showStage(stage)
  if(errorText)warn(...errorText)
}
language.onchange=()=>{hi=language.value==='hi';write('cropsaathi.hi',hi);translate()}
translate()

async function manifest(){
  if(!spec){
    const r=await fetch('./release.json')
    if(!r.ok)throw Error('release')
    spec=await r.json()
  }
  return spec
}
function show(next){
  page=next
  for(const id of ['form','busy','result'])$(id).hidden=id!==next
  if($('checker').getBoundingClientRect().top<0 || innerWidth<=900)
    $('checker').scrollIntoView({block:'nearest'})
}
function warn(en,hin){
  errorText=en?[en,hin]:null
  $('warning').hidden=!en
  $('warning').textContent=en?t(en,hin):''
}
function clearPhoto(){
  request++
  if(photoURL)URL.revokeObjectURL(photoURL)
  pixels=photoURL=latest=null
  example=false
  $('preview').removeAttribute('src')
  $('resultPhoto').removeAttribute('src')
  $('photo').hidden=true
  $('samples').hidden=$('drop').hidden=false
  warn()
}
function reset(){
  stopWorker()
  clearPhoto()
  crops.forEach(c=>c.checked=false)
  show('form')
}
$('remove').onclick=clearPhoto
$('reset').onclick=reset
$('edit').onclick=()=>{latest=null;show('form')}
crops.forEach(c=>c.onchange=()=>warn())
$('choose').onclick=()=> $('file').click()
$('drop').onclick=e=>{if(!e.target.closest('button'))$('file').click()}
for(const id of ['file','capture']){
  $(id).onchange=e=>{
    const file=e.target.files[0]
    e.target.value=''
    if(file)load(file)
  }
}
for(const event of ['dragenter','dragover','dragleave','drop']){
  $('drop').addEventListener(event,e=>{
    e.preventDefault()
    $('drop').classList.toggle('drag',event==='dragover'||event==='dragenter')
    if(event==='drop'&&e.dataTransfer.files.length)load(e.dataTransfer.files[0])
  })
}
async function load(file,sample=null){
  const token=++request
  warn()
  if(file.size>15*1024*1024)return warn('Choose a photo under 15 MB.','15 MB से छोटी फ़ोटो चुनें।')
  if(!['image/jpeg','image/webp','image/png'].includes(file.type))
    return warn('Use a JPG, PNG or WebP photo.','JPG, PNG या WebP फ़ोटो चुनें।')
  const url=URL.createObjectURL(file)
  try{
    const img=new Image()
    img.src=url
    await img.decode()
    if(token!==request){URL.revokeObjectURL(url);return}
    const w=img.naturalWidth,h=img.naturalHeight
    if(Math.min(w,h)<120||Math.max(w,h)/Math.min(w,h)>5||w*h>52000000){
      URL.revokeObjectURL(url)
      return warn('Use a regular photo, at least 120 pixels per side and at most 52 megapixels.','कम से कम 120 पिक्सेल चौड़ी और ऊँची, अधिकतम 52 मेगापिक्सेल की सामान्य फ़ोटो चुनें।')
    }
    const canvas=document.createElement('canvas')
    const factor=Math.min(1,2048/Math.max(w,h))
    canvas.width=Math.round(w*factor)
    canvas.height=Math.round(h*factor)
    const ctx=canvas.getContext('2d',{alpha:false})
    ctx.imageSmoothingQuality='high'
    ctx.drawImage(img,0,0,canvas.width,canvas.height)
    pixels=ctx.getImageData(0,0,canvas.width,canvas.height)
    if(photoURL)URL.revokeObjectURL(photoURL)
    photoURL=url
    example=!!sample
    $('preview').src=url
    $('drop').hidden=$('samples').hidden=true
    $('photo').hidden=false
    if(sample){
      crops.find(c=>c.value===sample.crop).checked=true
      await run()
    }else if(!selected())warn('Choose the crop above to continue.','जाँच के लिए ऊपर फ़सल चुनें।')
    else $('analyze').focus({preventScroll:true})
  }catch{
    URL.revokeObjectURL(url)
    if(token===request)warn('Could not open the photo. Try another one.','फ़ोटो नहीं खुली। दूसरी फ़ोटो चुनें।')
  }
}
for(const btn of document.querySelectorAll('[data-sample]')){
  btn.onclick=async()=>{
    const token=++request
    try{
      const sample=(await manifest()).samples.find(x=>x.image===btn.dataset.sample)
      const img=await fetch('./img/'+sample.image+'.jpg')
      if(!img.ok)throw Error()
      const blob=await img.blob()
      if(token===request)await load(blob,sample)
    }catch{if(token===request)warn('Sample unavailable. Please reconnect and try again.','नमूना नहीं खुला। इंटरनेट जाँचकर फिर कोशिश करें।')}
  }
}

function stopWorker(){
  clearTimeout(timer)
  worker?.terminate()
  worker=null
  stage=null
}
function showStage(s){
  stage=s
  $('stage').textContent=s==='infer'?t('Comparing leaf patterns…','पत्ते के लक्षण जाँचे जा रहे हैं…'):
    t('Preparing the on-device model. The first check downloads about 28 MB.','मॉडल तैयार हो रहा है। पहली बार लगभग 28 MB डाउनलोड होगा।')
}
function fail(kind){
  stopWorker()
  show('form')
  if(kind==='integrity')warn('Model verification failed. Refresh before trying again.','मॉडल की पुष्टि नहीं हुई। पेज फिर से खोलें।')
  else warn('The check could not finish. Check your connection and use an updated browser, then try again.','जाँच पूरी नहीं हुई। इंटरनेट जाँचें और नया ब्राउज़र इस्तेमाल करके फिर कोशिश करें।')
}
async function run(){
  if(!pixels||page!=='form')return
  const crop=selected()
  if(!crop){warn('Choose your crop first.','पहले फ़सल चुनें।');crops[0].focus();return}
  const token=++request
  warn()
  show('busy')
  $('progress').removeAttribute('value')
  showStage(worker?'infer':'download')
  timer=setTimeout(()=>{request++;fail()},150000)
  try{
    const release=await manifest()
    if(token!==request)return
    worker??=new Worker(new URL('./worker.mjs',import.meta.url),{type:'module'})
    worker.onerror=()=>{if(token===request)fail()}
    worker.onmessage=({data})=>{
      if(token!==request)return
      if(data.error)return fail(data.error)
      if(data.progress!==undefined){
        $('progress').value=data.progress
        showStage(data.progress>90?'infer':'download')
        return
      }
      clearTimeout(timer)
      stage=null
      latest={...data.result,at:Date.now(),crop,example,version:release.version}
      if(!example){
        checks=[latest,...checks].slice(0,20)
        write(historyKey,checks)
      }
      renderResult()
      show('result')
      $('checker').focus({preventScroll:true})
    }
    worker.postMessage({image:pixels,crop,spec:release})
  }catch{if(token===request)fail()}
}
$('analyze').onclick=run
$('cancel').onclick=()=>{request++;stopWorker();show('form')}
function renderResult(){
  const s=summary(latest)
  $('resultPhoto').src=photoURL
  $('resultCrop').textContent=cropName(latest.crop)+(latest.example?t(' · Sample photo',' · नमूना फ़ोटो'):'')
  $('verdict').textContent=s[+hi]
  $('explain').textContent=s[2+Number(hi)]
  $('score').textContent=latest.status==='ok'?t('Model confidence ','मॉडल का विश्वास ')+Math.round(latest.score*100)+'%':''
  $('runtime').textContent=latest.elapsed!=null?
    t('On-device check','डिवाइस पर जाँच')+' · '+latest.elapsed+' ms · v'+latest.version:''
}
function menu(open){
  $('navigation').classList.toggle('open',open)
  $('menu').setAttribute('aria-expanded',String(open))
}
$('menu').onclick=()=>menu(!$('navigation').classList.contains('open'))
document.addEventListener('click',e=>{if(!e.target.closest('header'))menu(false)})
document.addEventListener('keydown',e=>{if(e.key==='Escape')menu(false)})
$('home').onclick=()=>{menu(false);$('checker').scrollIntoView({block:'nearest'});$('checker').focus({preventScroll:true})}
function openModal(title){
  menu(false)
  $('title').textContent=title
  body.replaceChildren()
  if(!modal.open)modal.showModal()
  modal.scrollTop=0
}
function stopCamera(){stream?.getTracks().forEach(track=>track.stop());stream=null}
$('close').onclick=()=>modal.close()
modal.addEventListener('close',()=>{stopCamera();body.replaceChildren()})
modal.onclick=e=>{
  if(e.target!==modal)return
  const r=modal.getBoundingClientRect()
  if(e.clientX<r.left||e.clientX>r.right||e.clientY<r.top||e.clientY>r.bottom)modal.close()
}
function add(tag,txt,parent=body){
  const el=document.createElement(tag)
  el.textContent=txt
  parent.append(el)
  return el
}
function guide(){
  openModal(t('How it works','कैसे काम करता है'))
  for(const [heading,desc] of [
    [t('1. Choose a crop','1. फ़सल चुनें'),t('Pick maize, potato, rice or tomato. Other plants are not supported.','मक्का, आलू, धान या टमाटर चुनें। अभी केवल यही चार फ़सलें उपलब्ध हैं।')],
    [t('2. Add one leaf photo','2. एक पत्ते की फ़ोटो जोड़ें'),t('Use your camera or choose a photo from your device. You can also try one of the three sample photos.','कैमरा खोलें या अपने डिवाइस से फ़ोटो चुनें। तीन नमूनों में से कोई एक भी आज़मा सकते हैं।')],
    [t('3. Check the leaf','3. पत्ता जाँचें'),t('Tap Check leaf. A model runs privately on your device. The first check needs an internet connection and about 28 MB.','पत्ता जाँचें दबाएँ। मॉडल इसी डिवाइस पर चलता है। पहली जाँच में इंटरनेट और लगभग 28 MB डेटा की ज़रूरत है।')],
    [t('4. Review the result','4. नतीजा देखें'),t('A low score or a crop mismatch may prompt you to try again. Even a strong match can be wrong. Confirm with a local expert.','कम विश्वास या ग़लत फ़सल पर फिर से फ़ोटो माँगी जा सकती है। पक्का दिखने वाला नतीजा भी ग़लत हो सकता है। कृषि विशेषज्ञ से पुष्टि करें।')]
  ]){add('h3',heading);add('p',desc)}
}
function tips(){
  openModal(t('How to take a good photo','अच्छी फ़ोटो कैसे लें'))
  add('img','').src='./img/blight.jpg'
  add('h3',t('One leaf, up close','एक पत्ता, पास से'))
  add('p',t('Fill most of the frame with one affected leaf. Keep the spots near the centre and use a plain background.','एक प्रभावित पत्ता फ़ोटो में बड़ा दिखना चाहिए। दाग बीच में रखें और पीछे सादी जगह चुनें।'))
  add('h3',t('Use soft daylight','हल्की धूप चुनें'))
  add('p',t('Avoid flash, deep shadows and glare. Keep the leaf in focus and hold the camera steady.','फ़्लैश, तेज़ चमक और गहरी छाया से बचें। कैमरा स्थिर रखें और पत्ते पर फ़ोकस करें।'))
  add('h3',t('Check the crop','फ़सल जाँचें'))
  add('p',t('Use only maize, potato, rice or tomato. The model may give a confident result for an unsupported plant or object.','केवल मक्का, आलू, धान या टमाटर चुनें। दूसरी चीज़ों पर भी मॉडल ग़लत नतीजा दिखा सकता है।'))
  add('button',t('Got it','समझ गया')).onclick=()=>modal.close()
  body.lastChild.className='primary wide'
}
function historyPanel(){
  openModal(t('My checks','पिछली जाँचें'))
  add('p',t('The last 20 results stay in this browser. Photos and sample checks are never saved.','आख़िरी 20 नतीजे इसी ब्राउज़र में रहते हैं। फ़ोटो और नमूनों की जाँचें सेव नहीं होतीं।'))
  if(!checks.length){add('h3',t('No checks yet','अभी कोई जाँच नहीं हुई'));return}
  for(const check of checks){
    const row=add('div','')
    row.className='record'
    add('strong',cropName(check.crop)+' · '+summary(check)[+hi],row)
    add('small',new Date(check.at).toLocaleString(hi?'hi-IN':'en-IN',{dateStyle:'medium',timeStyle:'short'})+
      (check.score?' · '+Math.round(check.score*100)+'%':'')+' · v'+check.version,row)
  }
  const clear=add('button',t('Clear history','पिछले नतीजे हटाएँ'))
  clear.className='link'
  clear.onclick=()=>{
    if(!confirm(t('Delete all results on this device?','इस डिवाइस के सभी नतीजे हटाएँ?')))return
    checks=[]
    write(historyKey,checks)
    historyPanel()
  }
}
async function about(){
  openModal(t('About CropSaathi','CropSaathi के बारे में'))
  add('p',t('Built by Mohan Tripathi for a quick first look at one leaf. It checks 11 disease categories and a healthy class for each of four crops.','मोहन त्रिपाठी ने पत्ते की शुरुआती जाँच के लिए यह ऐप बनाया है। यह चार फ़सलों में कुल 11 रोगों और हर फ़सल के स्वस्थ पत्तों को पहचानता है।'))
  add('h3',t('What a result means','नतीजे का मतलब'))
  add('p',t('The score measures how strongly the model favours a label. It does not measure damage or guarantee a diagnosis. Field accuracy is unverified. A photo cannot rule out other conditions.','स्कोर बताता है कि मॉडल ने किस श्रेणी को कितना महत्व दिया। इससे नुकसान का स्तर या पक्का निदान नहीं मिलता। खेतों में सटीकता की पुष्टि अभी नहीं हुई है।'))
  add('h3',t('Model and performance','मॉडल और प्रदर्शन'))
  const dl=add('dl','')
  function stat(key,val){add('dt',key,dl);add('dd',val,dl)}
  const links=add('p','')
  for(const [url,name] of [[repo,t('Source code','सोर्स कोड')],[repo+'/blob/main/docs/operations.md',t('MLOps','एमएलओप्स')],['./credits.txt',t('Credits','स्रोत')]]){
    if(links.childElementCount)links.append(' · ')
    const a=add('a',name,links);a.href=url;a.target='_blank';a.rel='noopener'
  }
  try{
    const m=await manifest()
    stat(t('Model','मॉडल'),m.architecture)
    stat(t('Release','संस्करण'),'v'+m.version)
    stat(t('Engine','इंजन'),'ONNX Runtime Web')
    stat(t('Model size','मॉडल का आकार'),(m.bytes/1e6).toFixed(2)+' MB')
    stat('SHA-256',m.sha256.slice(0,12)+'…')
    const times=checks.map(c=>c.elapsed).filter(Number.isFinite).sort((a,b)=>a-b)
    if(times.length)stat(t('Local median latency','स्थानीय माध्यिका समय'),times[Math.floor(times.length/2)]+' ms')
  }catch{add('dt',t('Model details unavailable offline.','मॉडल की जानकारी उपलब्ध नहीं है।'),dl)}
}
const panels={history:historyPanel,tips,guide,about}
for(const b of document.querySelectorAll('[data-open]'))b.onclick=panels[b.dataset.open]
$('camera').onclick=async()=>{
  if(matchMedia('(pointer: coarse)').matches||!navigator.mediaDevices?.getUserMedia){
    $('capture').click();return
  }
  openModal(t('Take a photo','फ़ोटो लें'))
  body.append($('cam').content.cloneNode(true))
  const video=body.querySelector('video'),snap=$('snap'),msg=body.querySelector('p')
  msg.textContent=t('Allow camera access when prompted.','कैमरा इस्तेमाल करने की अनुमति दें।')
  snap.querySelector('span').textContent=t('Take photo','फ़ोटो लें')
  try{
    const tracks=await navigator.mediaDevices.getUserMedia({video:{facingMode:{ideal:'environment'},width:{ideal:1280}},audio:false})
    if(!modal.open||!video.isConnected){tracks.getTracks().forEach(track=>track.stop());return}
    stream=tracks
    video.srcObject=stream
    await video.play()
    snap.disabled=false
    msg.textContent=t('Keep the leaf in the centre.','पत्ता बीच में रखें।')
    snap.onclick=()=>{
      const frame=document.createElement('canvas')
      frame.width=video.videoWidth;frame.height=video.videoHeight
      frame.getContext('2d').drawImage(video,0,0)
      frame.toBlob(blob=>{if(blob)load(blob)},'image/jpeg',.94)
      modal.close()
    }
  }catch{
    if(!video.isConnected)return
    stopCamera()
    video.hidden=true
    msg.textContent=t('Camera unavailable. Allow camera access or choose a saved photo.','कैमरा उपलब्ध नहीं है। कैमरे की अनुमति दें या सेव की हुई फ़ोटो चुनें।')
    snap.disabled=false
    snap.textContent=t('Upload photo','फ़ोटो चुनें')
    snap.onclick=()=>{modal.close();$('file').click()}
  }
}
window.addEventListener('pagehide',stopCamera)
if('serviceWorker' in navigator)navigator.serviceWorker.register('./sw.js').catch(()=>{})
