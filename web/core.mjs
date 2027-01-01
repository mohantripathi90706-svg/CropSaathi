// Pillow-compatible bilinear filtering, including antialiasing when reducing.
// Compute only the pixels used by the center crop. Resolve .5 ties to even.
const roundEven = x => x % 2 === .5 ? Math.floor(x) : Math.round(x)
function weights(length, scaled, size) {
  const ratio = length / scaled, support = Math.max(1, ratio)
  const offset = roundEven((scaled - size) / 2)
  return Array.from({length:size}, (_, i) => {
    const center = (offset + i + .5) * ratio
    const first = Math.max(0, Math.floor(center - support + .5))
    const last = Math.min(length, Math.floor(center + support + .5))
    const kernel = Array.from({length:last-first}, (_, j) =>
      Math.max(0, 1 - Math.abs((first+j+.5-center) / support)))
    const total = kernel.reduce((a,b)=>a+b,0)
    return {first, kernel:kernel.map(value => Math.round(value/total * 4194304))}
  })
}

export function preprocess({data,width,height}, {size,resize,mean,std}) {
  if (width < 1 || height < 1 || data.length !== width*height*4) throw Error('pixels')
  const shorter = Math.min(width,height)
  const cols = weights(width,Math.floor(width*resize/shorter),size)
  const rows = weights(height,Math.floor(height*resize/shorter),size)
  const temp = new Uint8ClampedArray(height*size*3)
  for(let y=0;y<height;y++){
    for(let x=0;x<size;x++){
      const {first,kernel}=cols[x]
      for(let c=0;c<3;c++){
        let sum=0, base=(y*width+first)*4+c
        for(let k=0;k<kernel.length;k++)sum+=data[base+k*4]*kernel[k]
        temp[(y*size+x)*3+c]=Math.round(sum/4194304)
      }
    }
  }
  const tensor = new Float32Array(3*size*size)
  let min=255,max=0
  for(let y=0;y<size;y++){
    const {first,kernel}=rows[y]
    for(let x=0;x<size;x++){
      for(let c=0;c<3;c++){
        let sum=0,base=(first*size+x)*3+c
        for(let k=0;k<kernel.length;k++)sum+=temp[base+k*size*3]*kernel[k]
        const value=Math.round(sum/4194304)
        min=Math.min(min,value)
        max=Math.max(max,value)
        tensor[c*size*size+y*size+x]=(value/255-mean[c])/std[c]
      }
    }
  }
  return {tensor,blank:max-min<12 || max<28 || min>234}
}

export function decide(logits, crop, {labels,policy}) {
  if (logits.length!==labels.length || !logits.every(Number.isFinite)) throw Error('output')
  const max=Math.max(...logits)
  const exp=Array.from(logits,n=>Math.exp(n-max))
  const total=exp.reduce((a,b)=>a+b,0)
  const p=exp.map(v=>v/total)
  const [first,second]=p.map((_,i)=>i).sort((a,b)=>p[b]-p[a])
  const mass=p.reduce((s,v,i)=>s+(labels[i].startsWith(crop+'_') ? v : 0),0)
  if (mass<policy.mass) return {status:'crop_mismatch'}
  if (p[first]-p[second]<policy.margin) return {status:'close_call'}
  if (p[first]<policy.confidence) return {status:'low_confidence'}
  return {status:'ok',label:labels[first],score:p[first]}
}

export async function verify(buffer, expected) {
  const digest=await crypto.subtle.digest('SHA-256',buffer)
  const hex=Array.from(new Uint8Array(digest),b=>b.toString(16).padStart(2,'0')).join('')
  if(hex!==expected)throw Error('integrity')
}
