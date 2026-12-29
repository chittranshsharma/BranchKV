import type { InferenceSession, Tensor } from 'onnxruntime-web'
import gpuBinary from 'onnxruntime-web/ort-wasm-simd-threaded.asyncify.wasm?url'
import cpuBinary from 'onnxruntime-web/ort-wasm-simd-threaded.wasm?url'
import { Tokenizer } from '@huggingface/tokenizers'
import { cacheInfo, cacheNames, checkLength, modelRoot, MODEL_BYTES, nextToken, promptText,
  type Provider, type Request, type Reply } from './browser-model'

// A single worker owns one model. Nothing derived from user input is sent over the network.
let ort:typeof import('onnxruntime-web')
async function runtime(gpu:boolean){
  ort=gpu?await import('onnxruntime-web/webgpu'):await import('onnxruntime-web/wasm')
  ort.env.wasm.numThreads=1
  ort.env.wasm.wasmPaths={wasm:new URL(gpu?gpuBinary:cpuBinary,location.href).href}
  ort.env.logLevel='error'
}
const send=(reply:Reply)=>self.postMessage(reply)
const progress=(label:string, fraction?:number)=>send({type:'progress',label,fraction})

const files={
  'tokenizer.json':[2104556,'9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c'],
  'tokenizer_config.json':[3764,'4ec77d44f62efeb38d7e044a1db318f6a939438425312dfa333b8382dbad98df'],
  'onnx/model_q4.onnx':[MODEL_BYTES,'933577110303a2964096d19b6f15d3b4639bef7f99481ac0b61d9f3ad72f392a'],
} as const

async function verified(data:Uint8Array<ArrayBuffer>,hash:string){
  const digest=new Uint8Array(await crypto.subtle.digest('SHA-256',data))
  return Array.from(digest,n=>n.toString(16).padStart(2,'0')).join('')===hash
}

async function asset(file:keyof typeof files) {
  const url=modelRoot+file
  const [size,hash]=files[file]
  let cache:Cache|undefined
  try {
    cache=await caches.open('branchkv-model-v1')
    const hit=await cache.match(url)
    if(hit){
      const data=new Uint8Array(await hit.arrayBuffer())
      if(data.length===size && await verified(data,hash))return data
      await cache.delete(url)
    }
  }catch{ /* Private windows and storage limits can disable persistent caching. */ }

  if(size===MODEL_BYTES)progress('Downloading model',0)
  const response=await fetch(url,{credentials:'omit',referrerPolicy:'no-referrer',cache:'no-store'})
  if(!response.ok || !response.body) throw Error('Model download failed ('+response.status+'). Retry when Hugging Face is available.')
  const reader=response.body.getReader()
  const data=new Uint8Array(size)
  let position=0, last=0
  while(true){
    const {value,done}=await reader.read()
    if(done) break
    if(position+value.length>size) throw Error('Unexpected download size. Retry the download.')
    data.set(value,position)
    position+=value.length
    if(size===MODEL_BYTES && performance.now()-last>90){
      progress('Downloading model',position/size)
      last=performance.now()
    }
  }
  if(position!==size || !await verified(data,hash)) throw Error('Model verification failed. Please retry.')
  try {await cache?.put(url,new Response(data))}catch{ /* Inference still works without storage. */ }
  return data
}

let tokenizer:Tokenizer|undefined
let session:InferenceSession|undefined
let provider:Provider='WASM'
async function init(cpu:boolean){
  if(session)return session
  progress('Checking model cache')
  const model=await asset('onnx/model_q4.onnx')
  if(!cpu && 'gpu' in navigator){
    try{
      progress('Starting WebGPU')
      await runtime(true)
      await ort.env.webgpu.device
      const preferredOutputLocation=Object.fromEntries(cacheNames.map(name=>['present.'+name, 'gpu-buffer' as const]))
      session=await ort.InferenceSession.create(model,{executionProviders:['webgpu'],preferredOutputLocation,logSeverityLevel:3})
      provider='WebGPU'
      return session
    }catch{ /* The same verified model can run in WebAssembly. */ }
  }
  progress('Starting CPU engine')
  await runtime(false)
  provider='WASM'
  session=await ort.InferenceSession.create(model,{executionProviders:['wasm'],logSeverityLevel:3})
  return session
}

async function generate({prompt,limit,cpu}:Request) {
  if(!tokenizer){
    progress('Loading tokenizer')
    const json=async(name:'tokenizer.json'|'tokenizer_config.json')=>JSON.parse(new TextDecoder().decode(await asset(name)))
    tokenizer=new Tokenizer(await json('tokenizer.json'),await json('tokenizer_config.json'))
  }
  const input=tokenizer.encode(promptText(prompt),{add_special_tokens:false}).ids
  checkLength(input.length,limit)
  const model=await init(cpu)
  send({type:'ready',provider})
  const start=performance.now()
  let first:number|null=null
  let past=0
  let cache:Record<string,Tensor>={}
  const output:number[]=[]
  let ids:number[]=[]
  // Prefill in bounded chunks to avoid a full prompt × vocabulary logits buffer.
  // Consume every sampled token before displaying it, including the final one.
  while(true){
    const prefill=past<input.length
    if(prefill)ids=input.slice(past,past+32)
    const n=ids.length
    const feeds:Record<string,Tensor>={
      input_ids:new ort.Tensor('int64',BigInt64Array.from(ids,BigInt),[1,n]),
      attention_mask:new ort.Tensor('int64',new BigInt64Array(past+n).fill(1n),[1,past+n]),
      position_ids:new ort.Tensor('int64',BigInt64Array.from(ids,(_,i)=>BigInt(i+past)),[1,n]),
    }
    for(const name of cacheNames) {
      feeds['past_key_values.'+name]=cache['present.'+name]??new ort.Tensor('float32',new Float32Array(0),[1,3,0,64])
    }
    const result=await model.run(feeds)
    const {positions,bytes}=cacheInfo(result,past+n)
    if(provider==='WebGPU' && cacheNames.some(name=>result['present.'+name].location!=='gpu-buffer')){
      throw Error('Unexpected cache location. Retry in CPU mode.')
    }
    for(const t of Object.values(cache))t.dispose()
    cache=result
    past=positions
    if(!prefill) output.push(ids[0])
    const elapsed=performance.now()-start
    if(!prefill && first===null)first=elapsed
    const text=output.length?tokenizer.decode(output,{skip_special_tokens:true}).replace(/�+$/u,''):''
    send({type:'frame',sample:{input:positions-output.length,generated:output.length,bytes,elapsed,first,text}})
    if(past<input.length)continue
    const capped=output.length>=limit
    const next=capped?2:nextToken(result.logits.data as Float32Array,49152)
    if(capped||next<=2){
      for(const t of Object.values(cache))t.dispose()
      send({type:'done',reason:capped?'Token limit':'End of response'})
      return
    }
    ids=[next]
  }
}

self.onmessage=({data}:MessageEvent<Request>)=>{
  generate(data).catch(error=>{
    const text=error instanceof Error ? error.message : ''
    const message=/^(The formatted|Choose |Model |Unexpected |Non-finite|Enter a prompt)/.test(text)?text:
      /fetch|network|download|load failed/i.test(text)?'Download interrupted. Check your connection and retry.':
      'The browser could not run this model. Try CPU mode or close memory-heavy tabs.'
    send({type:'error',message})
  })
}
