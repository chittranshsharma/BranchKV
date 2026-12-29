import type { InferenceSession, Tensor } from 'onnxruntime-web'
import gpuBinary from 'onnxruntime-web/ort-wasm-simd-threaded.asyncify.wasm?url'
import cpuBinary from 'onnxruntime-web/ort-wasm-simd-threaded.wasm?url'
import { Tokenizer } from '@huggingface/tokenizers'
import { cacheInfo, cacheNames, modelRoot, MODEL_BYTES, nextToken, prepareInputs,
  type Inputs, type Provider, type Request, type Reply, type Sample } from './browser-model'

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

async function generate(request:Request) {
  if(!tokenizer){
    progress('Loading tokenizer')
    const json=async(name:'tokenizer.json'|'tokenizer_config.json')=>JSON.parse(new TextDecoder().decode(await asset(name)))
    tokenizer=new Tokenizer(await json('tokenizer.json'),await json('tokenizer_config.json'))
  }
  const codec=tokenizer
  const inputs=prepareInputs(request,text=>codec.encode(text,{add_special_tokens:false}).ids)
  const model=await init(request.cpu)
  send({type:'ready',provider})
  await runInference(inputs,request.limit,{
    Tensor:ort.Tensor, provider, send,
    run:feeds=>model.run(feeds),
    decode:ids=>codec.decode(ids,{skip_special_tokens:true}),
  })
}

type Tensors=Record<string,Tensor>
type Engine={
  Tensor:typeof Tensor
  provider:Provider
  run:(feeds:Tensors)=>Promise<Tensors>
  decode:(ids:number[])=>string
  send:(reply:Reply)=>void
}
type Sequence={
  input:number[]
  output:number[]
  next:number
  sample:Sample
  cache?:Tensors
}

function sequence(input:number[]):Sequence {
  return {input,output:[],next:0,sample:{input:0,generated:0,bytes:0,elapsed:0,first:null,text:''}}
}

function release(state:Sequence) {
  if(!state.cache)return
  for(const tensor of Object.values(state.cache)) tensor.dispose()
  state.cache=undefined
}

export async function runInference({input,branches}:Inputs, limit:number, {Tensor,provider,run,decode,send}:Engine) {
  const start=performance.now()
  const root=sequence(input)
  const answers=branches?branches.map(sequence):[root]
  let reused=false

  async function step(state:Sequence) {
    // A branch borrows the root only for its first call. It owns only its own outputs.
    const previous=state.cache?state:root
    const past=previous.sample.input+previous.sample.generated
    const prefill=past<state.input.length
    // Bound the size of the prompt × vocabulary logits buffer.
    const ids=prefill?state.input.slice(past,past+32):[state.next]
    const n=ids.length
    const feeds:Tensors={
      input_ids:new Tensor('int64',BigInt64Array.from(ids,BigInt),[1,n]),
      attention_mask:new Tensor('int64',new BigInt64Array(past+n).fill(1n),[1,past+n]),
      position_ids:new Tensor('int64',BigInt64Array.from(ids,(_,i)=>BigInt(i+past)),[1,n]),
    }
    for(const name of cacheNames) {
      feeds['past_key_values.'+name]=previous.cache?.['present.'+name]??new Tensor('float32',new Float32Array(0),[1,3,0,64])
    }
    const result=await run(feeds)
    release(state)
    state.cache=result
    const {positions,bytes}=cacheInfo(result,past+n)
    if(provider==='WebGPU' && cacheNames.some(name=>result['present.'+name].location!=='gpu-buffer')){
      throw Error('Unexpected cache location. Retry in CPU mode.')
    }
    // Report only answer tokens already consumed by the model, including the final one.
    const output=state.output
    if(!prefill) output.push(ids[0])
    const elapsed=performance.now()-start
    const first=state.sample.first??(prefill?null:elapsed)
    const text=output.length?decode(output).replace(/�+$/u,''):''
    state.sample={input:positions-output.length,generated:output.length,bytes,elapsed,first,text}
    if(positions>=state.input.length && output.length<limit && (!branches || state!==root)){
      state.next=nextToken(result.logits.data as Float32Array,49152)
    }else state.next=0

    if(branches){
      if(!reused && answers.every(answer=>answer.cache)){
        reused=true
        release(root)
      }
      send({type:'frame',sample:root.sample,fork:{
        shared:root.sample.input,branches:[answers[0].sample,answers[1].sample],reused,
      }})
    }else send({type:'frame',sample:root.sample})
  }

  try{
    while(root.sample.input<input.length) await step(root)
    // Finish both suffixes before alternating answer tokens. EOS stops just its branch.
    if(branches) for(const answer of answers) {
      while(answer.sample.input<answer.input.length) await step(answer)
    }
    while(answers.some(answer=>answer.next>2)){
      for(const answer of answers) if(answer.next>2) await step(answer)
    }
    const capped=answers.some(answer=>answer.output.length===limit)
    send({type:'done',reason:capped?'Token limit':'End of response'})
  }finally{
    for(const answer of answers) release(answer)
    if(branches) release(root)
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
