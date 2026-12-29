export const MAX_POSITIONS = 512
export const LAYERS = 30
export const modelRoot = 'https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/resolve/12fd25f77366fa6b3b4b768ec3050bf629380bac/'
export const MODEL_BYTES = 182068553

export type Request = { prompt:string, limit:number, cpu:boolean }
export type Provider = 'WebGPU' | 'WASM'
export type Sample = {
  input:number
  generated:number
  bytes:number
  elapsed:number
  first:number|null
  text:string
}
export type Reply =
  | { type:'progress', label:string, fraction?:number }
  | { type:'ready', provider:Provider }
  | { type:'frame', sample:Sample }
  | { type:'done', reason:'End of response'|'Token limit' }
  | { type:'error', message:string }

export function promptText(prompt:string) {
  if (!prompt.trim()) throw Error('Enter a prompt first.')
  // The pinned tokenizer's single-turn chat template, including its default system message.
  return '<|im_start|>system\nYou are a helpful AI assistant named SmolLM, trained by Hugging Face<|im_end|>\n'+
    '<|im_start|>user\n'+prompt.trim()+'<|im_end|>\n<|im_start|>assistant\n'
}

export function checkLength(input:number, limit:number) {
  if (!Number.isInteger(limit)||limit<1||limit>128) throw Error('Choose 1–128 output tokens.')
  if (input+limit>MAX_POSITIONS) {
    throw Error('The formatted prompt uses '+input+' tokens. Shorten it to '+(MAX_POSITIONS-limit)+' or choose a smaller output limit.')
  }
}

export function nextToken(logits:Float32Array, vocab:number) {
  const start=logits.length-vocab
  if (start<0 || logits.length%vocab) throw Error('Invalid logits shape.')
  let best=start
  for(let i=start;i<logits.length;i++){
    if(!Number.isFinite(logits[i])) throw Error('Non-finite model output. Try CPU mode.')
    if(logits[i]>logits[best]) best=i
  }
  return best-start
}

type TensorInfo={type:string, dims:readonly number[], size:number}
export const cacheNames=Array.from({length:LAYERS},(_,i)=>[i+'.key',i+'.value']).flat()

// Observe each real output. Reject a partial or unexpected cache instead of drawing
// an allocation inferred from the length of the generated text.
export function cacheInfo(outputs:Record<string,TensorInfo>, expected:number) {
  let bytes=0
  for(const name of cacheNames){
    const t=outputs['present.'+name]
    if(!t || t.type!=='float32' || t.dims.length!==4 || t.dims[0]!==1 || t.dims[1]!==3 ||
      t.dims[2]!==expected || t.dims[3]!==64 || t.size!==expected*3*64){
      throw Error('Unexpected KV cache at '+name+'.')
    }
    bytes+=t.size*Float32Array.BYTES_PER_ELEMENT
  }
  return {positions:outputs['present.0.key'].dims[2],bytes}
}
