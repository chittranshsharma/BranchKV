import { useEffect, useRef, useState, type FormEvent } from 'react'
import { ArrowLeft, ArrowUpRight, Check, CircleAlert, Copy, Cpu, Layers3, Play, Square, Shuffle, Trash2, Zap } from 'lucide-react'
import PlaygroundMap from './PlaygroundMap'
import { MAX_POSITIONS, MODEL_BYTES, type Reply, type Request, type Provider, type Sample } from './browser-model'
import { bytes } from './ui'
import './playground.css'

const examples=[
  'Write one sentence about a fox flying over a forest.',
  'What is the capital of France?',
  'Write a Python function that adds two numbers.',
  'Describe a sunset on Mars in one sentence.',
]
const empty:Sample={input:0,generated:0,bytes:0,text:'',elapsed:0,first:null}
const formatTime=(ms:number)=>ms<1000?Math.round(ms)+' ms':(ms/1000).toFixed(2)+' s'

export default function Playground(){
  const [prompt,setPrompt]=useState(examples[0])
  const [example,setExample]=useState(0)
  const [limit,setLimit]=useState(64)
  const [cpu,setCpu]=useState(false)
  const [run,setRun]=useState(0)
  const [sample,setSample]=useState(empty)
  const [phase,setPhase]=useState('Ready')
  const [busy,setBusy]=useState(false)
  const [error,setError]=useState('')
  const [fraction,setFraction]=useState<number>()
  const [provider,setProvider]=useState<Provider>()
  const [copied,setCopied]=useState(false)
  const [copyError,setCopyError]=useState(false)
  const worker=useRef<Worker|null>(null)
  const out=useRef<HTMLPreElement>(null)
  const editor=useRef<HTMLTextAreaElement>(null)
  const submit=useRef<HTMLFormElement>(null)
  useEffect(()=>()=>worker.current?.terminate(),[])
  useEffect(()=>{if(out.current)out.current.scrollTop=out.current.scrollHeight},[sample.text])

  function release(){
    worker.current?.terminate()
    worker.current=null
    setProvider(undefined)
    setFraction(undefined)
    setBusy(false)
  }
  function reset(){
    setError('')
    setCopied(false)
    setCopyError(false)
    setSample(empty)
    setPhase('Ready')
    setRun(n=>n+1)
  }
  function fail(message:string){
    release()
    setError(message)
    setPhase('Interrupted')
  }
  function start(e:FormEvent){
    e.preventDefault()
    if(busy||!prompt.trim())return
    reset()
    setBusy(true)
    setPhase('Starting worker')
    try{
      const engine=worker.current??new Worker(new URL('./inference.worker.ts',import.meta.url),{type:'module'})
      worker.current=engine
      engine.onerror=()=>{if(worker.current===engine)fail('Could not start inference. Reload the page or try a recent browser with CPU mode.')}
      engine.onmessage=({data}:MessageEvent<Reply>)=>{
        if(worker.current!==engine)return
        if(data.type==='progress'){
          setPhase(data.label)
          setFraction(data.fraction)
        }else if(data.type==='ready'){
          setProvider(data.provider)
          setPhase('Reading prompt')
          setFraction(undefined)
        }else if(data.type==='frame'){
          setSample(data.sample)
          setPhase(data.sample.generated?'Generating':'Reading prompt')
        }else if(data.type==='done'){
          setBusy(false)
          setPhase(data.reason)
        }else fail(data.message)
      }
      engine.postMessage({prompt,limit,cpu} satisfies Request)
    }catch{fail('This browser could not start a model worker. Try a recent browser with WebAssembly.')}
  }
  async function copy(){
    try{ await navigator.clipboard.writeText(sample.text);setCopied(true);setCopyError(false) }
    catch{setCopyError(true)}
  }
  const positions=sample.input+sample.generated
  const speed=sample.first!==null && sample.generated>1 && sample.elapsed>sample.first?
    ((sample.generated-1)*1000/(sample.elapsed-sample.first)).toFixed(1)+' tok/s':'—'
  return <main className="playground">
    <header className="pg-header">
      <a className="brand" href="./"><img src={import.meta.env.BASE_URL+'mark.svg'} alt="" width="26" height="26"/>BranchKV</a>
      <span className="pg-title">Browser playground</span>
      <a className="pg-back" href="?trace=cuda"><ArrowLeft/>GPU replay</a>
      <a className="pg-repo" href="https://github.com/chittranshsharma/BranchKV" aria-label="View source on GitHub">GitHub <ArrowUpRight/></a>
    </header>
    <div className="pg-workspace">
      <form className="pg-entry" ref={submit} onSubmit={start}>
        <div className="pg-row">
          <label htmlFor="prompt">Your prompt</label>
          <button type="button" disabled={busy} className="pg-link" onClick={()=>{
            const next=(example+1)%examples.length
            setExample(next);setPrompt(examples[next]);editor.current?.focus()
          }}><Shuffle/>Try example</button>
        </div>
        <textarea id="prompt" ref={editor} value={prompt} disabled={busy} maxLength={2400} rows={5}
          placeholder="Ask a question or start a story…" onChange={e=>setPrompt(e.target.value)}
          onKeyDown={e=>{if(e.key==='Enter'&&(e.metaKey||e.ctrlKey)){e.preventDefault();submit.current?.requestSubmit()}}}/>
        <div className="pg-options">
          <label>Max output<select value={limit} disabled={busy} onChange={e=>setLimit(Number(e.target.value))}>
            {[16,32,64,128].map(n=><option key={n} value={n}>{n} tokens</option>)}
          </select></label>
          <label>Compute<select value={cpu?'cpu':'auto'} disabled={busy} onChange={e=>{release();reset();setCpu(e.target.value==='cpu')}}>
            <option value="auto">Auto · WebGPU</option><option value="cpu">CPU · WASM</option>
          </select></label>
        </div>
        {busy?<button type="button" key="stop" className="pg-stop" onClick={()=>{release();setPhase('Stopped')}}><Square/>Stop</button>:
        <button type="submit" key="go" className="primary" disabled={!prompt.trim()}><Play/>{error?'Retry':'Generate'}</button>}
        <div className="pg-note" aria-live="polite">
          {error?<span role="alert"><CircleAlert/>{error}</span>:busy?<><span>{phase}{fraction!==undefined?' · '+Math.floor(fraction*100)+'%':''}</span>
            {fraction!==undefined&&<progress aria-label="Model download" max={1} value={fraction}/>}</>:
          provider?'Model in memory · Prompts stay on this device.':'Prompts stay on this device · First run loads ~214 MB including the '+Math.round(MODEL_BYTES/1e6)+' MB model.'}
        </div>
      </form>
      <section className="pg-output" aria-label="Model response">
        <div className="pg-row"><h2>Response</h2>
          <span className="pg-badge" data-active={busy}>{busy?'Running':phase}</span>
          <button className="icon" aria-label="Copy response" title="Copy response" disabled={!sample.text||busy} onClick={copy}>{copied?<Check/>:<Copy/>}</button>
          <button className="icon" aria-label="Clear run" title="Clear run" disabled={busy} onClick={()=>{reset();setPrompt('');editor.current?.focus()}}><Trash2/></button>
        </div>
        <pre ref={out} aria-label="Generated text" tabIndex={0} className={sample.text?'':'pg-placeholder'}>{sample.text||
          (busy?'Waiting for the first token…':phase==='End of response'?'The model returned no text. Try a different prompt.':'Generate to watch the response and cache grow together.')}</pre>
        {copyError&&<small>Clipboard unavailable. Select the text to copy it.</small>}
        <small className="pg-warning">Small language model · Answers can be inaccurate.</small>
      </section>
      <section className="pg-monitor" aria-label="Live inference">
        <div className="pg-row pg-heading">
          <h1><Layers3/>Live KV cache</h1>
          <a href="https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct" target="_blank" rel="noreferrer">SmolLM2 · 135M · Q4<ArrowUpRight/></a>
          <span className="pg-provider">{provider==='WebGPU'?<Zap/>:<Cpu/>}{provider??(cpu?'CPU':'Auto')}</span>
        </div>
        <div className="pg-board">
          <PlaygroundMap prompt={sample.input} generated={sample.generated} limit={MAX_POSITIONS} run={run} active={busy}/>
        </div>
        <dl className="pg-stats" aria-label="Inference metrics">
          <div title="Includes the model chat template"><dt>Input tokens</dt><dd>{sample.input}</dd></div>
          <div><dt>Generated</dt><dd>{sample.generated}</dd></div>
          <div><dt>KV payload</dt><dd>{bytes(sample.bytes)}</dd></div>
          <div title="From prefill through the first cached answer token, excluding model load"><dt>First token</dt><dd>{sample.first===null?'—':formatTime(sample.first)}</dd></div>
          <div title="Tokens after the first divided by elapsed decode time"><dt>Decode</dt><dd>{speed}</dd></div>
        </dl>
        <div className="pg-scale">
          <span>30 layers · {positions} / {MAX_POSITIONS} positions</span>
          <span>Tensor payload · {busy?'Updating':'Last state'} · <a href="https://github.com/chittranshsharma/BranchKV/blob/main/docs/viewer.md#browser-playground" target="_blank" rel="noreferrer">How it works</a></span>
        </div>
      </section>
    </div>
  </main>
}
