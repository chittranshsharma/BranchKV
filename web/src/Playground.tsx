import { useEffect, useRef, useState, type FormEvent } from 'react'
import { ArrowLeft, ArrowUpRight, Check, CircleAlert, Cloud, Copy, Cpu, GitFork, Layers3, MessageSquare, Monitor, Play, Square, Shuffle, Trash2, Zap } from 'lucide-react'
import CloudMonitor from './CloudMonitor'
import {runCloud,type CloudUpdate} from './cloud'
import PlaygroundMap from './PlaygroundMap'
import { MAX_POSITIONS, MODEL_BYTES, type Fork, type Reply, type Request, type Provider, type Sample } from './browser-model'
import { bytes } from './ui'
import './playground.css'

const examples=[
  'Write one sentence about a fox flying over a forest.',
  'What is the capital of France?',
  'Write a Python function that adds two numbers.',
  'Describe a sunset on Mars in one sentence.',
]
const pairs:{prompt:string,tasks:[string,string]}[]=[
  {prompt:'Answer the following question in one sentence.',
    tasks:['What is the capital of France?','What is the capital of Japan?']},
  {prompt:'A tiny fox found a telescope in the forest. Continue the story in two sentences.',
    tasks:['Give it a surprising ending.','Give it a funny ending.']},
]
const coding:{prompt:string,tasks:[string,string]}[]=[
  {prompt:'Write a short function named square that takes a number and returns its square. Write code only.',
    tasks:['Use Python.','Use JavaScript.']},
  {prompt:'Write a function that reverses a string. Return only the code.',
    tasks:['Use Python slicing.','Use a Python loop.']},
]
const labels=['A','B'] as const
const empty:Sample={input:0,generated:0,bytes:0,text:'',elapsed:0,first:null}
const emptyFork:Fork={shared:0,branches:[empty,empty],reused:false}
const tail=(branch:Sample,shared:number)=>Math.max(0,branch.input-shared)+branch.generated
const formatTime=(ms:number)=>ms<1000?Math.round(ms)+' ms':(ms/1000).toFixed(2)+' s'

function Answer({sample,busy,phase,lane}:{sample:Sample,busy:boolean,phase:string,lane?:string}){
  const out=useRef<HTMLPreElement>(null)
  const [copyState,setCopyState]=useState<'ready'|'copied'|'error'>('ready')
  useEffect(()=>{if(out.current)out.current.scrollTop=out.current.scrollHeight},[sample.text])
  async function copy(){
    try{await navigator.clipboard.writeText(sample.text);setCopyState('copied')}
    catch{setCopyState('error')}
  }
  const suffix=lane?' '+lane:''
  const placeholder=busy?'Waiting for the first token…':
    phase==='End of response'||phase==='Token limit'||phase==='Complete'?'No text returned. Try a different prompt.':
    phase==='Stopped'||phase==='Interrupted'?'No text received.':
    lane?'Answer '+lane+' will appear here.':'Generate to watch the response and cache grow together.'
  return <div className="pg-answer" data-lane={lane}>
    {lane&&<h3>Branch {lane}<small>{sample.input} in · {sample.generated} out</small></h3>}
    <button className="icon" aria-label={'Copy response'+suffix} title={'Copy response'+suffix} disabled={!sample.text||busy} onClick={copy}>
      {copyState==='copied'?<Check/>:<Copy/>}
    </button>
    <pre ref={out} aria-label={'Generated text'+suffix} tabIndex={0} className={sample.text?'':'pg-placeholder'}>{sample.text||placeholder}</pre>
    {copyState==='error'&&<small role="alert">Clipboard unavailable. Select the text to copy it.</small>}
    {copyState==='copied'&&<span className="sr" aria-live="polite">Copied response{suffix}</span>}
  </div>
}

export default function Playground(){
  const [cloud,setCloud]=useState(()=>new URLSearchParams(location.search).get('cloud')==='1')
  const [localBranch,setBranch]=useState(()=>new URLSearchParams(location.search).get('fork')==='1')
  const branch=localBranch||cloud
  const [remote,setRemote]=useState(coding[0])
  const [remoteLimit,setRemoteLimit]=useState(32)
  const [cloudUpdate,setCloudUpdate]=useState<CloudUpdate>()
  const job=useRef<AbortController|null>(null)
  const [single,setSingle]=useState(examples[0])
  const [context,setContext]=useState(pairs[0].prompt)
  const [localTasks,setLocalTasks]=useState(pairs[0].tasks)
  const tasks=cloud?remote.tasks:localTasks
  const setTasks=(value:[string,string])=>cloud?setRemote(d=>({...d,tasks:value})):setLocalTasks(value)
  const [pair,setPair]=useState(0)
  const prompt=cloud?remote.prompt:branch?context:single
  const setPrompt=(value:string)=>cloud?setRemote(d=>({...d,prompt:value})):branch?setContext(value):setSingle(value)
  const duplicate=branch&&!!tasks[0].trim()&&tasks[0].trim()===tasks[1].trim()
  const valid=!!prompt.trim()&&(!branch||(!duplicate&&tasks.every(t=>t.trim())))
  const [example,setExample]=useState(0)
  const [localLimit,setLocalLimit]=useState(64)
  const limit=cloud?remoteLimit:localLimit
  const setLimit=cloud?setRemoteLimit:setLocalLimit
  const [cpu,setCpu]=useState(false)
  const [run,setRun]=useState(0)
  const [sample,setSample]=useState(empty)
  const [fork,setFork]=useState(emptyFork)
  const [phase,setPhase]=useState('Ready')
  const [busy,setBusy]=useState(false)
  const [error,setError]=useState('')
  const [fraction,setFraction]=useState<number>()
  const [provider,setProvider]=useState<Provider>()
  const worker=useRef<Worker|null>(null)
  const editor=useRef<HTMLTextAreaElement>(null)
  useEffect(()=>()=>{worker.current?.terminate();job.current?.abort()},[])

  function release(){
    job.current?.abort()
    job.current=null
    worker.current?.terminate()
    worker.current=null
    setProvider(undefined)
    setFraction(undefined)
    setBusy(false)
  }
  function reset(){
    setCloudUpdate(undefined)
    setError('')
    setSample(empty)
    setFork(emptyFork)
    setPhase('Ready')
    setRun(n=>n+1)
  }
  function changeEngine(next:boolean){
    if(busy||cloud===next)return
    release()
    reset()
    setCloud(next)
    const url=new URL(location.href)
    if(next)url.searchParams.set('cloud','1')
    else url.searchParams.delete('cloud')
    history.replaceState(history.state,'',url)
  }
  function changeMode(next:boolean){
    if(busy||next===branch)return
    reset()
    setBranch(next)
    const url=new URL(location.href)
    if(next)url.searchParams.set('fork','1')
    else url.searchParams.delete('fork')
    history.replaceState(history.state,'',url)
  }
  function tryExample(){
    reset()
    if(cloud){
      setRemote(remote.prompt===coding[0].prompt?coding[1]:coding[0])
    }else if(branch){
      const next=(pair+1)%pairs.length
      setPair(next)
      setContext(pairs[next].prompt)
      setTasks(pairs[next].tasks)
    }else{
      const next=(example+1)%examples.length
      setExample(next)
      setSingle(examples[next])
    }
    editor.current?.focus()
  }
  function fail(message:string){
    release()
    setError(message)
    setPhase('Interrupted')
  }
  function start(e:FormEvent){
    e.preventDefault()
    if(busy||!valid)return
    reset()
    setBusy(true)
    if(cloud){
      const controller=new AbortController()
      job.current=controller
      setPhase('Joining GPU queue')
      void runCloud(prompt,tasks,limit,controller.signal,data=>{
        if(job.current!==controller)return
        setCloudUpdate(data)
        const {stage,texts,frame}=data
        const answer=(id:string,i:number)=>{
          const child=frame.branches.get(id)
          return child?{...empty,input:child.length-child.generated,generated:child.generated,text:texts[i]}:empty
        }
        setFork({...emptyFork,branches:[answer('A',0),answer('B',1)]})
        setPhase(({prefill:'Reading prompt',fork:'Sharing GPU pages',decode:'Generating answers',done:'Finishing'})[stage])
      },message=>{if(job.current===controller)setPhase(message)}).then(()=>{
        if(job.current!==controller)return
        job.current=null
        setPhase('Complete')
        setBusy(false)
      }).catch(err=>{if(job.current===controller)fail(err.message||'Cloud generation failed.')})
      return
    }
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
          if(data.fork){
            setFork(data.fork)
            setPhase(data.fork.branches.some(s=>s.generated)?'Generating answers':
              data.fork.branches[0].input?'Reading tasks':'Reading shared prompt')
          }else setPhase(data.sample.generated?'Generating':'Reading prompt')
        }else if(data.type==='done'){
          setBusy(false)
          setPhase(data.reason)
        }else fail(data.message)
      }
      engine.postMessage({prompt,limit,cpu,tasks:branch?tasks:undefined} satisfies Request)
    }catch{fail('This browser could not start a model worker. Try a recent browser with WebAssembly.')}
  }
  const [a,b]=fork.branches
  const positions=sample.input+sample.generated
  const speed=sample.first!==null && sample.generated>1 && sample.elapsed>sample.first?
    ((sample.generated-1)*1000/(sample.elapsed-sample.first)).toFixed(1)+' tok/s':'—'
  return <main className="playground" data-branch={branch} data-cloud={cloud}>
    <header className="pg-header">
      <a className="brand" href="./"><img src={import.meta.env.BASE_URL+'mark.svg'} alt="" width="26" height="26"/>BranchKV</a>
      <span className="pg-title">Playground</span>
      <div className="pg-modes pg-engines" role="group" aria-label="Inference engine">
        <button disabled={busy} aria-pressed={!cloud} onClick={()=>changeEngine(false)}><Monitor/>Browser</button>
        <button disabled={busy} aria-pressed={cloud} onClick={()=>changeEngine(true)}><Cloud/>Cloud GPU</button>
      </div>
      <a className="pg-back" href="?trace=cuda" aria-label="GPU replay"><ArrowLeft/>GPU replay</a>
      <a className="pg-repo" href="https://github.com/chittranshsharma/BranchKV" aria-label="View source on GitHub">GitHub <ArrowUpRight/></a>
    </header>
    <div className="pg-workspace">
      <form className="pg-entry" onSubmit={start} onKeyDown={e=>{
        if(e.key==='Enter'&&(e.metaKey||e.ctrlKey)){e.preventDefault();e.currentTarget.requestSubmit()}
      }}>
        {!cloud&&<div className="pg-modes" role="group" aria-label="Generation mode">
          <button type="button" disabled={busy} aria-pressed={!branch} onClick={()=>changeMode(false)}><MessageSquare/>Single</button>
          <button type="button" disabled={busy} aria-pressed={branch} onClick={()=>changeMode(true)}><GitFork/>Branch</button>
        </div>}
        <div className="pg-row">
          <label htmlFor="prompt">{branch?'Shared prompt':'Your prompt'}</label>
          <button type="button" disabled={busy} className="pg-link" onClick={tryExample}><Shuffle/>Try example</button>
        </div>
        <textarea id="prompt" ref={editor} value={prompt} disabled={busy} maxLength={cloud?4096:2400} rows={5}
          placeholder={branch?'Give both tasks the same context…':'Ask a question or start a story…'}
          onChange={e=>{if(phase!=='Ready')reset();setPrompt(e.target.value)}}/>
        {branch&&<div className="pg-tasks">
          {labels.map((lane,i)=><label key={lane} data-lane={lane}>Task {lane}
            <input value={tasks[i]} disabled={busy} maxLength={cloud?512:1200} placeholder="Add a task…" onChange={e=>{
              if(phase!=='Ready')reset()
              const next:[string,string]=[...tasks]
              next[i]=e.target.value
              setTasks(next)
            }}/>
          </label>)}
        </div>}
        <div className="pg-options">
          <label>Max output<select value={limit} disabled={busy} onChange={e=>setLimit(Number(e.target.value))}>
            {(cloud?[16,32,64]:[16,32,64,128]).map(n=><option key={n} value={n}>{n} tokens</option>)}
          </select></label>
          {!cloud&&<label>Compute<select value={cpu?'cpu':'auto'} disabled={busy} onChange={e=>{release();reset();setCpu(e.target.value==='cpu')}}>
            <option value="auto">Auto · WebGPU</option><option value="cpu">CPU · WASM</option>
          </select></label>}
        </div>
        {busy?<button type="button" key="stop" className="pg-stop" onClick={()=>{release();setPhase('Stopped')}}><Square/>Stop</button>:
        <button type="submit" key="go" className="primary" disabled={!valid}><Play/>{error?'Retry':cloud?'Fork and generate':'Generate'}</button>}
        <div className="pg-note" aria-live="polite">
          {duplicate?'Use a different task for each branch.':error?<span role="alert"><CircleAlert/>{error}</span>:busy?<><span>{phase}{fraction!==undefined?' · '+Math.floor(fraction*100)+'%':''}</span>
            {fraction!==undefined&&<progress aria-label="Model download" max={1} value={fraction}/>}</>:
          cloud?'Free ZeroGPU · Queue and daily limits apply.':
          provider?'Model in memory · Prompts stay on this device.':'Prompts stay on this device · First run loads ~214 MB including the '+Math.round(MODEL_BYTES/1e6)+' MB model.'}
          {cloud&&<small>Cloud prompts go to Hugging Face. Avoid sensitive text.</small>}
        </div>
      </form>
      <section className="pg-output" aria-label="Model response">
        <div className="pg-row"><h2>{branch?'Responses':'Response'}</h2>
          <span className="pg-badge" data-active={busy}>{busy?'Running':phase}</span>
          <button className="icon" aria-label="Clear run" title="Clear run" disabled={busy} onClick={()=>{
            reset();setPrompt('');if(branch)setTasks(['','']);editor.current?.focus()
          }}><Trash2/></button>
        </div>
        {branch?labels.map((lane,i)=><Answer key={run+lane} lane={lane} sample={fork.branches[i]} busy={busy} phase={phase}/>):
          <Answer key={run} sample={sample} busy={busy} phase={phase}/>}
        <small className="pg-warning">{cloud?'Check generated code before using it.':'Small language model · Answers can be inaccurate.'}</small>
      </section>
      {cloud?<CloudMonitor update={cloudUpdate}/>:<section className="pg-monitor" aria-label="Live inference">
        <div className="pg-row pg-heading">
          <h1><Layers3/>Live KV cache</h1>
          <a href="https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct" target="_blank" rel="noreferrer">SmolLM2 · 135M · Q4<ArrowUpRight/></a>
          <span className="pg-provider">{provider==='WebGPU'?<Zap/>:<Cpu/>}{provider??(cpu?'CPU':'Auto')}</span>
        </div>
        <div className="pg-board">
          <PlaygroundMap prompt={sample.input} generated={sample.generated} limit={MAX_POSITIONS} run={run} active={busy}
            fork={branch?{shared:fork.shared,a:tail(a,fork.shared),b:tail(b,fork.shared)}:undefined}/>
        </div>
        {branch?<dl className="pg-stats pg-fork-stats" aria-label="Inference metrics">
          <div title="Matching input tokens, including the chat template"><dt>Shared tokens</dt><dd>{fork.shared}</dd></div>
          <div title="Branches that consumed the shared KV tensors"><dt>Reused by</dt><dd>{fork.reused?'A + B':a.input?'A':'—'}</dd></div>
          <div data-lane="A"><dt>A KV payload</dt><dd>{bytes(a.bytes)}</dd></div>
          <div data-lane="B"><dt>B KV payload</dt><dd>{bytes(b.bytes)}</dd></div>
        </dl>:<dl className="pg-stats" aria-label="Inference metrics">
          <div title="Includes the model chat template"><dt>Input tokens</dt><dd>{sample.input}</dd></div>
          <div><dt>Generated</dt><dd>{sample.generated}</dd></div>
          <div><dt>KV payload</dt><dd>{bytes(sample.bytes)}</dd></div>
          <div title="From prefill through the first cached answer token, excluding model load"><dt>First token</dt><dd>{sample.first===null?'—':formatTime(sample.first)}</dd></div>
          <div title="Tokens after the first divided by elapsed decode time"><dt>Decode</dt><dd>{speed}</dd></div>
        </dl>}
        <div className="pg-scale">
          {branch?<span>One shared prefill. Each branch’s KV payload includes the full prefix.</span>:
            <span>30 layers · {positions} / {MAX_POSITIONS} positions</span>}
          <span>{!branch&&('Tensor payload · '+(busy?'Updating':'Last state')+' · ')}<a href="https://github.com/chittranshsharma/BranchKV/blob/main/docs/viewer.md#browser-playground" target="_blank" rel="noreferrer">How it works</a></span>
        </div>
      </section>}
    </div>
  </main>
}
