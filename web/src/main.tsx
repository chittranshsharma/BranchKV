import { Component, lazy, Suspense, useCallback, useEffect, useRef, useState, type ReactNode } from 'react'
import { createRoot } from 'react-dom/client'
import { Box, Camera, ChevronDown, CircleAlert, CircleCheck, Cpu, Crosshair, Download, Filter, Focus, GitBranch, Keyboard, ListTree, Minus, PanelLeftClose, PanelLeftOpen, Plus, RotateCcw, Route, Search, Table, Undo2, X } from 'lucide-react'
import { inPool, slot, type Frame, type Recording } from './reducer'
import { connect, fallback, hosted, replay, replayLink, scene, traceUrl, useStore } from './store'
import { bytes, download, kind, num, pretty } from './ui'
import { CommandDialog, Dialog, presets, Presets, Rail } from './Controls'
import { Flat, Graph, Hover, Inspector, Table as PageTable } from './Panels'
import { navigate, Timeline } from './Timeline'
import type { CameraCommand, CameraOp, SceneProps } from './layout'
import '@fontsource-variable/manrope/wght.css'
import '@fontsource/ibm-plex-mono/latin-400.css'
import './style.css'

const Scene=lazy(()=>import('./Scene'))
const Playground=lazy(()=>import('./Playground'))
const narrow=window.matchMedia('(max-width: 850px)')
const supported=()=>{
  if(fallback) return false
  try {
    const gl=document.createElement('canvas').getContext('webgl2')
    gl?.getExtension('WEBGL_lose_context')?.loseContext()
    return !!gl
  } catch {return false}
}
class Guard extends Component<{children:ReactNode;fail:()=>void}> {
  componentDidCatch(){ this.props.fail() }
  render(){return this.props.children}
}
function Logo(){
  return <strong className="brand"><img src={import.meta.env.BASE_URL+'mark.svg'} alt="" width="26" height="26"/>BranchKV</strong>
}

function Help({close}:{close:()=>void}){
  const actions=[
    ['Jump to a device or RAM slot','/'],['Play or pause history','Space'],['Previous or next event','←  →'],
    ['Orbit map','R'],['Pan map','W  A  S  D'],['Zoom','+  −'],['Fit selection','F'],['Reset view','Home'],
    ['Close inspector','Esc'],['Show shortcuts','?'],
  ]
  return <Dialog name="Keyboard shortcuts" close={close}>
    <p>Drag to orbit, right-drag to pan and scroll to zoom. Use the page table to inspect any slot with a keyboard.</p>
    <dl>{actions.map(([label,key])=><div key={key}><dt>{label}</dt><dd><kbd>{key}</kbd></dd></div>)}</dl>
    <p>Play and step through recorded events without sending engine commands. {hosted?'Use the session panel to jump to a highlight.':'Return to live to edit sessions.'}</p>
  </Dialog>
}

function Header({frame,open}:{frame:Frame;open:(s:string)=>void}){
  const {connection}=useStore()
  const {backend,model,direct}=frame.config
  const {free_bytes,total_bytes}=frame.event.metrics
  const available=total_bytes!=null&&free_bytes!=null&&total_bytes>0
  const [error,setError]=useState('')
  const [saving,setSaving]=useState(false)
  async function screenshot() {
    setSaving(true)
    try {
      const {toPng}=await import('html-to-image')
      const url=await toPng(document.querySelector('main')!,{pixelRatio:1,backgroundColor:'#0c1015',
        filter:node=>!(node instanceof Element && node.matches('.tooltip, dialog, .branch-tools pre'))})
      download(url,'branchkv-'+frame.event.seq+'.png')
    } catch {
      setError('Screenshot failed. Try again after the viewport loads.')
    } finally {setSaving(false)}
  }
  return <header className="top">
    <Logo/>
    <div className="hardware" title={model+' / '+backend}><Cpu/><span>{model}</span><span>{backend==='fixture'?'CPU':'CUDA'} {direct?'Triton':'Gather'}</span></div>
    <div className="source">
      <span className="mode">{replay?'Trace':'Live'}{backend==='fixture'?' · Fixture':replay?' · CUDA':''}</span>
      {replay ? <a className="switch-trace" href={replayLink(backend==='cuda'?'trace=1':'trace=cuda')}
        aria-label={backend==='cuda'?'Open fixture recording':'Open CUDA recording'}
        title="Switch recording">{backend==='cuda'?'Fixture':'CUDA'} ↗</a>
        : <span className={'connection '+connection}><i/>{connection}</span>}
    </div>
    <div className="memory" title={available?'Device-wide VRAM used, from CUDA free and total bytes':'CUDA device telemetry unavailable for this backend'}>
      <span>VRAM <small>CUDA</small></span>
      <code>{available?bytes(total_bytes-free_bytes)+' / '+bytes(total_bytes):'Unavailable'}</code>
      <span className="bar"><i style={{width:(available?(1-free_bytes/total_bytes)*100:0)+'%'}}/></span>
    </div>
    <div className="head-actions">
      {hosted&&<a className="playground-link" href={replayLink('play=1')}>Playground</a>}
      {hosted?<a className="source-link" href="https://github.com/chittranshsharma/BranchKV" aria-label="BranchKV on GitHub" title="BranchKV on GitHub"><GitBranch/><span>GitHub ↗</span></a>:
        <button className="guide-trigger" aria-label="Guided experiments" title="Guided experiments" onClick={()=>open('guides')}><Route/><span>Experiments</span><ChevronDown/></button>}
      <button className="icon" title="Keyboard shortcuts (?)" aria-label="Keyboard shortcuts" onClick={()=>open('help')}><Keyboard/></button>
      <button className="icon" disabled={saving} aria-label="Screenshot" title="Save screenshot without generated text" onClick={screenshot}><Camera/></button>
      <button className="icon" title="Download redacted trace" aria-label="Download trace" onClick={()=>download(replay?traceUrl:'/api/trace','branchkv.jsonl')}><Download/></button>
    </div>
    {error&&<button className="error" onClick={()=>setError('')}>{error}<X/></button>}
  </header>
}

const modes=[['Memory map',Box],['Branch graph',GitBranch],['Page table',Table]] as const
const shortcuts: Record<string,CameraOp>={r:'Rotate',w:'Up',a:'Left',s:'Down',d:'Right',f:'Fit',Home:'Reset','+':'In','=':'In','-':'Out'}
const types=['All','Shared','Private','Transfer','Free','Device','RAM']

function View({frame,h}:{frame:Frame;h:Recording}) {
  const {cursor,live,failure,result,connection}=useStore()
  const [rail,setRail]=useState(!narrow.matches)
  const [budget,setBudget]=useState(16)
  const [mode,setMode]=useState(0)
  const [dialog,setDialog]=useState('')
  const [guide,setGuide]=useState('')
  const [filter,setFilter]=useState('All')
  const [hint,setHint]=useState<{key:string;x:number;y:number}>()
  const [pin,setPin]=useState<string|undefined>(scene==='shared'?'g0':scene?frame.event.dst:undefined)
  const [focus,setFocus]=useState<string>()
  const [webgl,setWebgl]=useState(supported)
  const [cmd,setCmd]=useState<CameraCommand>({op:scene==='copy'?'Fit':'Isometric'})
  const jump=useRef<HTMLInputElement>(null)
  const current=(focus&&frame.branches.get(focus))||frame.branches.values().next().value
  const c=frame.config
  const e=frame.event
  const page=pin&&inPool(pin,c)?slot(pin,frame):undefined
  const owners=page?.owners||[]
  const active=focus&&frame.branches.has(focus)?focus:undefined
  const guideText=presets.find(p=>p.name===guide)
  const select=useCallback((key?:string)=>{
    setPin(key)
    setHint(undefined)
    if(key&&narrow.matches) setRail(false)
  },[])
  const pick=(id:string)=>{
    setFocus(id)
    if(narrow.matches) {select();setRail(false)}
  }
  const close=()=>setDialog('')
  const fail=useCallback(()=>setWebgl(false),[])
  const move=(op:CameraOp)=>setCmd({op})
  useEffect(()=>{
    function resize(){setRail(!narrow.matches)}
    narrow.addEventListener('change',resize)
    return ()=>narrow.removeEventListener('change',resize)
  },[])
  useEffect(()=>{
    function key(event:KeyboardEvent) {
      const k=event.key
      if(event.metaKey||event.ctrlKey||event.altKey||document.querySelector('dialog[open]')) return
      const control=event.target instanceof HTMLElement?event.target:null
      if(k==='Escape'){
        select()
        if(narrow.matches) setRail(false)
        control?.blur()
        return
      }
      if(control?.matches('input, select, textarea, [contenteditable]')) return
      if(k==='?' ) setDialog('help')
      else if(k==='/') jump.current?.select()
      else if(k===' '&&!control?.closest('button, summary, a')) navigate('toggle')
      else if(k==='ArrowLeft'||k==='ArrowRight') navigate(k==='ArrowLeft'?'back':'forward')
      else if(shortcuts[k]&&mode===0) move(shortcuts[k])
      else return
      event.preventDefault()
    }
    window.addEventListener('keydown',key)
    return ()=>window.removeEventListener('keydown',key)
  },[mode,select])
  const i=h.events.indexOf(e)
  const recent=h.events.slice(Math.max(0,i-3),i+1).reverse()
  const motion=recent.find(event=>event.src&&event.dst&&(event.type==='copy'||event===e))
  const props:SceneProps={frame,select,pin:page?.key,filter,focus:active,cmd,hint:setHint,fail,motion}
  const counts={Shared:0,Private:0,Transfer:0,Free:c.capacity+c.host_capacity}
  for(const p of frame.pages.values()) if(kind(p)!=='Free'){counts[kind(p)]++;counts.Free--}
  const summary=num(counts.Shared)+' shared, '+num(counts.Private)+' private, '+num(counts.Transfer)+' in transfer, '+num(counts.Free)+' free slots.'
  const camera=webgl&&mode===0
  const canRun=!replay&&cursor===null&&connection==='Connected'
  function choose(name:string) {
    setGuide(name)
    setFocus(undefined)
    setMode(0)
    select()
    setFilter('All')
    move('Reset')
  }
  useEffect(()=>{
    if(guide==='Copy on write' && result?.label===guide && result.status==='completed') {
      setFocus('left')
      move('Fit')
    }
  },[guide,result])
  return <main>
    <Header frame={frame} open={setDialog}/>
    <div className="workspace">
      {rail&&<Rail n={budget} setN={setBudget} frame={frame} current={current} owners={owners} pick={pick} open={setDialog}
        collapse={<button className="icon" aria-label="Collapse sessions" title="Collapse sessions" onClick={()=>setRail(false)}><PanelLeftClose/></button>}/>}
      {rail&&<button className="scrim" aria-label="Dismiss sessions" onClick={()=>setRail(false)}/>}
      <div className="canvas-column">
        <div className="toolbar">
          {!rail&&<button className="rail-toggle" title="Open sessions" aria-label="Open sessions" onClick={()=>{setRail(true);if(narrow.matches)select()}}><PanelLeftOpen/><span>{current?.id||'Sessions'}</span></button>}
          <div className="view-set">{modes.map(([name,Icon],j)=>
            <button key={name} aria-label={name} title={name} aria-pressed={j===mode}
              onClick={()=>{setHint(undefined);setMode(j)}}><Icon/><span>{name}</span></button>)}</div>
          <div className="spacer"/>
          <form className="jump" onSubmit={ev=>{
            ev.preventDefault()
            const el=jump.current!
            const key=el.value.trim().toLowerCase().replace(/^([0-9]+)$/,'g$1')
            if(!inPool(key,c)){
              el.setCustomValidity('Choose g0–g'+(c.capacity-1)+(c.host_capacity?' or h0–h'+(c.host_capacity-1):''))
              el.reportValidity()
              return
            }
            select(key)
            el.value=''
            el.blur()
          }}>
            <Search/><input ref={jump} type="text" aria-label="Jump to page" title="Jump to page (/) · g0 or h0" placeholder="Jump to page" onChange={ev=>ev.target.setCustomValidity('')}/><kbd>/</kbd>
          </form>
          {mode!==1&&<label className="filter"><Filter/><span>{filter==='All'?'All slots':filter}</span><ChevronDown/>
            <select aria-label="Filter pages" value={filter} onChange={ev=>setFilter(ev.target.value)}>
              {types.map(t=><option key={t} value={t}>{t==='All'?'All slots':t}</option>)}
            </select></label>}
        </div>
        {failure&&<div className="notice failure" role="alert"><CircleAlert/>{failure}<a href="?trace=1">Open trace</a></div>}
        {cursor!==null&&<div className="notice history"><Undo2/>Viewing history <code>#{cursor}</code>
          <button onClick={live}>{replay?'Return to end':'Return to live'}</button></div>}
        {guideText&&<div className="notice guide"><ListTree/><span><b>{guideText.name}</b> {guideText.check}</span>
          <button className="icon" aria-label="Dismiss experiment" onClick={()=>setGuide('')}><X/></button></div>}
        <div className="content">
          <div className="viewport">
            {camera?<div className="scene" role="img" aria-label={'3D memory map. '+summary} onPointerLeave={()=>setHint(undefined)}>
              <Guard fail={fail}><Suspense fallback={<p className="loading">Loading slot banks…</p>}><Scene {...props}/></Suspense></Guard>
            </div>:mode===0?<Flat {...props}/>:mode===1?<Graph frame={frame} current={current} pick={pick} select={select}/>:<PageTable {...props}/>}
            {camera&&<div className="context">
              <strong>{active?'Session · '+active:'KV cache'}</strong>
              <small>{num(frame.branches.size)} sessions <span>/</span> {num(c.page_size)} tokens per page <span>/</span> {e.policy.toUpperCase()}</small>
              {active&&<button className="icon" aria-label="Show all sessions" title="Show all sessions" onClick={()=>setFocus(undefined)}><X/></button>}
            </div>}
            {!current&&canRun&&mode!==2&&<div className="empty"><h2>Start with one repository</h2>
              <p>Load the example and fork coding tasks to see which KV pages they share.</p>
              <button className="primary" onClick={()=>setDialog('prefill')}>Load example</button></div>}
            {camera&&<div className="camera">
              <div>{(['Isometric','Top','Side'] as const).map(op=><button key={op} aria-pressed={cmd.op===op||op==='Isometric'&&cmd.op==='Reset'} onClick={()=>move(op)}>{op}</button>)}</div>
              <div><button aria-label="Zoom out" title="Zoom out (−)" onClick={()=>move('Out')}><Minus/></button>
                <button aria-label="Zoom in" title="Zoom in (+)" onClick={()=>move('In')}><Plus/></button>
                <button aria-label="Fit selection" title="Fit selection (F)" onClick={()=>move('Fit')}><Crosshair/></button>
                <button aria-label="Reset camera" title="Reset camera (Home)" onClick={()=>move('Reset')}><RotateCcw/></button></div>
            </div>}
          </div>
          {page&&<Inspector frame={frame} p={page} pick={pick} close={()=>select()} fit={camera?()=>move('Fit'):undefined}/>}
        </div>
        <div className="legend" aria-label="Slot legend">
          {(['Shared','Private','Transfer','Free'] as const).map(k=><span key={k}><i className={k}/>{k}<code>{num(counts[k])}</code></span>)}
          <span className="address" title="Each tile represents one allocator slot across all layers, never a physical GPU address."><Focus/>Pool slots, not addresses</span>
        </div>
        {result&&<div className={'result '+result.status} role={result.status==='failed'?'alert':'status'}>
          {result.status==='failed'?<CircleAlert/>:<CircleCheck/>}
          <span>{pretty(result.label)} {result.status}{result.detail?' · '+result.detail:''}</span>
          <button className="icon" aria-label="Dismiss command status" onClick={()=>useStore.setState({result:undefined})}><X/></button>
        </div>}
        <Timeline h={h} frame={frame}/>
      </div>
    </div>
    <span className="sr" aria-live="polite">{frame.branches.size} sessions. {summary} Event {e.seq}. {pretty(e.type)}. {e.reason}</span>
    {hint&&camera&&<Hover hint={hint} frame={frame}/>}
    {dialog==='help'?<Help close={close}/>:dialog==='guides'?<Presets close={close} choose={choose}/>:
      dialog&&<CommandDialog key={dialog} budget={budget} activate={setFocus} frame={frame} action={dialog} open={setDialog} close={close} branch={current}/>}
  </main>
}

function App(){
  useEffect(connect,[])
  const {frame,history,failure}=useStore()
  if(frame&&history) return <View frame={frame} h={history}/>
  return <div className="startup">
    <Logo/><p role="status">{failure||(replay?'Reading the bundled trace…':'Connecting to the local engine…')}</p>
    {!replay&&<a href="?trace=1">Open bundled fixture trace</a>}
  </div>
}
const play=new URLSearchParams(location.search).has('play')
createRoot(document.getElementById('root')!).render(play?
  <Suspense fallback={<div className="startup"><Logo/><p>Opening playground…</p></div>}><Playground/></Suspense>:<App/>)
