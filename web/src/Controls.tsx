import { useEffect, useRef, useState, type ReactNode, type FormEvent, type CSSProperties } from 'react'
import { ArrowDownToLine, Bookmark, ChevronRight, CirclePlus, Ellipsis, GitBranch, GitFork, GitPullRequestArrow, Pause, Play, RotateCcw, SlidersHorizontal, Square, X, Waypoints, Database, Boxes, Split, Gauge, Route, Copy } from 'lucide-react'
import { type Branch, type Frame } from './reducer'
import { hosted, replay, replayLink, useStore, type Command } from './store'
import { color, num, pretty } from './ui'

export function Dialog({name,close,children}:{name:string;close:()=>void;children:ReactNode}) {
  const ref=useRef<HTMLDialogElement>(null)
  useEffect(()=>{
    const dialog=ref.current!
    dialog.showModal()
    return ()=>dialog.close()
  },[])
  return <dialog ref={ref} aria-label={name} onCancel={close} onClick={e=>{if(e.target===e.currentTarget) close()}}>
    <div className="dialog-body">
      <header><h2>{name}</h2><button type="button" className="icon" aria-label="Close" onClick={close}><X/></button></header>
      {children}
    </div>
  </dialog>
}

export const presets=[
  {name:'Shared prefix',Icon:Boxes,goal:'Fork eight coding tasks from one repository.',check:'Inspect g0. The prefix should have nine owners including the root.'},
  {name:'Copy on write',Icon:Split,goal:'Write two endings to a 31-token checkpoint.',check:'Compare g1 with g2 and g3. The saved tail should stay at 15 tokens.'},
  {name:'Memory pressure',Icon:Gauge,goal:'Fit three workspaces in a 32-page quota.',check:'Follow alpha from device to RAM and back through the transfer events.'},
  {name:'Bad prediction',Icon:Route,goal:'Protect alpha with a hint, then reuse beta.',check:'Inspect which page the hint evicted and how the LRU choice differed.'},
  {name:'Independent vs shared',Icon:Copy,goal:'Compare four copies with a single shared prefix.',check:'At equal logical lengths, occupied pages should fall from 128 to 32.'},
  {name:'Stress test',Icon:Waypoints,goal:'Load 8,192 tokens and fork eight tasks.',check:'Inspect the 512 full prefix pages before generating up to 512 tokens.'},
]

export function lockMessage() {
  const {cursor,connection}=useStore.getState()
  return replay?'Read-only trace. Open the live engine for commands.':cursor!==null?'Return to live to change the session.':connection!=='Connected'?'Waiting for the engine to reconnect.':''
}

export function Presets({close,choose}:{close:()=>void,choose:(name:string)=>void}) {
  const [id,setId]=useState(1)
  const {goal,check,name}=presets[id]
  const {send}=useStore()
  return <Dialog name="Guided experiments" close={close}>
    <div className="guide-list">{presets.map(({name,Icon},i)=>
      <button key={name} onClick={()=>setId(i)} aria-pressed={id===i}><Icon/>{name}</button>)}</div>
    <h3>{name}</h3><p>{goal} {check}</p>
    <p className="warning">{lockMessage()||'Running this experiment replaces all current sessions and their history.'}</p>
    <footer><button onClick={close}>Close</button>
      <button className="primary" disabled={!!lockMessage()} onClick={()=>{
        choose(name)
        void send(name==='Stress test'?{action:'stress'}:{action:'preset',preset:name})
        close()
      }}><Play/>Run experiment</button></footer>
  </Dialog>
}

const titles:Record<string,string>={prefill:'Load bundled example',fork:'Fork branch',append:'Append instruction',checkpoint:'Create checkpoint',restore:'Restore checkpoint',release:'Release branch',cancel:'Cancel generation',reset:'Reset demo',quota:'Engine settings',fork8:'Fork eight tasks',generate8:'Generate all'}
export function CommandDialog({action,frame,branch,close,open,budget,activate}:{action:string;frame:Frame;branch?:Branch;close:()=>void;open:(v:string)=>void;budget:number;activate:(id:string)=>void}) {
  const {send}=useStore()
  const saved=[...frame.branches.values()].filter(b=>b.phase==='checkpoint')
  const id=branch?.id
  const immutable=branch?.phase==='checkpoint'
  const c=frame.config
  const danger=['release','cancel','reset','restore'].includes(action)
  const hasName=['prefill','fork','checkpoint'].includes(action)
  const hasTask=['fork','append'].includes(action)
  const hasN=['prefill','quota'].includes(action)
  const targets=[...frame.branches.values()].filter(b=>b.parent && b.phase!=='checkpoint').slice(0,8)
  const blocked=!targets.length?'Fork at least one branch to generate all.':targets.some(b=>['paused','running'].includes(b.phase))?'Finish any running or paused generation to generate all.':''
  function submit(event:FormEvent<HTMLFormElement>) {
    event.preventDefault()
    const data=new FormData(event.currentTarget)
    const body:Command={action}
    if(!['prefill','reset','quota','generate8'].includes(action)) body.id=id
    if(data.get('target')) body.target=String(data.get('target'))
    if(data.get('task')) body.task=String(data.get('task'))
    if(data.get('n')) body.n=Number(data.get('n'))
    if(action==='generate8'&&targets.length) activate(targets[0].id)
    void send(body)
    close()
  }
  if(action==='more') return <Dialog name={'Actions for '+id} close={close}>
    <div className="action-list">
      <button onClick={()=>open('fork8')}><GitFork/>Fork eight tasks</button>
      <button disabled={!!blocked} onClick={()=>open('generate8')}><Play/>Generate all</button>
      <button disabled={immutable||branch?.phase==='paused'} onClick={()=>{void send({action:'pause',id});close()}}><Pause/>Pause branch</button>
      <button disabled={immutable} onClick={()=>open('checkpoint')}><Bookmark/>Create checkpoint</button>
      <button disabled={immutable||!saved.length} onClick={()=>open('restore')}><ArrowDownToLine/>Restore checkpoint</button>
      <button className="danger" onClick={()=>open('release')}><X/>Release branch</button>
    </div>
    {blocked && <p>{blocked}</p>}
    {immutable?<p>Checkpoints are read-only. Fork one to continue.</p>:!saved.length && <p>Create a checkpoint to enable restore.</p>}
  </Dialog>
  return <Dialog name={titles[action]} close={close}>
    <form onSubmit={submit}>
      {action==='prefill' && <p>Prefill a new root with the bundled <b>event-window</b> repository and its event log. No external files are read.</p>}
      {action==='quota' && <p>Lower the logical limit to move idle pages into RAM. The preallocated device pool stays at {num(c.capacity)} pages.</p>}
      {action==='reset' && <p>This clears all sessions, checkpoints, output and history. This action cannot be undone.</p>}
      {action==='restore' && <><p>Replace <b>{id}</b> and its decoding state with a checkpoint.</p>
        <label>Checkpoint<select name="target">{saved.map(b=><option key={b.id}>{b.id}</option>)}</select></label></>}
      {action==='release' && <p>Release <b>{id}</b> and free pages with no remaining owners. Other branches keep their references.</p>}
      {action==='cancel' && <p>Cancel <b>{id}</b> and release its pages. Use Pause to keep the session.</p>}
      {action==='generate8' && <><p>Interleave one token per turn across up to eight child sessions. Selected branches include {targets.map(b=>b.id).join(', ')}.</p>
        <label>Tokens per branch<input type="number" name="n" required min="1" max="512" defaultValue={budget}/></label></>}
      {action==='fork8' && <p>Create eight independent tasks from <b>{id}</b>. Each task shares the original prefix and appends its own coding instruction.</p>}
      {action==='fork' && <p>Share all pages from <b>{id}</b>. Leave the instruction empty for an exact fork.</p>}
      {action==='checkpoint' && <p>Keep the current state of <b>{id}</b> as an immutable checkpoint.</p>}
      {hasN && <label>{action==='quota'?'Device quota in pages':'Root length in tokens'}<input type="number" required name="n" min="1" max={action==='quota'?c.capacity:8192} defaultValue={action==='quota'?frame.event.metrics.quota:2048}/></label>}
      {hasName && <label>New name<input name="target" pattern="[a-zA-Z0-9_\-]{1,48}" maxLength={48} placeholder="Automatic" title="Letters, digits, hyphens and underscores"/></label>}
      {hasTask && <label>Instruction<textarea name="task" required={action==='append'} rows={3} maxLength={240} placeholder={action==='fork'?'Optional':'What should this branch do?'}/></label>}
      {action==='quota' && <button type="button" className="danger" onClick={()=>open('reset')}><RotateCcw/>Reset demo…</button>}
      {lockMessage() && <p>{lockMessage()}</p>}
      <footer><button type="button" onClick={close}>Back</button>
        <button disabled={!!lockMessage()} className={danger?'warning-button':'primary'}>{action==='prefill'?'Prefill':action==='quota'?'Apply quota':titles[action]}</button></footer>
    </form>
  </Dialog>
}

export function lineage(frame:Frame,b:Branch) {
  const ids=[b.id]
  let p=b.parent
  while(p && !ids.includes(p)) {
    ids.push(p)
    p=frame.branches.get(p)?.parent ?? null
  }
  return ids.reverse()
}

export function Rail({frame,current,owners,pick,open,collapse,n,setN}:{frame:Frame;current?:Branch;owners:string[];pick:(id:string)=>void;open:(name:string)=>void;collapse:ReactNode;n:number;setN:(n:number)=>void}) {
  const {send,streams,cursor}=useStore()
  const locked=lockMessage()
  const output=useRef<HTMLDetailsElement>(null)
  const items=[...frame.branches.values()]
  const b=current
  const readonly=b?.phase==='checkpoint'
  const playing=b?.phase==='running'
  const paused=b?.phase==='paused'
  useEffect(()=>{
    if(output.current && !locked && (playing || b?.generated)) output.current.open=true
  },[playing,b?.id,locked,!!b?.generated])
  const explanation=locked || (readonly?'Fork this checkpoint to write to it.':playing?'Pause or finish generation before editing.':paused?'Resume to continue generation.':'')
  const inputValid=n>=1 && n<=512 && Number.isInteger(n)
  return <aside className="rail" aria-label="Session controls">
    <header><h2>Sessions <span className="badge">{items.length}</span></h2>
      <div className="row">
        {!hosted&&<button aria-label="Load bundled example" title="Load bundled example" className="icon" disabled={!!locked} onClick={()=>open('prefill')}><CirclePlus/></button>}
        {collapse}
      </div>
    </header>
    <nav aria-label="Session tree">
      {items.map(item=>{
        const Icon=item.phase==='checkpoint'?Bookmark:!item.parent?Database:GitBranch
        const depth=Math.min(4,lineage(frame,item).length-1)
        return <button className={'branch'+(depth?' child':'')+(owners.includes(item.id)?' owns':'')} key={item.id}
          style={{'--branch':color(item),'--indent':depth*15+'px'} as CSSProperties}
          title={item.task+' · '+num(item.length)+' cached tokens'} onClick={()=>pick(item.id)} aria-pressed={b?.id===item.id}>
          <Icon/><span className="branch-copy"><strong>{item.id}</strong>
            <small>{num(item.length-item.generated)} in <span>/</span> {num(item.generated)} out</small>
          </span>
          <span className={'phase '+item.phase}>{item.phase==='checkpoint'?'Saved':pretty(item.phase)}</span>
        </button>
      })}
      {!items.length && <p>{hosted?'No sessions at this event. Play the trace or choose a highlight.':'No sessions yet. Load the bundled example to allocate the first pages.'}</p>}
    </nav>
    {hosted?<section className="highlights" aria-label="Replay highlights">
      <h3>Replay highlights</h3>
      <small>{frame.config.backend==='cuda'?'Recorded on an RTX 3060. Drag to orbit or click a tile to see its owners.':'CPU fixture. Step through the timeline to see pages split and move.'}</small>
      <a href={replayLink('scene=shared')}><Boxes/>Shared prefix<ChevronRight/></a>
      <a href={replayLink('scene=copy')}><Split/>Copy on write<ChevronRight/></a>
      <a href={replayLink('scene=spill')}><ArrowDownToLine/>Spill to RAM<ChevronRight/></a>
    </section>:b && <section className="branch-tools" key={b.id}>
      <header><h3 title={b.task}><GitPullRequestArrow/><span>{b.task || b.id}</span></h3>
        <button disabled={!!locked} className="icon" title="More branch actions" aria-label="More branch actions" onClick={()=>open('more')}><Ellipsis/></button></header>
      <details ref={output}><summary><ChevronRight/>Output <span>{num(b.generated)} tokens</span></summary>
        <pre>{replay||cursor!==null?'Text is excluded from traces and history.':streams.get(b.id)||(frame.config.backend==='fixture'?'Numerical fixture. Generated token IDs appear here.':'Generate to start the text stream.')}</pre></details>
      <div className="row primary-actions">
        {playing||paused?<><button className="primary" disabled={!!locked} onClick={()=>void send({action:playing?'pause':'resume',id:b.id})}>
          {playing?<><Pause/>Pause</>:<><Play/>Resume</>}</button>
          <button disabled={!!locked} onClick={()=>open('cancel')}><Square/>Cancel</button></>:
          <><button className="primary" disabled={!!locked||readonly||!inputValid} onClick={()=>{if(output.current) output.current.open=true;void send({action:'generate',id:b.id,n})}}><Play/>Generate</button>
          <label className="token-input"><input type="number" min="1" max="512" aria-label="Generation tokens" disabled={!!locked||readonly} value={n||''} onChange={e=>setN(+e.target.value)}/>tok</label></>}
      </div>
      <div className="row secondary-actions">
        <button disabled={!!locked||playing} onClick={()=>open('fork')}><GitFork/>Fork</button>
        <button disabled={!!explanation} onClick={()=>open('append')}><CirclePlus/>Append</button>
      </div>
      {!!(explanation||!inputValid) && <small className="lock-note">{explanation||'Enter 1–512 whole tokens.'}</small>}
    </section>}
    {!hosted&&<button className="quota" disabled={!!locked} onClick={()=>open('quota')}><SlidersHorizontal/>Engine settings<span>{num(frame.event.metrics.quota)} pages</span></button>}
  </aside>
}
