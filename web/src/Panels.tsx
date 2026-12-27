import { ChevronLeft, ChevronRight, Crosshair, GitBranch, Pin, X } from 'lucide-react'
import { useState, type CSSProperties } from 'react'
import { slot,type Branch,type Event,type Frame,type Page } from './reducer'
import { useStore } from './store'
import { bytes,color,kind,num,pretty,shade,tier,tokens } from './ui'
import { type SceneProps,matches } from './layout'
import { lineage } from './Controls'

export function Hover({frame,hint}:{frame:Frame,hint:{key:string,x:number,y:number}}) {
  const p=slot(hint.key,frame)
  return <div className="tooltip" role="tooltip" style={{left:Math.max(4,Math.min(hint.x+16,innerWidth-235)),top:hint.y>innerHeight-126?hint.y-130:hint.y+14}}>
    <strong><i style={{background:shade(p,frame)}}/>{p.key} <span>Gen {p.gen} · {tier(p.key)}</span></strong>
    <p>Tokens {tokens(p)} · {p.valid}/{frame.config.page_size} valid</p>
    <p>{p.owners.length} owner{p.owners.length===1?'':'s'} · {bytes(p.valid*frame.config.bytes_per_token)}</p>
  </div>
}

export function Inspector({frame,p,close,pick,fit}:{frame:Frame;p:Page;close:()=>void;pick:(id:string)=>void;fit?:()=>void}) {
  const {history,seek}=useStore()
  const c=frame.config
  const changes:Event[]=[]
  if(history) for(let i=history.events.length-1; i>=0 && changes.length<6;--i) {
    const e=history.events[i]
    if(e.seq>frame.event.seq) continue
    if(e.src===p.key || e.dst===p.key || e.pages.some(a=>a.key===p.key)) changes.push(e)
  }
  return <aside className="inspector" aria-label="Page inspector">
    <header><h2><Pin/>Page <code>{p.key}</code></h2>
      <button aria-label="Close inspector" title="Close inspector (Esc)" className="icon" onClick={close}><X/></button></header>
    <div className="inspector-scroll">
      <div className="page-kind"><span><i style={{background:shade(p,frame)}}/>{kind(p)}</span><span>{tier(p.key)} · Gen {p.gen}</span></div>
      <div className="occupation" aria-hidden="true">
        {Array.from({length:Math.min(64,c.page_size)},(_,i)=><i key={i} style={{background:i<p.valid?shade(p,frame):''}}/>)}
      </div>
      <dl>
        <dt>Valid tokens</dt><dd>{p.valid} / {c.page_size}</dd>
        <dt>Token range</dt><dd>{tokens(p)}</dd>
        <dt>Payload</dt><dd>{bytes(p.valid*c.bytes_per_token)}</dd>
        <dt>Slot capacity</dt><dd>{bytes(c.page_size*c.bytes_per_token)}</dd>
        <dt>Last operation</dt><dd>{pretty(p.last)||'None'}</dd>
      </dl>
      <p>{p.reason||'Free slot. Available for a new page.'}</p>
      <h3>Owners <span className="badge">{p.owners.length}</span></h3>
      <div className="owner-list">{p.owners.map(id=>{
        const b=frame.branches.get(id)
        return b && <button key={id} style={{'--branch':color(b)} as CSSProperties} onClick={()=>pick(id)}>
          <GitBranch/>{lineage(frame,b).join(' → ')}</button>
      })}</div>
      {changes.length>0 && <><h3>Slot history</h3>
        <div className="event-list">{changes.map(e=><button key={e.seq} title={e.reason} onClick={()=>seek(history!.events.indexOf(e))}>
          <code>#{e.seq}</code>{pretty(e.type)} {e.src?e.src+' → '+e.dst:e.id}<ChevronRight/></button>)}</div></>}
      {fit && <button className="full" onClick={fit}><Crosshair/>Fit page</button>}
    </div>
  </aside>
}

export function Table({frame,filter,pin,select}:SceneProps) {
  const [offset,setOffset]=useState(0)
  const c=frame.config
  const size=40
  const rows=[]
  for(let i=0;i<c.capacity+c.host_capacity;i++) {
    const p=slot(i<c.capacity?'g'+i:'h'+(i-c.capacity),frame)
    if(matches(p,filter)) rows.push(p)
  }
  const index=Math.min(Math.max(0,Math.ceil(rows.length/size)-1),offset)
  return <section className="table-wrap" aria-label="Page table">
    <div tabIndex={0}>
      <table>
        <thead><tr><th>Slot</th><th>Gen</th><th>Tier</th><th>State</th><th>Token range</th><th>Valid</th><th>Payload</th><th>Owners</th></tr></thead>
        <tbody>{rows.slice(index*size,(index+1)*size).map(p=><tr key={p.key} className={p.key===pin?'highlight':''}>
          <th><button aria-label={'Inspect '+p.key} onClick={()=>select(p.key)}><i style={{background:shade(p,frame)}}/>{p.key}</button></th>
          <td>{p.gen}</td><td>{tier(p.key)}</td><td>{kind(p)}</td><td>{tokens(p)}</td><td>{p.valid}</td>
          <td>{bytes(p.valid*c.bytes_per_token)}</td><td>{p.owners.join(', ')||'—'}</td>
        </tr>)}</tbody>
      </table>
    </div>
    <footer><span>{rows.length?num(index*size+1)+'–'+num(Math.min(rows.length,(index+1)*size))+' of '+num(rows.length)+' slots':'No matching slots'}</span>
      <button aria-label="Previous pages" disabled={!index} onClick={()=>setOffset(index-1)}><ChevronLeft/></button>
      <button aria-label="Next pages" disabled={(index+1)*size>=rows.length} onClick={()=>setOffset(index+1)}><ChevronRight/></button></footer>
  </section>
}

export function Graph({frame,current,pick,select}:{frame:Frame;current?:Branch;pick:(id:string)=>void;select:(key:string)=>void}) {
  const all=Array.from(frame.branches.values())
  const children=new Map<string,Branch[]>()
  for (const b of all) {
    const p=b.parent && frame.branches.has(b.parent)?b.parent:''
    if(!children.has(p)) children.set(p,[])
    children.get(p)!.push(b)
  }
  function subtree(parent:string,depth=0): React.ReactNode {
    if(!children.has(parent) || depth>64) return null
    return <ul>{children.get(parent)!.map(b=>{
      const shared=b.pages.filter(k=>slot(k,frame).owners.length>1)
      const priv=b.pages.filter(k=>slot(k,frame).owners.length===1)
      return <li key={b.id}>
        <div className="node" style={{'--branch':color(b)} as CSSProperties}>
          <button onClick={()=>pick(b.id)} aria-pressed={current?.id===b.id}><GitBranch/>{b.id}<span>{num(b.length)} tok</span></button>
          <div>{shared.length>0 && <button onClick={()=>select(shared.at(-1)!)}>{shared.length} shared</button>}
            {priv.length>0 && <button onClick={()=>select(priv[0])}>{priv.length} private</button>}</div>
        </div>
        {subtree(b.id,depth+1)}
      </li>
    })}</ul>
  }
  return <section className="graph" aria-label="Branch graph" tabIndex={0}>{subtree('')}</section>
}

export function Flat({frame,select,pin,filter,focus}:SceneProps) {
  const c=frame.config
  return <section className="flat" aria-label="2D memory map">
    <p>WebGL2 unavailable. Use the 2D map or the page table.</p>
    {(['g','h'] as const).map(t=>{
      const count=t==='g'?c.capacity:c.host_capacity
      return <div key={t}><h3>{tier(t)} · {num(count)} slots</h3><div className="flat-bank">
        {Array.from({length:count},(_,i)=>{
          const key=t+i
          const p=slot(key,frame)
          return <button className={pin===key?'selected':''} key={key} title={key+' · '+kind(p)} aria-label={'Inspect '+key}
            onClick={()=>select(key)} style={{background:shade(p,frame),opacity:matches(p,filter)&&(!focus||p.owners.includes(focus))?1:.32}}/>
        })}
      </div></div>
    })}
  </section>
}
