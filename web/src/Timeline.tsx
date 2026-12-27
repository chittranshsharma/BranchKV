import { useEffect, useMemo, useState } from 'react'
import { ChevronDown, ChevronUp, CircleHelp, ListFilter, Pause, Play, StepBack, StepForward } from 'lucide-react'
import { useStore } from './store'
import { Dialog } from './Controls'
import { amber, bytes, duration, num, pretty, shared } from './ui'
import type { Event, Frame, Metrics, Recording } from './reducer'

export function navigate(direction:'back'|'forward'|'toggle') {
  const {history:h,frame,seek,playing}=useStore.getState()
  if(!h || !frame || h.events.length<2) return
  const i=h.events.indexOf(frame.event)
  if(direction==='toggle') seek(playing?i:i===h.events.length-1?0:Math.max(i,0), !playing)
  else seek(i+(direction==='back'?-1:1))
}

const eventColor=(type:string)=>type.startsWith('transfer')?amber:
  type==='copy'?'#f593d1':type==='fork'||type==='share'?shared:type==='release'||type==='cancel'?'#f6877b':'#83a5cb'

function EventBrowser({h,i,close}:{h:Recording;i:number;close:()=>void}) {
  const [filter,setFilter]=useState('All')
  const events=h.events
  const types=[...new Set(events.map(e=>e.type))].sort()
  return <Dialog name="Event log" close={close}>
    <label>Event type<select value={filter} onChange={e=>setFilter(e.target.value)}>
      <option>All</option>
      {types.map(t=><option value={t} key={t}>{pretty(t)}</option>)}
    </select></label>
    <div className="event-browser">{events.map((e,j)=>{
      if(filter!=='All'&&e.type!==filter) return null
      return <button key={e.seq} aria-pressed={j===i} onClick={()=>{useStore.getState().seek(j);close()}}>
        <code>#{e.seq}</code><span><b style={{color:eventColor(e.type)}}>{pretty(e.type)}</b> {e.src?e.src+' → '+e.dst:e.id}
          <small>{e.reason}</small></span><code>{duration(e.ms)}</code>
      </button>
    })}</div>
  </Dialog>
}

type Series='unique_bytes'|'independent_bytes'|'occupied'|'transfer_bytes'|'ttft_ms'
const lines:Record<Series,string>={unique_bytes:shared,independent_bytes:'#b89af6',occupied:'#78adff',transfer_bytes:amber,ttft_ms:'#6de0b1'}
const format:Record<Series,(v:number)=>string>={unique_bytes:bytes,independent_bytes:bytes,transfer_bytes:bytes,ttft_ms:duration,occupied:n=>num(n)+' pages'}
const names:Record<Series,string>={unique_bytes:'Unique KV',independent_bytes:'Independent',occupied:'Occupied',transfer_bytes:'Transferred',ttft_ms:'First token'}
const charts:Series[][]=[['unique_bytes','independent_bytes'],['occupied'],['transfer_bytes'],['ttft_ms']]

function Plot({events,i,keys,m}:{events:Event[];i:number;keys:Series[];m:Metrics}) {
  const x=1000*Math.max(i,0)/Math.max(1,events.length-1)
  const {paths,max}=useMemo(()=>{
    const max=Math.max(1,...keys.flatMap(k=>events.map(e=>e.metrics[k]||0)))
    const paths=keys.map(key=>{
      let started=false
      return events.map((e,j)=>{
        const value=e.metrics[key]
        if(value==null){started=false;return ''}
        const X=(1000*j/Math.max(1,events.length-1)).toFixed(2)
        const Y=(97-94*value/max).toFixed(2)
        const segment=started?'H'+X+'V'+Y:'M'+X+','+Y
        started=true
        return segment
      }).join('')
    })
    return {paths,max}
  },[events,keys])
  return <div className="plot">
    <div>{keys.map(key=><span key={key}><i style={{background:lines[key]}}/>{names[key]}
      <strong>{m[key]===null?'Unavailable':format[key](m[key])}</strong></span>)}</div>
    <svg viewBox="0 0 1000 100" preserveAspectRatio="none" aria-hidden="true">
      {paths.map((path,j)=><path key={j} d={path} fill="none" stroke={lines[keys[j]]} vectorEffect="non-scaling-stroke" strokeWidth="1.55"/>)}
      <rect x={x} width={1000-x} height="100" fill="#121920" opacity=".7"/>
      <path d={'M'+x+',0v100'} stroke="#e5ecf7" vectorEffect="non-scaling-stroke" opacity=".55"/>
      {keys.map(k=>m[k]!=null&&<ellipse key={k} cx={x} cy={97-94*m[k]/max} ry="7" rx={keys.length===1?9:6} fill={lines[k]}/>)}
    </svg>
  </div>
}

function Accounting({frame,close}:{frame:Frame;close:()=>void}) {
  const m=frame.event.metrics
  const c=frame.config
  const occupied=m.occupied*c.page_size*c.bytes_per_token
  const rows=[
    ['Bytes per KV token',bytes(c.bytes_per_token)],['Unique valid payload',bytes(m.unique_bytes)],
    ['Independent sessions',bytes(m.independent_bytes)],['Occupied capacity',bytes(occupied)],
    ['Unused in occupied slots',bytes(occupied-m.unique_bytes)],['Device pool',bytes(m.pool_bytes)],
    ['Device quota',num(m.quota)+' pages'],['Transfer volume',bytes(m.transfer_bytes)],['Transfer wait',duration(m.wait_ms)],
    ['First token',duration(m.ttft_ms)],['Device free',bytes(m.free_bytes)],['PyTorch allocated',bytes(m.allocated_bytes)],['PyTorch reserved',bytes(m.reserved_bytes)],
  ]
  return <Dialog name="Memory accounting" close={close}>
    <dl>{rows.map(([k,v])=><div key={k}><dt>{k}</dt><dd>{v}</dd></div>)}</dl>
    <p>KV bytes are derived from valid token counts. Independent sums the lengths of all sessions except checkpoints, as if each stored a separate copy.</p>
    <p>Occupancy and transfer bytes come from allocator events. First token is measured from request arrival. Charts step by event, each on its own scale. Device memory is reported by CUDA.</p>
  </Dialog>
}

export function Timeline({h,frame}:{h:Recording;frame:Frame}) {
  const {playing,seek}=useStore()
  const [speed,setSpeed]=useState(1)
  const [dialog,setDialog]=useState('')
  const [collapsed,setCollapsed]=useState(false)
  const events=h.events
  const e=frame.event
  const i=events.indexOf(e)
  const last=events.length-1
  const marks=useMemo(()=>{
    const out=new Map<string,number>()
    events.forEach((event,j)=>{
      const label=event.type==='transfer_start'?(event.src?.startsWith('h')?'Restore':'Spill'):
        event.type==='copy'?'Copy on write':event.type==='share'?'Share':event.type==='release'?'Release':''
      if(label && !out.has(label)) out.set(label,j)
    })
    return [...out]
  },[events])
  useEffect(()=>{
    if(!playing) return
    const timer=setInterval(()=>{
      const {history:h,frame,seek}=useStore.getState()
      if(!h||!frame) return
      const next=h.events.indexOf(frame.event)+1
      seek(next,next<h.events.length-1)
    },300/speed)
    return ()=>clearInterval(timer)
  },[playing,speed])
  const close=()=>setDialog('')
  const detail=(e.src?e.src+' → '+e.dst+' · ':e.id?e.id+' · ':'')+e.reason
  return <section className="timeline" aria-label="Event playback">
    <div className="transport">
      <button className="icon" disabled={i<=0} aria-label="Previous event" title="Previous event (←)" onClick={()=>navigate('back')}><StepBack/></button>
      <button className="play" disabled={!last} aria-label={playing?'Pause trace':'Play trace'} title="Play or pause events (Space)" onClick={()=>navigate('toggle')}>{playing?<Pause/>:<Play/>}</button>
      <button className="icon" aria-label="Next event" title="Next event (→)" disabled={i===last} onClick={()=>navigate('forward')}><StepForward/></button>
      <select value={speed} aria-label="Playback speed" title="Playback speed · 300 ms per event at 1×" onChange={ev=>setSpeed(+ev.target.value)}>
        {[.25,.5,1,2,4,8].map(s=><option key={s} value={s}>{s}×</option>)}</select>
      <button className="event-trigger" onClick={()=>setDialog('log')} aria-label="Event log" title="Browse events by type">
        <ListFilter/><code>#{e.seq}</code><b style={{color:eventColor(e.type)}}>{pretty(e.type)}</b>
      </button>
      <span className="event-detail" title={detail}>{i<0?'Outside retained history':detail}</span>
      <code className="elapsed">{duration(e.ms)}</code>
      <button aria-label="Memory accounting" title="Memory accounting and chart sources" className="icon" onClick={()=>setDialog('metrics')}><CircleHelp/></button>
      <button aria-label={collapsed?'Expand timeline':'Collapse timeline'} title={collapsed?'Expand timeline':'Collapse timeline'} className="icon" onClick={()=>setCollapsed(!collapsed)}>{collapsed?<ChevronUp/>:<ChevronDown/>}</button>
    </div>
    {!collapsed&&<>
      <div className="track">
        <svg viewBox="0 0 1000 20" preserveAspectRatio="none" aria-hidden="true">
          {events.map((event,j)=><path key={event.seq} d={'M'+(1000*j/(last||1))+','+(j%10?6:1)+'V19'} opacity={j<=i?.95:.36}
            stroke={eventColor(event.type)} vectorEffect="non-scaling-stroke" strokeWidth={event.type==='copy'?3:1.6}/>)}
        </svg>
        <input type="range" aria-label="Event timeline" aria-valuetext={'Event '+e.seq+' '+pretty(e.type)} min="0" max={last||1} value={Math.max(0,i)} disabled={!last} onChange={ev=>seek(+ev.target.value)}/>
      </div>
      <div className="markers"><span>{num(events.length)} events</span>
        {marks.map(([label,j])=><button key={label} onClick={()=>seek(j)} title={'Jump to #'+events[j].seq}>
          <i style={{background:eventColor(events[j].type)}}/>{label}<code>#{events[j].seq}</code>
        </button>)}
        <button onClick={()=>setDialog('metrics')}>Chart sources</button>
      </div>
      <div className="charts">{charts.map(keys=><Plot keys={keys} key={keys[0]} events={events} i={i} m={e.metrics}/>)}</div>
    </>}
    {dialog==='log'&&<EventBrowser h={h} i={i} close={close}/>}
    {dialog==='metrics'&&<Accounting frame={frame} close={close}/>}
  </section>
}
