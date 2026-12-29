import { useState } from 'react'
import { Box, Cloud, Grid2X2, Layers3, Minus, Plus, RotateCcw } from 'lucide-react'
import Scene from './Scene'
import type { CloudUpdate } from './cloud'
import type { CameraCommand } from './layout'
import {slot,type Frame} from './reducer'
import {bytes,color,shade,tokens} from './ui'
import './cloud.css'

function ForkDiagram(){
  return <div className="cuda-preview">
    <svg viewBox="0 0 600 226" role="img" aria-label="Diagram of shared pages feeding two private tails">
      {['#b59afc','#65e5aa'].map((c,i)=><g key={c} fill="none" stroke={c}>
        {[0,6,12].map(y=><path key={y} opacity=".65" strokeWidth="2" transform={'translate(0 '+y+')'}
          d={'M230 108 C330 108 293 '+(i?169:47)+' 380 '+(i?169:47)}/>)}
      </g>)}
      {['#48dbef','#b59afc','#65e5aa'].map((c,i)=>
        <g key={c} transform={'translate('+(i?390:62)+' '+[110,49,171][i]+')'} fill={c}>
          <text y="-29" x="-14" fontSize="16">{['Shared prefix','Branch A','Branch B'][i]}</text>
          {Array.from({length:i?4:5},(_,k)=><g key={k} transform={'translate('+k*37+' 0)'}>
            <path d="M-17 0L0 -10L17 0V18L0 28L-17 18Z" fillOpacity=".45" stroke={c}/>
            <path d="M-17 0L0 -10L17 0L0 10Z"/>
            <path d="M-17 0L0 10V28L-17 18Z" fillOpacity=".44"/>
          </g>)}
        </g>)}
    </svg>
    <h2>One prefill, two branches</h2>
    <p>Generate to see the physical GPU pages. Select a page to highlight every branch that owns it.</p>
  </div>
}

const views=[['Isometric',Box],['Top',Grid2X2],['Out',Minus],['In',Plus],['Reset',RotateCcw]] as const
function PhysicalPages({frame}:{frame:Frame}){
  const [cmd,setCmd]=useState<CameraCommand>({op:'Isometric'})
  const [pin,setPin]=useState<string>()
  const [hover,hint]=useState<{key:string}>()
  const [flat,setFlat]=useState(()=>{
    if(new URLSearchParams(location.search).has('2d'))return true
    const gl=document.createElement('canvas').getContext('webgl2')
    gl?.getExtension('WEBGL_lose_context')?.loseContext()
    return !gl
  })
  const select=(key?:string)=>setPin(prev=>prev===key?undefined:key)
  const current=pin??hover?.key
  const page=current&&slot(current,frame)
  const chip=(key:string,label:string)=><button key={key} style={{background:shade(slot(key,frame),frame)}}
    aria-pressed={current===key} aria-label={label+' page '+key} onClick={()=>select(key)}>{key}</button>
  return <>
    <div className="cuda-scene">
      {flat?<div className="cuda-slots">{Array.from({length:frame.config.capacity},(_,i)=>chip('g'+i,'Device'))}</div>:
        <Scene frame={frame} filter="All" {...{cmd,pin,select,hint}} fail={()=>setFlat(true)}/>}
      <div className="cuda-key">● Shared <small>16 tokens per page</small></div>
      {!flat&&<div className="pg-map-nav">{views.map(([op,Icon])=><button key={op} aria-label={op} title={op} onClick={()=>setCmd({op})}><Icon/></button>)}</div>}
    </div>
    <div className="cuda-inspect" role="status">{page?<><b>{page.key} · {page.owners.join(' + ')||'Free'}</b>
      <span>{page.valid?'Tokens '+tokens(page):'Empty slot'}</span>
      {pin&&<button onClick={()=>setPin(undefined)}>Unpin</button>}</>:'Select a page to highlight all owners'}</div>
    <div className="cuda-tables" aria-label="Page tables">
      {['root','A','B'].map(id=>{
        const branch=frame.branches.get(id)
        return branch&&<div key={id} className="cuda-slots"><b style={{color:color(branch)}}>{id==='root'?'Root':'Branch '+id}</b>
          {branch.pages.map(key=>chip(key,id))}</div>
      })}
    </div>
  </>
}

export default function CloudMonitor({update}:{update?:CloudUpdate}){
  const frame=update?.frame
  const metrics=frame?.event.metrics
  return <section className="pg-monitor cuda-monitor" aria-label="Cloud inference">
    <div className="pg-row pg-heading">
      <h1><Layers3/>Live KV cache</h1>
      <small>Qwen2.5-Coder · 1.5B</small>
      <span className="pg-provider"><Cloud/>CUDA{frame?.config.direct?' · Triton':''}</span>
    </div>
    {frame?<PhysicalPages frame={frame} key={frame.event.run}/>:<ForkDiagram/>}
    <dl className="pg-stats pg-fork-stats" aria-label="Physical KV metrics">
      <div><dt>Shared pages</dt><dd>{frame?.event.pages.filter(p=>p.owners.length>1).length??'—'}</dd></div>
      <div><dt>Pages in use</dt><dd>{frame?frame.event.metrics.occupied+' / '+frame.config.capacity:'—'}</dd></div>
      <div><dt>Unique KV</dt><dd>{metrics?bytes(metrics.unique_bytes):'—'}</dd></div>
      <div><dt>Duplication avoided</dt><dd>{metrics?bytes(metrics.independent_bytes-metrics.unique_bytes):'—'}</dd></div>
    </dl>
    <div className="pg-scale">Compared with separate KV payloads for the root and both branches. Reserved GPU memory stays fixed.</div>
  </section>
}
