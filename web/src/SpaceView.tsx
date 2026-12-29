import { useState } from 'react'
import { createRoot } from 'react-dom/client'
import Scene from './Scene'
import { record,slot,type Event } from './reducer'
import { bytes, color, shade, tokens } from './ui'
import type { CameraCommand } from './layout'
import css from './space.css?inline'

type Update = {snapshot:Event;texts:string[];stage:string;active:string|null}
const views=['Isometric','Top','Fit','In','Out'] as const

function World({snapshot,texts,stage,active}:Update){
  const [cmd,setCmd]=useState<CameraCommand>({op:'Isometric'})
  const [pin,select]=useState<string>()
  const [hover,hint]=useState<{key:string}>()
  const [flat,fail]=useState(()=>!document.createElement('canvas').getContext('webgl2'))
  const frame=record(null,[snapshot]).head
  const {independent_bytes,unique_bytes}=snapshot.metrics
  const shared=snapshot.pages.filter(p=>p.owners.length>1)
  const current=pin??hover?.key
  const page=current&&slot(current,frame)
  return <>
    <div className="line"><b>CUDA · {frame.config.direct?'Triton':'Gather'}</b>
      <span data-stage={stage}>{stage==='done'?'Complete':stage==='decode'?'Decoding '+active:stage==='fork'?'Forked':'Reading prompt'}</span></div>
    <section className="stats">
      <div>Shared pages<b>{shared.length}</b></div>
      <div>Unique KV<b>{bytes(unique_bytes)}</b></div>
      <div title="Live root and both children if each stored its full KV payload independently, minus actual unique payload.">Avoided duplication<b>{bytes(independent_bytes-unique_bytes)}</b></div>
    </section>
    <div className="scene">
      {!flat&&<Scene frame={frame} filter="All" {...{cmd,pin,select,hint}} fail={()=>fail(true)}/>}
      {flat&&<div className="flat">{snapshot.pages.map(p=><button key={p.key} style={{color:shade(p,frame)}} onClick={()=>select(p.key)}>{p.key}</button>)}</div>}
      <div className="legend">● Shared <span> · {frame.config.page_size} tokens/page</span></div>
      {!flat&&<div className="nav">{views.map((op,i)=><button key={op} aria-label={op} onClick={()=>setCmd({op})}>{['3D','Top','Fit','+','−'][i]}</button>)}</div>}
    </div>
    <div className="line inspector">
      {page?<><b style={{color:shade(page,frame)}}>{page.key} · {page.owners.join(' + ')||'Free'}</b>
        <span>{page.valid?('Tokens '+tokens(page)):'Empty slot'}</span>
        {pin&&<button onClick={()=>select(undefined)}>Unpin</button>}</>:<>Drag to orbit · Click a page to inspect ownership</>}
    </div>
    <div className="answers">{['A','B'].map((id,i)=>{
      const branch=frame.branches.get(id)
      return <article key={id} style={{borderColor:color(branch)}}>
        <div className="line"><b style={{color:color(branch)}}>Branch {id}</b>{branch?.generated??0} tokens</div>
        <pre>{texts[i]||(stage==='done'?'No text returned':'…')}</pre>
      </article>
    })}</div>
    <div className="strip">Page tables · {snapshot.metrics.occupied} / {frame.config.capacity} physical pages in use</div>
    {snapshot.branches.map(branch=><div key={branch.id} className="slots">
      <b style={{color:color(branch)}}>{branch.id}</b>
      {branch.pages.map(key=>{
        const p=slot(key,frame)
        return <button key={key} style={{background:shade(p,frame)}} aria-label={branch.id+' page '+key} aria-pressed={current===key} onClick={()=>select(pin===key?undefined:key)}>{key}</button>
      })}
    </div>)}
    <p>Payload comparison includes the retained root and both branches. Reserved GPU memory stays fixed during a run.</p>
  </>
}

// Keep the renderer across Gradio updates. User text only enters React text nodes.
export function mount(element:HTMLElement, watch:(key:string,cb:()=>void)=>void,props:{value?:string}){
  const host=document.createElement('div')
  const shadow=host.attachShadow({mode:'open'})
  const style=document.createElement('style')
  style.textContent=css
  const container=document.createElement('div')
  shadow.append(style,container)
  const root=createRoot(container)
  function update(){
    if(!element.contains(host))element.append(host)
    const data:Update|undefined=props.value?JSON.parse(props.value):undefined
    root.render(<main>{data?<World key={data.snapshot.run} {...data}/>:<section className="intro">
      <b>Live CUDA cache</b>
      <svg viewBox="0 0 400 130" width="100%" aria-label="Diagram of one shared prefix with two private tails">
        <path d="M155 65 C225 65 190 29 253 29 M155 65 C225 65 190 101 253 101" stroke="#7892af" fill="none" strokeWidth="2"/>
        {['#48dbef','#b59afc','#65e5aa'].map((c,i)=><g key={c} fill={c} transform={'translate('+(i?250:35)+','+([60,24,96][i])+')'}>
          {Array.from({length:i?4:5},(_,j)=><rect key={j} x={j*26} width="21" height="14" rx="3"/>)}
          <text y="-9" fontSize="12">{['Shared prompt','Branch A','Branch B'][i]}</text>
        </g>)}
      </svg>
      <h2>One prompt, two continuations</h2>
      <p>Choose Fork and generate to watch both branches reuse complete pages and write separate tails. Select any page to see its owners.</p>
    </section>}</main>)
  }
  update()
  watch('value',update)
}
