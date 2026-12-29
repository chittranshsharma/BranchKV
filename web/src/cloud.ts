import {record,type Frame} from './reducer'

const api='https://chittussy-branchkv.hf.space/gradio_api'
const quota='ZeroGPU quota reached. Try Browser now or retry later.'
const interrupted='Cloud stream interrupted. Retry or switch to Browser.'
const options:RequestInit={credentials:'omit',referrerPolicy:'no-referrer',cache:'no-store'}
export type CloudUpdate={frame:Frame;stage:'prefill'|'fork'|'decode'|'done';texts:[string,string]}

function check(response:Response){
  if(response.status===429)throw Error(quota)
  if(!response.ok)throw Error('Cloud GPU unavailable ('+response.status+'). Retry or switch to Browser.')
}

function parseUpdate(value:unknown):CloudUpdate{
  if(typeof value!=='string')throw Error(interrupted)
  const {snapshot,stage,texts}=JSON.parse(value)
  if(snapshot?.type!=='snapshot'||snapshot.config?.backend!=='cuda'||snapshot.config.page_size!==16||
    !Number.isInteger(snapshot.config.capacity)||snapshot.config.capacity<1||snapshot.config.capacity>192||
    snapshot.config.host_capacity!==0||!Array.isArray(texts)||texts.length!==2||texts.some(t=>typeof t!=='string')||
    !['prefill','fork','decode','done'].includes(stage)||!snapshot.metrics)throw Error(interrupted)
  return {frame:record(null,[snapshot]).head,stage,texts:[texts[0],texts[1]]}
}

// Gradio 6.12 emits one JSON data line per queue event. Each generation has its
// own session, so cancelling one tab cannot cancel another tab's work.
export async function runCloud(prompt:string,tasks:[string,string],limit:number,stop:AbortSignal,
  update:(value:CloudUpdate)=>void,progress:(label:string)=>void){
  const session_hash=crypto.randomUUID()
  const signal=AbortSignal.any([stop,AbortSignal.timeout(180_000)])
  const post=(path:string,data:object,init:RequestInit)=>fetch(api+path,{
    ...options,...init,method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({session_hash,fn_index:0,...data}),
  })
  let event_id:string|undefined
  let finished=false
  let reader:ReadableStreamDefaultReader<string>|undefined
  try{
    const joined=await post('/queue/join',{simple_format:true,data:[prompt,...tasks,String(limit)]},{signal})
    check(joined)
    event_id=(await joined.json()).event_id
    if(!event_id)throw Error(interrupted)
    const response=await fetch(api+'/queue/data?session_hash='+session_hash,{...options,signal})
    check(response)
    if(!response.body)throw Error(interrupted)
    reader=response.body.pipeThrough(new TextDecoderStream()).getReader()
    let pending=''
    while(true){
      const {value,done}=await reader.read()
      if(done)throw Error(interrupted)
      const lines=(pending+value).split('\n')
      pending=lines.pop()!
      for(const line of lines){
        if(!line.startsWith('data:'))continue
        const m=JSON.parse(line.slice(5))
        if(m.msg==='close_stream'||m.msg==='server_stopped')throw Error(interrupted)
        if(m.event_id!==event_id)continue
        if(m.msg==='estimation')progress('GPU queue · position '+(m.rank+1))
        if(m.msg==='process_starts')progress('Starting Qwen on ZeroGPU')
        if(m.msg!=='process_completed'&&m.msg!=='process_generating')continue
        finished=m.msg==='process_completed'
        if(m.success===false||m.output?.error){
          const reason=String(m.output?.error??m.title)
          if(/quota|runs limit/i.test(reason))throw Error(quota)
          if(/^(Shorten the prompt|Remove Qwen chat markers)/.test(reason))throw Error(reason.slice(0,180))
          throw Error('Cloud GPU could not finish. Try a shorter prompt or switch to Browser.')
        }
        const next=parseUpdate(m.output?.data?.[0])
        if(finished&&next.stage!=='done')throw Error(interrupted)
        update(next)
        if(finished)return
      }
    }
  }catch(error){
    if(signal.aborted)throw Error(stop.aborted?'Stopped':'GPU queue timed out. Retry or switch to Browser.',{cause:error})
    if(error instanceof TypeError||error instanceof SyntaxError)throw Error(interrupted,{cause:error})
    throw error
  }finally{
    if(event_id&&!finished)void post('/cancel',{event_id},{keepalive:true}).catch(()=>{})
    void reader?.cancel().catch(()=>{})
  }
}
