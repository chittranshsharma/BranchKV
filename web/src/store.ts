import { create } from "zustand"
import Ajv from 'ajv'
import schema from '../../schemas/event.json'
import cudaTrace from '../../artifacts/live-cuda.jsonl?url'
import { record, at, type Frame, type Recording, type Event } from './reducer'

const validate = new Ajv({strict:false}).compile<Event>(schema)
const params = new URLSearchParams(location.search)
export const hosted = import.meta.env.MODE === 'pages'
export const replay = hosted || params.has('trace')
export const scene = hosted ? params.get('scene') : null
const fixture = scene==='copy' || scene==='spill' || (!scene && params.has('trace') && params.get('trace')!=='cuda')
export const traceUrl = fixture ? import.meta.env.BASE_URL+'demo.jsonl' : cudaTrace
export const fallback = params.has('2d')
export const replayLink = (query:string) => '?'+query+(fallback?'&2d=1':'')
export type Command = {
  action:string
  id?:string
  target?:string
  n?:number
  task?:string
  preset?:string
}
type Result = {
  command:string
  label:string
  status:'pending'|'accepted'|'completed'|'failed'
  detail?:string
}
type Viewer = {
  connection:'Connected'|'Connecting'|'Offline'|'Trace'
  failure?:string
  history:Recording|null
  frame:Frame|null
  cursor:number|null
  playing:boolean
  streams:Map<string,string>
  result?:Result
  seek:(i:number,playing?:boolean)=>void
  live:()=>void
  send:(body:Command)=>Promise<void>
}
const errorMessage = (err:unknown) => err instanceof Error ? err.message : String(err)
export const useStore = create<Viewer>((set,get) => ({
  connection:'Connecting',history:null, frame:null, cursor:null,playing:false,streams:new Map(),
  seek(i,playing=false) {
    const {history:h} = get()
    if (!h) return
    const index=Math.min(h.events.length-1,Math.max(0,i))
    set({frame:at(h,index),cursor:h.events[index].seq,playing})
  },
  live(){
    set({frame:get().history?.head ?? null,cursor:null,playing:false})
  },
  async send(body) {
    const {cursor,history,connection}=get()
    if(!history || cursor!==null || replay || connection!=='Connected') return
    const command=crypto.randomUUID()
    const label=body.preset ?? body.action
    const result:Result={command,label,status:'pending'}
    set({result})
    try {
      const response=await fetch('/api/command',{
        method:'POST',headers:{'Content-Type':'application/json'},
        body:JSON.stringify({...body,command,run:history.head.event.run}),
        signal:AbortSignal.timeout(15000),
      })
      const {status,detail}=await response.json()
      if(!response.ok || status==='failed') throw Error(typeof detail==='string'?detail:'Request refused by engine')
      if(get().result?.command===command && get().result?.status==='pending')
        set({result:{...result,status:status==='completed'?'completed':'accepted'}})
    } catch(err) {
      if(get().result?.command===command) set({result:{...result,status:'failed',detail:errorMessage(err)}})
    }
  },
}))

function ingest(raw:unknown[],fresh=false) {
  for(const e of raw) if(!validate(e)) throw Error('Invalid event. '+validate.errors?.[0].instancePath+' '+validate.errors?.[0].message)
  const before=useStore.getState()
  const history=record(fresh?null:before.history,raw as Event[])
  const restart=fresh || before.history?.head.event.run!==history.head.event.run
  const live=restart || before.cursor===null
  let result=before.result
  const resync=(raw as Event[]).some(e=>e.type==='snapshot' && e.run===history.head.event.run && e.seq>(before.history?.head.event.seq??-1))
  const streams=restart||resync?new Map():new Map(before.streams)
  for(const e of raw as Event[]) {
    for(const id of e.removed) streams.delete(id)
    if(result && e.op===result.command && (e.status==='completed'||e.status==='failed')) {
      result={...result,status:e.status,detail:e.status==='failed'?e.reason:undefined}
    } else if(e.type==='error' && e.run===history.head.event.run) {
      result={command:e.op,label:e.id||'Engine',status:'failed',detail:e.reason}
    }
  }
  if(!live && before.cursor! < history.events[0].seq) {
    // Keep a frozen frame immutable even if the live ring has rolled past it.
    useStore.setState({playing:false})
  }
  useStore.setState({
    history,streams,result,connection:replay?'Trace':'Connected',failure:undefined,
    ...(live?{frame:history.head,cursor:null,playing:false}:{}),
  })
}

export function connect() {
  let stopped=false
  let socket:WebSocket|undefined
  let timer=0
  const fail=(e:unknown)=>useStore.setState({connection:'Offline',failure:errorMessage(e),playing:false})
  if(replay) {
    fetch(traceUrl,{cache:'no-store'}).then(async res=>{
      if(!res.ok) throw Error('Could not open the selected recording')
      const events=(await res.text()).trim().split(/\r?\n/).map(s=>JSON.parse(s))
      if(stopped) return
      ingest(events,true)
      if(scene==='copy'||scene==='spill') {
        const index=useStore.getState().history!.events.findIndex(e=>
          scene==='copy' ? e.type==='copy' : e.type==='transfer_end' && e.dst?.startsWith('h'))
        if(index>=0) useStore.getState().seek(index)
      }
    }).catch(fail)
  } else {
    let attempts=0
    function open() {
      let fresh=true
      const ws = socket = new WebSocket((location.protocol==='https:'?'wss://':'ws://')+location.host+'/api/events')
      ws.onmessage=message=>{
        if(stopped || ws.readyState!==WebSocket.OPEN) return
        try {
          const {events,text}=JSON.parse(message.data)
          if(events) {
            ingest(events,fresh)
            fresh=false
            attempts=0
          }
          if(text && typeof text.output==='string') {
            const {streams,history}=useStore.getState()
            if(history?.head.branches.has(text.id)) useStore.setState({streams:new Map(streams).set(text.id,text.output.slice(-65536))})
          }
        } catch(e) {
          fail(e)
          ws.close()
        }
      }
      ws.onclose=()=>{
        if(stopped) return
        fail(useStore.getState().failure ?? 'Connection lost. Retrying the local engine…')
        timer=window.setTimeout(open,Math.min(5000,500*2**attempts++))
      }
    }
    open()
  }
  return ()=>{ stopped=true; clearTimeout(timer); socket?.close() }
}
