export interface Config {
  backend:string
  model:string
  capacity:number
  host_capacity:number
  page_size:number
  bytes_per_token:number
  direct:boolean
}
export interface Page {
  key:string
  gen:number
  start:number
  valid:number
  owners:string[]
  state:'free'|'resident'|'out'|'in'
  last:string
  reason:string
}
export interface Branch {
  id:string
  parent:string|null
  task:string
  phase:string
  length:number
  generated:number
  pages:string[]
  color:number
}
export interface Metrics {
  unique_bytes:number
  independent_bytes:number
  occupied:number
  pool_bytes:number
  transfer_bytes:number
  wait_ms:number|null
  ttft_ms:number|null
  quota:number
  free_bytes:number|null
  total_bytes:number|null
  allocated_bytes:number|null
  reserved_bytes:number|null
  cancellations:number
  reused_tokens:number
}
export interface Event {
  v:1
  run:string
  seq:number
  ms:number
  type:string
  op:string
  reason:string
  policy:string
  pages:Page[]
  branches:Branch[]
  removed:string[]
  metrics:Metrics
  config?:Config
  id?:string
  src?:string
  dst?:string
  bytes?:number
  status?:string
}
export type Frame = {
  event:Event
  config:Config
  pages:Map<string, Page>
  branches:Map<string, Branch>
}
export type Recording = {
  head:Frame
  events:Event[]
  frames:Map<number, Frame>
  retired:string[]
}

export const MAX_EVENTS = 2048
const interval = 64

export function slot(key:string, frame:Frame):Page {
  return frame.pages.get(key) ?? {key,gen:0,start:0,valid:0,owners:[],state:'free',last:'',reason:''}
}

export function inPool(key:string, c:Config) {
  return /^[gh](0|[1-9]\d*)$/.test(key) && Number(key.slice(1)) < (key.startsWith('h')?c.host_capacity:c.capacity)
}

function clone(f:Frame):Frame {
  return {...f,pages:new Map(f.pages),branches:new Map(f.branches)}
}

// A batch writes into private maps. Page and branch objects are immutable across frames.
function apply(f:Frame | undefined, e:Event):Frame {
  if(e.type==='snapshot') {
    if(!e.config || e.config.capacity+e.config.host_capacity>32768) throw Error('Missing config or unsupported bank size')
    f = {event:e,config:e.config,pages:new Map(),branches:new Map()}
  }
  if (!f) throw Error('Waiting for a snapshot')
  for (const p of e.pages) {
    if(!inPool(p.key, f.config) || p.valid > f.config.page_size) throw Error('Invalid page in stream')
    // record() mutates only a private clone. Reject the entire batch before
    // publishing a page regression with unrelated branch edits or removals.
    if ((f.pages.get(p.key)?.gen ?? -1) > p.gen) throw Error('Stale slot generation. Refreshing snapshot.')
    f.pages.set(p.key,p)
  }
  for(const b of e.branches) f.branches.set(b.id,b)
  for(const id of e.removed) f.branches.delete(id)
  f.event=e
  return f
}

// Reconstruct any retained state with at most 63 deltas.
export function at(h:Recording,i:number):Frame {
  if(i===h.events.length-1) return h.head
  if(!h.events[i]) throw Error('Frame no longer retained')
  let j=i
  while(j>=0 && !h.frames.has(h.events[j].seq)) j--
  if (j<0) throw Error('Missing base snapshot')
  const f=h.frames.get(h.events[j].seq)!
  if (j===i) return f
  let frame=clone(f)
  while(j<i) frame=apply(frame,h.events[++j])
  return frame
}

export function record(prev:Recording|null, batch:Event[]):Recording {
  const retired=prev?.retired.slice() ?? []
  let events=prev?.events.slice() ?? []
  const frames=new Map(prev?.frames)
  let head=prev ? clone(prev.head) : undefined
  for(const e of batch) {
    if(e.v!==1 || !Number.isSafeInteger(e.seq) || !Number.isFinite(e.ms)) throw Error('Invalid event header')
    if(head && e.run !== head.event.run) {
      if(retired.includes(e.run)) continue
      if(e.type!=='snapshot') throw Error('Unknown run. Refreshing snapshot.')
      retired.push(head.event.run)
      if(retired.length>32) retired.shift()
      head=undefined
    }
    if(head && e.seq<=head.event.seq) continue
    if(!head || e.seq!==head.event.seq+1) {
      if(e.type!=='snapshot') throw Error('Sequence gap. Refreshing snapshot.')
      events=[]
      frames.clear()
    }
    head=apply(head,e)
    events.push(e)
    if(e.type==='snapshot' || e.seq%interval===0) frames.set(e.seq,clone(head))
    if(events.length>MAX_EVENTS) {
      const i=events.findIndex((event,i)=>i>=interval && frames.has(event.seq))
      const start=frames.get(events[i].seq)!
      events.slice(0,i).forEach(event=>frames.delete(event.seq))
      events=events.slice(i)
      events[0]={...events[0],type:'snapshot',config:start.config,pages:[...start.pages.values()],branches:[...start.branches.values()],removed:[]}
    }
  }
  if (!head) throw Error('Empty event stream')
  return {events,frames,head,retired}
}
