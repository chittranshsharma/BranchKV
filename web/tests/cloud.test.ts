import {expect,it,vi,afterEach} from 'vitest'
import {runCloud} from '../src/cloud'

afterEach(()=>vi.restoreAllMocks())

const event={v:1,seq:2,run:'test',ms:12,type:'snapshot',
  config:{capacity:8,host_capacity:0,page_size:16,backend:'cuda',direct:true},
  branches:[],pages:[],removed:[],metrics:{occupied:0,independent_bytes:0,unique_bytes:0}}
const reply=(stage:string)=>({event_id:'job',msg:stage==='done'?'process_completed':'process_generating',
  success:true,output:{data:[JSON.stringify({snapshot:event,stage,texts:['A','B']})]}})
const go=(update=vi.fn())=>runCloud('context',['first','second'],16,new AbortController().signal,update,vi.fn())
function mock(messages:object[]){
  const payload=messages.map(m=>'data: '+JSON.stringify(m)+'\r\n\r\n').join('')
  const body=new ReadableStream({start(c){
    for(const s of [payload.slice(0,11),payload.slice(11)])c.enqueue(new TextEncoder().encode(s))
    c.close()
  }})
  return vi.spyOn(globalThis,'fetch').mockResolvedValueOnce(Response.json({event_id:'job'})).mockResolvedValueOnce(new Response(body))
}

it('streams only this job, including split SSE frames and the final response',async()=>{
  const fetch=mock([{...reply('fork'),event_id:'other'},reply('decode'),reply('done')])
  const update=vi.fn()
  await go(update)
  expect(update.mock.calls.map(([v])=>v.stage)).toEqual(['decode','done'])
  expect(JSON.parse(String(fetch.mock.calls[0][1]?.body)).data).toEqual(['context','first','second','16'])
  expect(fetch.mock.calls[0][1]?.credentials).toBe('omit')
})

it('reports exhausted quota without displaying provider HTML',async()=>{
  mock([{event_id:'job',msg:'process_completed',success:false,output:{error:'<b>ZeroGPU runs limit</b>'}}])
  await expect(go()).rejects.toThrow(/quota/)
})

it('rejects incomplete generation and requests cancellation',async()=>{
  const fetch=mock([reply('decode')]).mockResolvedValueOnce(new Response())
  await expect(go()).rejects.toThrow(/interrupt/i)
  expect(fetch.mock.calls[2][0]).toMatch(/cancel$/)
})
