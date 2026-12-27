import { expect, it } from 'vitest'
import { readFileSync } from 'node:fs'
import { record, at, MAX_EVENTS, type Event } from '../src/reducer'

const page = { key:'g0', gen:2, valid:4, owners:['root'], state:'resident', start:0, reason:'', last:'write' }
const event = (seq:number, extra = {}) => ({
  v:1, run:'one', seq, type:seq ? 'append' : 'snapshot',
  pages:[{...page, valid:seq % 12 + 1}], branches:[], removed:[], ms:seq,
  ...(seq ? {} : { config:{capacity:10, host_capacity:0, page_size:16} }), ...extra,
} as unknown as Event)

it('applies sparse deltas, handles repeats and keeps a selected frame immutable', () => {
  const first = record(null,[event(0),event(1)])
  const history = record(first,[event(1),event(2)])
  expect(at(history, 1).pages.get('g0')?.valid).toEqual(2)
  expect(first.head.event.seq).toBe(1)
  expect(history.events.length).toBe(3)
})
it('rejects an entire stale event, including branch removals, before publication', () => {
  const root={id:'root',parent:null,task:'Repository',phase:'ready',length:1,generated:0,pages:['g0'],color:0}
  const history = record(null,[event(0,{branches:[root]})])
  const stale = event(1,{pages:[{...page,gen:1}],removed:['root']})
  expect(() => record(history,[stale])).toThrow(/stale slot generation/i)
  expect(history.head.pages.get('g0')?.gen).toBe(2)
  expect(history.head.branches.get('root')).toEqual(root)
  expect(history.head.event.seq).toBe(0)
  expect(history.events).toHaveLength(1)
})
it('rejects holes before publishing the batch', () => {
  const history = record(null,[event(0),event(1)])
  expect(() => record(history,[event(2), event(4),event(3)])).toThrow(/sequence/i)
  expect(history.head.event.seq).toBe(1)
  expect(() => record(history,[event(2,{run:'two'})])).toThrow(/run/i)
})
it('resets on restart and recovers from gaps on an authoritative snapshot', () => {
  const history = record(null,[event(0),event(1)])
  const newer = record(history,[event(7,{type:'snapshot', config:history.head.config})])
  expect(newer.events.length).toBe(1)
  expect(record(newer,[event(0,{run:'two', pages:[]})]).head.pages.size).toBe(0)
})
it('bounds retained history and reconstructs arbitrary seeks after eviction', () => {
  const h = record(null, Array.from({length:MAX_EVENTS + 77},(_,i)=>event(i)))
  expect(h.events.length).toBeLessThanOrEqual(MAX_EVENTS)
  expect(h.events[0].type).toBe('snapshot')
  for (let i=0; i<h.events.length; i+=21) expect(at(h,i).pages.get('g0')?.valid).toBe(h.events[i].seq%12+1)
})

it('agrees with independently reduced Python checkpoints and final tables', () => {
  const events: Event[] = readFileSync('public/demo.jsonl','utf8').trim().split(/\r?\n/).map(s=>JSON.parse(s))
  const expected: {seq:number}[] = JSON.parse(readFileSync('../tests/canonical.json','utf8'))
  expect(expected.length).toBeGreaterThan(0)
  const h = record(null, events)
  for (const checkpoint of expected) {
    const snap = at(h,h.events.findIndex(e=>e.seq===checkpoint.seq))
    expect({
      seq:snap.event.seq,
      pages:[...snap.pages.values()].filter(p=>p.valid).sort((a,b)=>a.key<b.key?-1:1),
      branches:[...snap.branches.values()].sort((a,b)=>a.id<b.id?-1:1),
    }).toEqual(checkpoint)
  }
})
