import { describe, expect, test, vi } from 'vitest'
import { Tensor } from 'onnxruntime-web'
import { cacheInfo, cacheNames, nextToken, promptText, checkLength, prepareInputs,
  type Request, type Reply } from '../src/browser-model'

vi.stubGlobal('self',{})
const {runInference}=await import('../src/inference.worker')
vi.unstubAllGlobals()

function outputs(n:number) {
  return Object.fromEntries(Array.from({length:60},(_,i)=>[
    'present.'+Math.floor(i/2)+(i%2?'.value':'.key'),
    {type:'float32', dims:[1,3,n,64], size:3*n*64},
  ]))
}

describe('browser inference',()=>{
  test('uses the full SmolLM2 chat boundary',()=>{
    expect(promptText('one\ntwo')).toContain('<|im_start|>user\none\ntwo<|im_end|>\n<|im_start|>assistant\n')
    expect(()=>promptText('  ')).toThrow()
  })
  test('reserves room for every answer token before starting',()=>{
    expect(()=>checkLength(448,64)).not.toThrow()
    expect(()=>checkLength(449,64)).toThrow(/449/)
    expect(()=>checkLength(10,-1)).toThrow()
  })
  test('takes the largest finite logit from the final position',()=>{
    expect(nextToken(new Float32Array([30,20,10,-8,-2,-5]),3)).toBe(1)
    expect(()=>nextToken(new Float32Array([0,NaN]),2)).toThrow()
  })
  test('sums actual returned key and value buffers across all layers',()=>{
    const good=outputs(19)
    expect(cacheInfo(good,19)).toEqual({positions:19,bytes:875520})
    expect(()=>cacheInfo(good,20)).toThrow()
    good['present.29.value'].dims[2]=17
    expect(()=>cacheInfo(good,19)).toThrow()
    delete good['present.29.value']
    expect(()=>cacheInfo(good,19)).toThrow()
  })
})

describe('forked browser inference',()=>{
  const request:Request={prompt:'Context',tasks:['Explain A','Explain B'],limit:3,cpu:true}
  test('splits fully formatted inputs only at an actual token boundary',()=>{
    const encode=vi.fn((text:string)=>text.includes('Explain A')?[1,4,31,2]:[1,4,32,2])
    const inputs=prepareInputs(request,encode)
    expect(encode.mock.calls).toEqual([
      [promptText('Context\n\nExplain A')],[promptText('Context\n\nExplain B')],
    ])
    expect(inputs).toEqual({input:[1,4],branches:[[1,4,31,2],[1,4,32,2]]})
    expect(()=>prepareInputs(request,()=>[1,4,2])).toThrow(/different/)
    expect(()=>prepareInputs({...request,tasks:['a','  ']},encode)).toThrow(/non-empty/)
  })
  test.each(['Explain A','Explain B'])('rejects an overlong %s including its answer budget',task=>{
    expect(()=>prepareInputs(request,text=>text.includes(task)?Array(510).fill(1):[1,2])).toThrow(/510/)
  })

  function engine(next:number[]){
    const calls:{ids:number[],past:Tensor[],present:Tensor[]}[]=[]
    const frames:Extract<Reply,{type:'frame'}>[]=[]
    const done:string[]=[]
    const disposed=new Set<Tensor>()
    return {
      calls,frames,done,disposed,Tensor,provider:'WASM' as const,
      decode:(ids:number[])=>ids.join(','),
      send(reply:Reply){
        if(reply.type==='frame')frames.push(reply)
        if(reply.type==='done')done.push(reply.reason)
      },
      async run(feeds:Record<string,Tensor>){
        const ids=Array.from(feeds.input_ids.data as BigInt64Array,Number)
        const past=cacheNames.map(name=>feeds['past_key_values.'+name])
        const start=past[0].dims[2]
        expect(past.every(t=>t.location==='cpu' && t.dims[2]===start)).toBe(true)
        expect(feeds.position_ids.data).toEqual(BigInt64Array.from(ids,(_,i)=>BigInt(start+i)))
        const n=start+ids.length
        expect(feeds.attention_mask.data).toEqual(new BigInt64Array(n).fill(1n))
        const token=next[calls.length]
        if(token===undefined)throw Error('Unexpected forward')
        const logits=new Float32Array(49152)
        logits[token]=1
        const result:Record<string,Tensor>={logits:new Tensor('float32',logits,[1,1,49152])}
        const present=cacheNames.map(name=>result['present.'+name]=
          new Tensor('float32',new Float32Array(n*192),[1,3,n,64]))
        for(const t of Object.values(result)){
          const dispose=t.dispose.bind(t)
          t.dispose=()=>{
            if(disposed.has(t))throw Error('Double disposal')
            disposed.add(t)
            dispose()
          }
        }
        calls.push({ids,past,present})
        return result
      },
    }
  }

  test('borrows all 60 tensors twice, then alternates private caches through independent EOS and cap',async()=>{
    const prefix=Array(33).fill(8)
    const a=[...prefix,...Array(33).fill(9)], b=[...prefix,10,11]
    const model=engine([2,2,2,21,31,22,32,2,33,34])
    await runInference({input:prefix,branches:[a,b]},3,model)
    const {calls,frames}=model
    expect(calls.map(call=>call.ids)).toEqual([
      prefix.slice(0,32),[8],a.slice(33,65),[9],[10,11],[21],[31],[22],[32],[33],
    ])
    for(const [i,source] of [[1,0],[2,1],[3,2],[4,1],[5,3],[6,4],[7,5],[8,6],[9,8]]){
      expect(calls[i].past.every((t,k)=>t===calls[source].present[k])).toBe(true)
    }
    expect(frames.map(f=>f.fork?.reused)).toEqual([false,false,false,false,true,true,true,true,true,true])
    expect(frames[2].fork?.branches[1]).toMatchObject({input:0,generated:0,bytes:0})
    expect(frames.at(-1)).toMatchObject({
      sample:{input:33,generated:0,bytes:33*46080,text:''},
      fork:{shared:33,reused:true,branches:[
        {input:66,generated:2,bytes:68*46080,text:'21,22'},
        {input:35,generated:3,bytes:38*46080,text:'31,32,33'},
      ]},
    })
    expect(model.done).toEqual(['Token limit'])
    expect(model.disposed.size).toBe(calls.length*61)
  })
  test('releases prefix and first branch if the second forward fails',async()=>{
    const model=engine([2,3])
    await expect(runInference({input:[1],branches:[[1,4],[1,5]]},3,model)).rejects.toThrow('Unexpected forward')
    expect(model.frames.every(f=>!f.fork?.reused)).toBe(true)
    expect(model.disposed.size).toBe(2*61)
  })
  test('keeps a single prompt on the original frame and EOS path',async()=>{
    const model=engine([9,2])
    const inputs=prepareInputs({...request,tasks:undefined},()=>[1,4,2])
    await runInference(inputs,3,model)
    expect(model.calls.map(call=>call.ids)).toEqual([[1,4,2],[9]])
    expect(model.frames.at(-1)).toMatchObject({sample:{input:3,generated:1,bytes:4*46080,text:'9'}})
    expect(model.frames.every(f=>!f.fork)).toBe(true)
    expect(model.done).toEqual(['End of response'])
    expect(model.disposed.size).toBe(2*61)
  })
})
