import { describe, expect, test } from 'vitest'
import { cacheInfo, nextToken, promptText, checkLength } from '../src/browser-model'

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
