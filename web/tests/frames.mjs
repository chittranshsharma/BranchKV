import { chromium, expect } from '@playwright/test'
import { preview } from 'vite'
import { createHash } from 'node:crypto'
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs'
import { platform, release } from 'node:os'

const live = process.argv.includes('--live')
const software = process.argv.includes('--software')
const headed = process.argv.includes('--headed')
const viewport = {width:1440, height:900}
const url = 'http://127.0.0.1:5173'
const out = '../artifacts/ui'
const id = (live?'live':'replay') + (software?'-software':'') + (headed?'-headed':'')
const warmups = 2
const trials = 5
const repetitions = warmups + trials
const tokens = 64
const speed = 8
const hash = data => createHash('sha256').update(data).digest('hex')
const trace = live ? null : readFileSync(out + '/frames.jsonl','utf8')
const events = trace?.trim().split(/\r?\n/).map(line=>JSON.parse(line))
const btn = (scope,name) => scope.getByRole('button',{name,exact:true})

function summary(values) {
  const sorted = [...values].sort((a,b)=>a-b)
  const q = p => +sorted[Math.ceil(p * sorted.length)-1].toFixed(2)
  const total = values.reduce((a,b)=>a+b,0)
  return {
    frames:values.length, p50_ms:q(.5), p95_ms:q(.95),
    fps:+(1000 * values.length / total).toFixed(2),
  }
}

async function environment(page) {
  await page.waitForFunction(()=>document.querySelector('canvas[data-slots]')?.frameTimes?.length > 5)
  return page.locator('canvas[data-slots]').evaluate(c=>{
    const gl = c.getContext('webgl2')
    const ext = gl.getExtension('WEBGL_debug_renderer_info')
    return {
      slots:Number(c.dataset.slots), canvas_px:[c.width,c.height], dpr:devicePixelRatio,
      renderer:ext ? gl.getParameter(ext.UNMASKED_RENDERER_WEBGL) : gl.getParameter(gl.RENDERER),
    }
  })
}

async function prepare(page) {
  if (!live) {
    await page.getByLabel('Playback speed').selectOption(String(speed))
    return btn(page,'Play trace')
  }
  await btn(page,'Guided experiments').click()
  const dialog = page.getByRole('dialog')
  await btn(dialog,'Shared prefix').click()
  await btn(dialog,'Run experiment').click()
  await expect(page.getByRole('status')).toHaveText(/Shared prefix completed/, {timeout:30000})
  await btn(page,'More branch actions').click()
  await btn(dialog,'Generate all').click()
  await dialog.getByLabel('Tokens per branch').fill(String(tokens))
  return btn(dialog,'Generate all')
}

// Bound the sampling window in browser time, independently of driver polling,
// startup, setup dialogs and Playwright's actionability and network waits.
async function measure(page) {
  const start = await prepare(page)
  const slider = page.getByLabel('Event timeline')
  await slider.evaluate(el=>{
    const c = document.querySelector('canvas[data-slots]')
    c.frameTimes.length = 0
    const times = []
    const observer = new MutationObserver(()=>times.push(performance.now()))
    observer.observe(el, {attributes:true, attributeFilter:['aria-valuetext']})
    el.probe = {times, observer}
  })
  await start.click()
  let liveState
  if (live) {
    await expect(page.getByRole('status')).toHaveText(/Generate8 completed/, {timeout:120000})
    liveState = await (await page.request.get(url + '/api/snapshot')).json()
    const branches = liveState.branches.filter(b=>b.parent)
    expect(branches).toHaveLength(8)
    expect(branches.every(b=>b.generated===tokens && b.phase==='done')).toBe(true)
  } else {
    await expect(btn(page,'Pause trace')).toBeVisible()
    await expect(slider).toHaveValue(String(events.length-1), {timeout:120000})
  }
  const sample = await slider.evaluate(el=>{
    const {times, observer} = el.probe
    observer.disconnect()
    const frames = document.querySelector('canvas[data-slots]').frameTimes
    const selected = frames.filter(t=>t>=times[0] && t<=times.at(-1))
    return {
      timeline_updates:times.length,
      active_ms:+(times.at(-1)-times[0]).toFixed(2),
      intervals_ms:selected.slice(1).map((t,i)=>+(t-selected[i]).toFixed(3)),
    }
  })
  expect(sample.intervals_ms.length).toBeGreaterThan(1)
  if (!live) expect(sample.timeline_updates).toBe(events.length)
  return {
    ...sample, ...summary(sample.intervals_ms),
    total_events:live ? liveState.seq+1 : events.length,
    final_occupied:(live ? liveState : events.at(-1)).metrics.occupied,
  }
}

async function run() {
  mkdirSync(out,{recursive:true})
  const server = await preview({preview:{host:'127.0.0.1',port:5173,strictPort:true}})
  let browser
  try {
    browser = await chromium.launch({
      channel:software?undefined:'chromium', headless:!headed,
      args: software ? ['--use-angle=swiftshader'] : [],
    })
    const page = await browser.newPage({viewport})
    const errors = []
    page.on('pageerror',e=>errors.push(e.message))
    let config
    if (live) {
      config = (await (await page.request.get(url + '/api/snapshot')).json()).config
      expect(config.backend,'Run against a disposable fixture server').toBe('fixture')
    } else {
      config = events[0].config
      await page.route('**/demo.jsonl', route=>route.fulfill({body:trace,contentType:'application/x-ndjson'}))
    }
    await page.goto(url + (live?'/?measure=1':'/?measure=1&trace=1'))
    await environment(page)
    const first = await measure(page)
    const env = await environment(page)
    expect(env.slots).toBe(config.capacity+config.host_capacity)
    if (!live) expect(env.slots).toBe(4352)
    const results = {
      mode:id, command:'npm run bench' + (process.argv.length>2?' -- '+process.argv.slice(2).join(' '):''),
      build_html_sha256:hash(readFileSync('dist/index.html')), node:process.version,
      host:platform()+' '+release(), browser:'Chromium '+browser.version(), headless:!headed, ...env,
      viewport, config, warmups, trials,
      workload:live ? {preset:'Shared prefix',action:'generate8',tokens_per_branch:tokens}
        : {file:'frames.jsonl',sha256:hash(trace),speed,events:events.length},
      rows:[],
    }
    console.log(id, env)
    for(let i=0; i<repetitions; i++) {
      const row = {warmup:i<warmups, ...(i===0 ? first : await measure(page))}
      results.rows.push(row)
      console.log(i+1, row.frames, row.p50_ms, row.p95_ms, row.fps)
    }
    expect(errors).toEqual([])
    const s = summary(results.rows.slice(warmups).flatMap(row=>row.intervals_ms))
    results.summary = s
    const base = out + '/' + id
    writeFileSync(base+'.json',JSON.stringify(results,null,2)+'\n')
    const columns = ['warmup','total_events','timeline_updates','active_ms','frames','p50_ms','p95_ms','fps']
    writeFileSync(base+'.csv',[columns,...results.rows.map(row=>columns.map(k=>row[k]))].join('\n')+'\n')
    writeFileSync(base+'.md',[
      '# BranchKV frame times · '+id, '',
      results.browser+' · '+(headed?'headed':'headless')+' · '+env.renderer, '',
      env.slots+' slots · '+viewport.width+'×'+viewport.height+' viewport · '+env.canvas_px.join('×')+' WebGL canvas', '',
      live?'Live byte fixture, eight tasks × '+tokens+' tokens.':'Recorded byte fixture, '+events.length+' events at '+speed+'×.', '',
      'Across '+trials+' measured runs after '+warmups+' warm-ups, '+s.frames+' intervals between render callbacks gave a median of **'+s.p50_ms+' ms**, p95 **'+s.p95_ms+' ms** and **'+s.fps+' FPS**.', '',
      '[Raw intervals]('+id+'.json) · [Trials]('+id+'.csv) · [Method](../../docs/viewer.md)', '',
    ].join('\n'))
    console.log(s)
  } finally {
    await browser?.close()
    await server.close()
  }
}
await run()
