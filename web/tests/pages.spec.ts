import { test, expect } from '@playwright/test'
import { button, inspector, sharedTile, timeline } from './inspector'

test('playground waits for consent to download, handles failure and stops a retry', async ({page,context})=>{
  const requests:string[]=[]
  await context.route('https://huggingface.co/**',async route=>{
    requests.push(route.request().url())
    if(requests.length===1)await route.abort()
    else await route.fulfill({body:'invalid',headers:{'access-control-allow-origin':'*'}})
  })
  await page.goto('./')
  await page.getByRole('link',{name:'Playground'}).click()
  const canvas=page.getByLabel('3D KV cache',{exact:true})
  await expect(canvas).toHaveAttribute('data-generated','0')
  await page.getByLabel('Your prompt').fill(' ')
  await expect(button(page,'Generate')).toBeDisabled()
  await button(page,'Try example').click()
  expect(requests).toEqual([])
  await button(page,'Generate').click()
  await expect(page.getByRole('alert')).toContainText('Download')
  await button(page,'Retry').click()
  await expect(page.getByRole('alert')).toContainText('verification failed')
  await expect(canvas).toHaveAttribute('data-prompt','0')
  await context.unroute('https://huggingface.co/**')
  let resolve!:()=>void
  const promise=new Promise<void>(done=>{resolve=done})
  await context.route('https://huggingface.co/**',async route=>{
    await promise
    await route.abort()
  })
  await button(page,'Retry').click()
  try {await button(page,'Stop').click()} finally {resolve()}
  await context.unrouteAll({behavior:'wait'})
  await expect(page.getByText('Stopped',{exact:true})).toBeVisible()
  await button(page,'Clear run').click()
  await expect(page.getByLabel('Your prompt')).toHaveValue('')
})

test('phone playground fits and keeps keyboard inspection without WebGL',async ({page})=>{
  await page.setViewportSize({width:390,height:844})
  await page.goto('./?play=1&2d=1')
  await expect(page.getByLabel('2D KV cache',{exact:true})).toBeInViewport()
  await page.locator('.pg-map-stage').press('ArrowRight')
  await expect(page.getByRole('status')).toContainText('Layer 1')
  await button(page,'Unpin tile').click()
  await expect(button(page,'Generate')).toBeInViewport()
  expect(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth)).toBeTruthy()
})

if(process.env.BRANCHKV_BROWSER_MODEL==='1'){
  test('real inference returns fresh CPU answers with matching KV positions',async ({page})=>{
    test.setTimeout(600_000)
    await page.goto('./?play=1')
    await page.getByLabel('Compute').selectOption('cpu')
    await page.getByLabel('Max output').selectOption('16')
    for(const [country,city] of [['France','Paris'],['Japan','Tokyo']]){
      await page.getByLabel('Your prompt').fill('What is the capital of '+country+'?')
      await button(page,'Generate').click()
      await expect(page.locator('.pg-badge')).not.toHaveText('Running',{timeout:540_000})
      await expect(page.locator('.pg-provider')).toHaveText('WASM')
      await expect(page.locator('.pg-output pre')).toContainText(city)
      const [input,generated,payload]=await page.locator('.pg-stats dd').allTextContents()
      expect(Number(generated)).toBeGreaterThan(0)
      expect(payload).toBe(((Number(input)+Number(generated))*46080/1048576).toFixed(2)+' MiB')
      await expect(page.locator('canvas[data-prompt]')).toHaveAttribute('data-generated',generated)
    }
  })
}

test('public demo loads at a project subpath and explores both recordings without an engine', async ({page,baseURL}) => {
  const failures:string[]=[]
  page.on('pageerror', error => failures.push(error.message))
  page.on('websocket', socket => failures.push(socket.url()))
  page.on('response', res => {
    if (res.status() >= 400 || !res.url().startsWith(baseURL!) || res.url().includes('/api/')) failures.push(res.url())
  })
  await page.goto('./')
  await expect(page.locator('.mode')).toHaveText('Trace · CUDA')
  await expect(page.locator('.brand img')).toHaveJSProperty('naturalWidth',36)
  await sharedTile(page)
  await expect(button(page,'Generate')).toHaveCount(0)
  await page.getByRole('link',{name:'Shared prefix'}).click()
  await expect(inspector(page)).toContainText('Owners 9')
  await page.getByRole('link',{name:'Copy on write'}).click()
  await expect(timeline(page)).toHaveValue('10')
  await expect(inspector(page)).toContainText('Copied 15 valid tokens from g1')
  await page.getByRole('link',{name:'Spill to RAM'}).click()
  await expect(timeline(page)).toHaveValue('30')
  await expect(inspector(page)).toContainText('g0 → h0')
  await page.getByRole('link',{name:'Open CUDA recording'}).click()
  await expect(timeline(page)).toHaveValue('332')
  await button(page,'Play trace').click()
  await expect(button(page,'Pause trace')).toBeVisible()
  await button(page,'Pause trace').click()
  expect(failures).toEqual([])
})

test('phone layout can switch traces and open a recorded copy on the 2D fallback', async ({page})=>{
  await page.setViewportSize({width:390,height:844})
  await page.goto('./?2d=1')
  await expect(page.getByLabel('2D memory map')).toBeVisible()
  await expect(page.getByRole('link',{name:'Open fixture recording'})).toBeInViewport()
  await button(page,'Open sessions').click()
  await page.getByRole('link',{name:'Copy on write'}).click()
  await expect(page.getByLabel('2D memory map')).toBeVisible()
  await expect(inspector(page)).toBeInViewport()
  await expect(inspector(page)).toContainText('Page g2')
  await button(page,'Close inspector').click()
  await expect(timeline(page)).toHaveValue('10')
  expect(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth)).toBeTruthy()
})
