import { test, expect } from '@playwright/test'
import { readFileSync } from 'node:fs'
import { PNG } from 'pngjs'
import { branch, button, inspector, jump, sharedTile, snapshot, timeline } from './inspector'

test('CUDA recording works offline and exports the selected trace', async ({page}) => {
  const calls:string[]=[]
  page.on('websocket',socket=>calls.push(socket.url()))
  page.on('request',req=>{if(req.url().includes('/api/')) calls.push(req.url())})
  await page.goto('/?trace=cuda')
  await expect(page.locator('.mode')).toHaveText('Trace · CUDA',{timeout:5000})
  await expect(branch(page,'types')).toContainText('32 out')
  await expect(button(page,'Generate')).toBeDisabled()
  await jump(page,'g0')
  await expect(inspector(page)).toContainText('Owners 9')
  const download=page.waitForEvent('download')
  await button(page,'Download trace').click()
  const file=readFileSync(await (await download).path())
  expect(file.equals(readFileSync('../artifacts/live-cuda.jsonl'))).toBe(true)
  await page.getByRole('link',{name:'Open fixture recording'}).click()
  await expect(page.locator('.mode')).toHaveText('Trace · Fixture')
  expect(calls).toEqual([])
})

test('switching views keeps 3D until the active canvas loses its context', async ({page}) => {
  await page.goto('/?trace=cuda')
  const canvas = page.locator('canvas[data-slots]')
  await expect(canvas).toBeVisible()
  const previous = await canvas.elementHandle()
  await button(page,'Branch graph').click()
  await expect(page.getByRole('region',{name:'Branch graph'})).toBeVisible()
  await button(page,'Page table').click()
  await expect(canvas).toHaveCount(0)
  // Fiber releases WebGL asynchronously when a view is removed.
  await previous!.evaluate(node => node.dispatchEvent(new Event('webglcontextlost')))
  await button(page,'Memory map').click()
  await expect(canvas).toBeVisible({timeout:5000})
  await canvas.dispatchEvent('webglcontextlost')
  await expect(page.getByLabel('2D memory map')).toBeVisible()
  await expect(canvas).toHaveCount(0)
})

test('shared tiles draw, respond to picking and export a screenshot', async ({page}) => {
  const errors: string[] = []
  page.on('pageerror', e => errors.push(e.message))
  await page.goto('/?trace=1')
  await expect(button(page,'Generate')).toBeDisabled()
  const position = await sharedTile(page)
  await snapshot(page,'desktop')
  const canvas = page.locator('canvas[data-slots]')
  await canvas.hover({position})
  await expect(page.getByRole('tooltip')).toContainText('5 owners')
  await canvas.click({position})
  await expect(inspector(page)).toContainText('Owners 5')
  await expect(inspector(page)).toContainText('16 / 16')
  await expect(inspector(page)).toContainText('tests')
  await page.keyboard.press('Escape')
  await expect(inspector(page)).toBeHidden()
  const download = page.waitForEvent('download')
  await button(page,'Screenshot').click()
  const {width,height} = PNG.sync.read(readFileSync(await (await download).path()))
  expect(width).toBeGreaterThan(800)
  expect(height).toBeGreaterThan(500)
  expect(errors).toEqual([])
})

test('scrub through both tail splits, step, play, pause and inspect a transfer', async ({page}) => {
  const commands: string[] = []
  page.on('request', r => { if (r.method()==='POST') commands.push(r.url()) })
  await page.goto('/?trace=1')
  const slider = timeline(page)
  await slider.fill('8')
  await expect(page.getByText('Viewing history')).toBeVisible()
  await jump(page,'g1')
  await expect(inspector(page)).toContainText('Owners 4')
  await expect(inspector(page)).toContainText('15 / 16')
  await button(page,'Next event').click()
  await expect(slider).toHaveValue('9')
  await button(page,'Previous event').click()
  await expect(slider).toHaveValue('8')
  await slider.fill('10')
  await jump(page,'g2')
  await expect(inspector(page)).toContainText('Copied 15 valid tokens from g1')
  await expect(inspector(page)).toContainText('left')
  await expect(branch(page,'right')).toContainText('31 in')
  await button(page,'Fit page').click()
  if (process.env.BRANCHKV_CAPTURE) {
    await page.waitForTimeout(900) // Let the copy animation settle in the evidence frame.
    await snapshot(page,'copy')
  }
  await slider.fill('14')
  await expect(branch(page,'right')).toContainText('32 in')
  await jump(page,'g1')
  await expect(inspector(page)).toContainText('Owners 2')
  await expect(inspector(page)).toContainText('15 / 16')
  await slider.fill('30')
  await jump(page,'h0')
  await expect(inspector(page)).toContainText('RAM')
  await expect(inspector(page)).toContainText('alpha')
  await expect(inspector(page)).toContainText(/Transfer end.*g0 → h0/)
  await button(page,'Play trace').click()
  await expect.poll(async () => Number(await slider.inputValue())).toBeGreaterThan(30)
  await button(page,'Pause trace').click()
  await expect(button(page,'Play trace')).toBeVisible()
  expect(commands).toEqual([])
})

for (const [width,height] of [[1280,720],[390,844]]) {
  test(`memory map and inspector fit ${width}×${height}`, async ({page}) => {
    await page.setViewportSize({width,height})
    await page.goto('/?trace=1')
    await sharedTile(page)
    await snapshot(page, width===390?'mobile':'compact')
    await jump(page,'g0')
    await expect(inspector(page)).toBeInViewport()
    await expect(button(page,'Close inspector')).toBeInViewport()
    if (width===390) await snapshot(page,'drawer')
  })
}
