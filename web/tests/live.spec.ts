import { test, expect, type Page, type WebSocketRoute } from '@playwright/test'
import { readFileSync } from 'node:fs'
import type { Event } from '../src/reducer'
import { branch, button, inspector, jump, sharedTile, snapshot, timeline } from './inspector'

const state = async (page:Page):Promise<Event> => (await page.request.get('/api/snapshot')).json()

test.beforeEach(async ({request}) => {
  const r = await request.get('/api/health')
  expect(await r.json(), 'Tests replace the active run. Use a dedicated fixture server.')
    .toMatchObject({backend:'fixture', ready:true})
})

async function confirm(page:Page, name:string) {
  await page.getByRole('dialog').getByRole('button',{name,exact:true}).click()
}

async function experiment(page:Page, name:string) {
  await button(page,'Guided experiments').click()
  await confirm(page,name)
  await confirm(page,'Run experiment')
}

async function release(page:Page, id:string) {
  await branch(page,id).click()
  await button(page,'More branch actions').click()
  await confirm(page,'Release branch')
  await confirm(page,'Release branch')
  await expect(branch(page,id)).toHaveCount(0)
}

test('fork a checkpoint, split on append, preserve the sibling, release every page', async ({page}) => {
  await page.goto('/')
  await page.getByRole('button', {name:/Engine settings/}).click()
  await page.getByRole('button', {name:/Reset demo/}).click()
  await confirm(page,'Reset demo')
  await expect(page.getByLabel('Session tree').getByRole('button')).toHaveCount(0)
  await page.getByLabel('Session controls').getByRole('button',{name:'Load bundled example'}).click()
  await page.getByLabel('Root length in tokens').fill('31')
  await page.getByLabel('New name').fill('root')
  await confirm(page,'Prefill')
  await branch(page,'root').click()
  await button(page,'More branch actions').click()
  await confirm(page,'Create checkpoint')
  await page.getByLabel('New name').fill('saved')
  await confirm(page,'Create checkpoint')
  for (const name of ['left','right']) {
    await branch(page,'saved').click()
    await button(page,'Fork').click()
    await page.getByLabel('New name').fill(name)
    await confirm(page,'Fork branch')
    await expect(branch(page,name)).toContainText('31 in')
  }
  const before = await state(page)
  await jump(page,'g1')
  await expect(inspector(page)).toContainText('Owners 4')
  await expect(inspector(page)).toContainText('15 / 16')
  await branch(page,'left').click()
  await button(page,'Append').click()
  await page.getByLabel('Instruction',{exact:true}).fill('private-marker')
  await confirm(page,'Append instruction')
  await expect(branch(page,'left')).not.toContainText('31 in')
  const after = await state(page)
  expect(after.branches.find(b=>b.id==='right')).toEqual(before.branches.find(b=>b.id==='right'))
  expect(after.pages.find(p=>p.key==='g1')).toMatchObject({valid:15, owners:['right','root','saved']})
  expect(after.pages.find(p=>p.key==='g2')).toMatchObject({valid:16, owners:['left']})
  await jump(page,'g2')
  await expect(inspector(page)).toContainText('Copied 15 valid tokens from g1')
  await expect(inspector(page)).toContainText('16 / 16')
  await expect(inspector(page)).toContainText('left')
  await button(page,'Fit page').click()
  await expect(branch(page,'right')).toContainText('31 in')
  await button(page,'Close inspector').click()
  await branch(page,'left').click()
  await page.getByLabel('Generation tokens').fill('4')
  await button(page,'Generate').click()
  await expect(branch(page,'left')).toContainText('4 out')
  await expect(page.getByLabel('Session controls').locator('pre')).toContainText(/Token IDs · (\d+ ){3}\d+/)
  const download = page.waitForEvent('download')
  await button(page,'Download trace').click()
  const trace = readFileSync(await (await download).path(),'utf8')
  expect(trace).not.toMatch(/private-marker|Token IDs|"output"|"text"/)
  expect(trace.trim().split(/\r?\n/).map(line=>JSON.parse(line))).toContainEqual(
    expect.objectContaining({type:'copy',src:'g1',dst:'g2'}))
  await button(page,'More branch actions').click()
  await confirm(page,'Restore checkpoint')
  await confirm(page,'Restore checkpoint')
  await expect(branch(page,'left')).toContainText('31 in')
  for (const name of ['left','root','saved','right']) await release(page,name)
  expect((await state(page)).metrics.occupied).toBe(0)
})

test('spill and restore, inspect the past with the engine locked, catch up after disconnect', async ({page}) => {
  let socket:WebSocketRoute
  let connections = 0
  await page.routeWebSocket('**/api/events', ws => {
    connections++
    socket = ws
    ws.connectToServer()
  })
  await page.goto('/')
  await experiment(page,'Memory pressure')
  await expect(branch(page,'alpha')).toContainText('256 in')
  const current = await state(page)
  expect(current.metrics.transfer_bytes).toBeGreaterThan(0)
  await button(page,'Event log').click()
  await page.getByLabel('Event type').selectOption('transfer_end')
  await page.getByRole('dialog').getByRole('button',{name:/g0 → h0/}).first().click()
  await jump(page,'h0')
  await expect(inspector(page)).toContainText('alpha')
  await expect(inspector(page)).toContainText('RAM')
  await expect(button(page,'Append')).toBeDisabled()
  await expect(page.getByText('Viewing history')).toBeVisible()
  expect((await state(page)).seq).toEqual(current.seq)
  await button(page,'Return to live').click()
  await expect(timeline(page)).toHaveValue(String(current.seq))
  await socket!.close({code:1012, reason:'Reconnect test'})
  const response = await page.request.post('/api/command', {
    data:{run:current.run, command:'test-disconnected-client',action:'release', id:'beta'},
  })
  expect(response.ok()).toBeTruthy()
  await expect.poll(()=>connections).toBeGreaterThan(1)
  await expect(branch(page,'beta')).toHaveCount(0)
  await expect(branch(page,'alpha')).toContainText('256 in')
  await expect(timeline(page)).toHaveValue(String((await state(page)).seq))
})

test('eight tasks share one root, generation pauses, resumes and cancels', async ({page}) => {
  await page.goto('/')
  await experiment(page,'Shared prefix')
  await expect(branch(page,'types')).toBeVisible()
  await sharedTile(page)
  await snapshot(page,'live')
  await jump(page,'g0')
  await expect(inspector(page)).toContainText('Owners 9')
  await branch(page,'tests').click()
  await page.getByLabel('Generation tokens').fill('512')
  await button(page,'Generate').click()
  await button(page,'Pause').click()
  await expect(branch(page,'tests')).toContainText('Paused')
  await button(page,'Resume').click()
  await button(page,'Cancel').click()
  await confirm(page,'Cancel generation')
  await expect(branch(page,'tests')).toHaveCount(0)
  await jump(page,'g0')
  await expect(inspector(page)).toContainText('Owners 8')
})
