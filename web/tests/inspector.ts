import { expect, type Page } from '@playwright/test'
import { PNG } from 'pngjs'

export const button = (page: Page, name: string) => page.getByRole('button', {name, exact: true})
export const timeline = (page: Page) => page.getByRole('slider', {name:'Event timeline'})
export const inspector = (page: Page) => page.getByLabel('Page inspector')
export const branch = (page: Page, id: string) =>
  page.getByLabel('Session tree').getByRole('button', {name: new RegExp('^' + id + '\\b')})

export async function jump(page: Page, key: string) {
  const input = page.getByLabel('Jump to page')
  await input.fill(key)
  await input.press('Enter')
  await expect(inspector(page).getByRole('heading', {name:'Page ' + key, exact:true})).toBeVisible()
}

// Look in the WebGL backing store, so DOM labels can't pass the nonblank check.
// Use a point surrounded by shared cyan faces to exercise real hit testing.
export async function sharedTile(page: Page) {
  const canvas = page.locator('canvas[data-slots]')
  await expect(canvas).toBeVisible()
  let point = {x:0, y:0}
  await expect.poll(async () => {
    const url = await canvas.evaluate((c: HTMLCanvasElement) => c.toDataURL())
    const {width, height, data} = PNG.sync.read(Buffer.from(url.split(',')[1], 'base64'))
    const cyan = (i:number) => data[i+1] > 150 && data[i+2] > 165 && data[i+1]-data[i] > 55
    let longest = 0
    let points = 0
    for (let y=2; y<height-2; y++) {
      let run = 0
      for (let x=2; x<width-2; x++) {
        const i = 4 * (y * width + x)
        if (cyan(i) && cyan(i-4) && cyan(i+4) && cyan(i-4*width) && cyan(i+4*width)) {
          points++
          run++
          if (run>longest) {
            longest = run
            point = {x:x-Math.floor(run/2),y}
          }
        } else run = 0
      }
    }
    return points
  }, {message:'Expected shared tiles drawn by WebGL'}).toBeGreaterThan(50)
  return point
}

export async function snapshot(page: Page, name: string) {
  await page.evaluate(() => document.fonts.ready)
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBeTruthy()
  if (process.env.BRANCHKV_CAPTURE)
    await page.screenshot({path:'../artifacts/ui/' + name + '.png', animations:'disabled'})
}
