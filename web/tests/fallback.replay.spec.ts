import { test, expect } from '@playwright/test'
import {button, inspector} from './inspector'

test.use({launchOptions:{args:['--disable-webgl']}, contextOptions: {reducedMotion:'reduce'}})
test('keyboard access to fallback, page table and graph', async ({page}) => {
  await page.goto('/?trace=1')
  await expect(page.getByLabel('2D memory map')).toBeVisible()
  await expect(page.locator('canvas[data-slots]')).toHaveCount(0)
  await button(page,'Inspect g0').press('Enter')
  await expect(inspector(page)).toContainText('Owners 5')
  await page.keyboard.press('Escape')
  await button(page,'Page table').press('Enter')
  await button(page,'Inspect g1').press('Enter')
  await expect(inspector(page)).toContainText('Page g1')
  await page.keyboard.press('Escape')
  await button(page,'Next pages').press('Enter')
  await expect(button(page,'Inspect g40')).toBeVisible()
  await button(page,'Branch graph').press('Enter')
  await expect(page.getByRole('region',{name:'Branch graph'})).toContainText('tests')
  await page.keyboard.press('/')
  await expect(page.getByLabel('Jump to page')).toBeFocused()
})
