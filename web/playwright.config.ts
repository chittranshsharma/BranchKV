import { defineConfig } from '@playwright/test'

const baseURL = 'http://127.0.0.1:5173'

export default defineConfig({
  testDir: './tests',
  testMatch: '*.spec.ts',
  workers: 1,
  timeout: 60_000,
  expect: { timeout: 10_000 },
  use: {
    baseURL,
    viewport: {width: 1440, height: 900},
    channel: process.env.BRANCHKV_GPU ? 'chromium' : undefined,
    screenshot: 'only-on-failure',
  },
  webServer: {
    command: 'npm run preview -- --port 5173 --strictPort',
    url: baseURL,
  },
})
