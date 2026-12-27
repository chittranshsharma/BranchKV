import { defineConfig } from '@playwright/test'
import common from './playwright.config'

const remote = process.env.PAGES_TEST_URL
const baseURL = remote || 'http://127.0.0.1:5174/BranchKV/'

export default defineConfig({
  ...common,
  testMatch: 'pages.spec.ts',
  use: { ...common.use, baseURL },
  webServer: remote ? undefined : {
    command: 'npm run preview -- --port 5174 --strictPort --outDir pages-dist --base=/BranchKV/',
    url: baseURL,
  },
})
