import { defineConfig } from "vitest/config"
import react from "@vitejs/plugin-react"

export default defineConfig({
  plugins: [react()],
  worker: { format: 'es' },
  test: { include: ["tests/*.test.ts"] },
  server: {
    strictPort: true,
    proxy: { "/api": {target: "http://127.0.0.1:8765", ws: true} },
  },
  build: { chunkSizeWarningLimit: 1100 },
})
