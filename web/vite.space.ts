import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

export default defineConfig({
  plugins:[react()],
  define:{'process.env.NODE_ENV':JSON.stringify('production')},
  build:{
    lib:{entry:'src/SpaceView.tsx',name:'BranchKV',formats:['iife'],fileName:()=> 'viewer.js'},
    outDir:'dist/space',
    minify:'oxc',
  },
})
