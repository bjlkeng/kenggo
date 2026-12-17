import {defineConfig} from 'vite'

export default defineConfig({
  build: {
    outDir: '../dist/play',
    emptyOutDir: true,
    license: {fileName: 'licenses.txt'},
  },
})
