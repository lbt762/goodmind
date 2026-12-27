import { defineConfig } from 'vite'

export default defineConfig({
  esbuild: { jsx: 'automatic' },
  // Markdown's entity decoder offers a Worker build that doesn't use document.
  resolve: { conditions: ['worker', 'module', 'browser', 'development|production'] },
  server: {
    proxy: {
      '/api': { target: 'http://127.0.0.1:8765', changeOrigin: true },
    },
  },
})
