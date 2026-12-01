import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';
import tailwindcss from '@tailwindcss/vite';
import path from 'node:path';

// `npm run build` writes the UI to ../runtime/static, which the Python app
// (runtime/main.py) serves at /. `npm run dev` serves it with hot reload on
// :5173 and forwards /api to the agent server on :8000 (`uv run start-server`).
export default defineConfig({
  root: __dirname,
  base: '/',
  plugins: [react(), tailwindcss()],
  server: {
    port: 5173,
    proxy: { '/api': 'http://localhost:8000' },
  },
  build: {
    outDir: path.resolve(__dirname, '../runtime/static'),
    emptyOutDir: true,
  },
  resolve: {
    alias: { '@': path.resolve(__dirname, './src') },
  },
});
