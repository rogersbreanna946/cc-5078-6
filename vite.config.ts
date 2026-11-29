import { defineConfig } from 'vite';

export default defineConfig({
  root: '.',
  build: { outDir: 'dist', target: 'es2022' },
  server: { port: 5173, host: '0.0.0.0' },
  test: { environment: 'node', include: ['tests/**/*.test.ts'] },
} as never);
