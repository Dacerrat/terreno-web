import { defineConfig } from 'vite';

export default defineConfig({
  // Relative base so the build works both locally and under a GitHub Pages subpath.
  base: './',
  build: {
    target: 'esnext',
  },
});
