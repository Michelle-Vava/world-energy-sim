import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

export default defineConfig({
  plugins: [react()],
  // Serve what `python -m energysim.export` writes, so /energy.json is always the latest export.
  publicDir: '../data/web',
});
