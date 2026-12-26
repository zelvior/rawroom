import { defineConfig } from 'vite';

// RawRoom build configuration.
// - Workers are emitted as ES modules so we can `import` the ONNX runtime inside them.
// - onnxruntime-web is excluded from dep pre-bundling because it ships its own wasm/worker
//   assets that we copy verbatim into /public/ort-wasm (see scripts/copy-ort-assets.mjs).
export default defineConfig({
  base: './',
  worker: {
    format: 'es',
  },
  optimizeDeps: {
    exclude: ['onnxruntime-web'],
  },
  build: {
    target: 'es2022',
    sourcemap: false,
    chunkSizeWarningLimit: 4096,
  },
  server: {
    port: 5173,
    host: true,
    // Arena previews are reached through a generated sandbox hostname.
    allowedHosts: true,
  },
  preview: {
    port: 4173,
    host: true,
    allowedHosts: true,
  },
});
