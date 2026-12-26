// Copies the ONNX Runtime Web WebAssembly + worker assets out of node_modules
// into /public/ort-wasm so they can be served statically (and cached by the
// browser) at runtime. This keeps the app local-first: after the first build
// the wasm files are served from the same origin as the app — no CDN required.
import { readdir, mkdir, copyFile } from 'node:fs/promises';
import { existsSync } from 'node:fs';
import { join, dirname } from 'node:path';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);

function resolveOrtDist() {
  try {
    // The package does not export ./package.json in current releases. Its
    // resolved entry point is already inside dist/.
    return dirname(require.resolve('onnxruntime-web'));
  } catch {
    return null;
  }
}

async function collectFiles(dir, out) {
  const entries = await readdir(dir, { withFileTypes: true });
  for (const entry of entries) {
    const full = join(dir, entry.name);
    if (entry.isDirectory()) {
      await collectFiles(full, out);
    } else if (entry.name.startsWith('ort-wasm-') && /\.(wasm|mjs|js)$/.test(entry.name)) {
      out.push(full);
    }
  }
}

async function main() {
  const dist = resolveOrtDist();
  if (!dist || !existsSync(dist)) {
    console.warn(
      '[copy-ort-assets] onnxruntime-web not found in node_modules; skipping wasm copy.\n' +
        '                       Run `npm install` first. The DSP + Lanczos pipelines still work without it.',
    );
    return;
  }
  const files = [];
  await collectFiles(dist, files);
  const dest = join(process.cwd(), 'public', 'ort-wasm');
  await mkdir(dest, { recursive: true });
  for (const file of files) {
    const name = file.split(/[\\/]/).pop();
    await copyFile(file, join(dest, name));
  }
  console.log(`[copy-ort-assets] copied ${files.length} ONNX runtime assets -> public/ort-wasm`);
}

main().catch((err) => {
  console.error('[copy-ort-assets] failed:', err);
  process.exitCode = 1;
});
