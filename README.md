# RawRoom

RawRoom is a local-first image enhancement and restoration studio. Decoding, DSP, Lanczos/ONNX upscaling, ROI inpainting, selective face restoration, presets, export, and batch processing run in the browser. There is no application backend and image pixels are not uploaded by the app.

## Run locally

```bash
npm install
npm run dev
```

Open the URL printed by Vite (normally `http://localhost:5173`). The development server listens on all interfaces for preview environments.

## Production build

```bash
npm run typecheck
npm run test:engine
npm run build
npm run preview
```

The preview server normally listens on `http://localhost:4173`. The build runs strict TypeScript checking, copies the ONNX Runtime Web assets, and emits the application and worker bundles.

## Processing and operation stack

- **DSP:** bilateral denoise, JPEG deblocking, unsharp mask, and auto levels.
- **Upscale:** ordered 2x or 4x Lanczos-3 resampling with post-sharpen, tiling, and optional cached ONNX inference.
- **Object removal:** add/erase brush masks, hardness/feather, clear/invert, tight ROI cropping with context, and optional LaMa-compatible ONNX. The built-in multi-scale diffusion fallback needs no download.
- **Face restoration:** optional local face detection or manual rectangular ROIs, independent face enable/strength controls, global strength, and elliptical feathered blend-back. Conservative local DSP works without a restoration model.
- **Background removal:** optional cached ONNX segmentation with matte strength, feather, and choke/expand controls.
- **Non-destructive stack:** operations run in order with visibility, reordering, removal, per-step blend, parameter editing, undo/redo, JSON presets, and bounded LRU intermediate snapshots. Brush masks and face ROIs are image-specific and are excluded from saved presets.
- **RawRoom photo presets:** Portrait finish, Landscape detail, Object cleanup, and Scan cleanup are reusable operation stacks. The landing-page cards apply them directly; masks and face ROIs start empty and remain image-specific.
- **Export:** PNG, WebP, JPEG, and browser-supported AVIF with actual encoded-size readout. Canvas export strips EXIF and other metadata.
- **Batch:** files are decoded and processed strictly sequentially with per-file queued/processing/done/failed/cancelled states, cancellation, a configurable filename suffix, and a dependency-free ZIP export.

DSP, Lanczos, diffusion inpainting, local face restoration, presets, and ZIP export work out of the box with zero model downloads. ONNX Runtime Web uses WebGPU when available and WASM otherwise. Model downloads and local ONNX imports are explicit user actions; processing never auto-downloads a model.

## Keyboard and viewport controls

- `B`: brush mode
- `[` / `]`: decrease/increase brush size
- Hold `Space`: pan
- `\`: toggle original/processed view
- `Ctrl+Z` / `Cmd+Z`: undo
- `Ctrl+Shift+Z` / `Cmd+Shift+Z`: redo
- Mouse wheel: zoom; drag the divider to compare before/after
- Drag in face mode to create a manual face ROI

The layout adapts to narrow screens, short landscape viewports, and different aspect ratios. Controls retain keyboard focus states, and reduced-motion preferences disable transitions.

## Model configuration

`src/engine/models.config.ts` defines six on-demand model slots: 4x and 2x upscaling, segmentation, LaMa inpainting, YuNet face detection, and GFPGAN face restoration. Downloads use CORS-enabled GitHub asset URLs and are verified against SHA-256 digests before entering IndexedDB. No weights are committed or fetched automatically. The Model Manager also supports an explicit local `.onnx` import for a compatible custom export.

The asset sizes, tensor contracts, checksums, and upstream notices are collected in `public/models/README.md` and `public/models/LICENSES.md`. Use the NCHW input/output conventions documented in `src/engine/models.config.ts` when replacing an export.

An invalid or incompatible cached model falls back to the corresponding local algorithm where one exists. Background removal reports when a segmentation model is required. WebP and AVIF encoding depend on browser support; RawRoom reports unsupported encoders instead of writing a file with the wrong type.

## Optional Local Companion

Browser Local is the default. `Local Companion (127.0.0.1:port)` is strictly opt-in. Enabling it does not probe or send an image; use **Probe /health** and **Process with companion** explicitly. Only loopback HTTP endpoints are accepted. Batch processing remains in Browser Local.

The companion contract is:

```http
GET /health
```

```http
POST /process
Content-Type: application/json
```

```json
{
  "source": {
    "width": 640,
    "height": 480,
    "dataBase64": "..."
  },
  "pipelineJson": "[{\"kind\":\"unsharp\",\"enabled\":true}]"
}
```

The response contains `width`, `height`, `dataBase64`, `backend`, `durationMs`, and `usedModel`. For an inpaint operation, the companion receives `mask.dataBase64` instead of a typed-array JSON object. No request is made until the user explicitly enables companion mode and requests processing.

## Memory safety

The app uses input/output pixel caps, ROI crops and tiles for inpainting, sequential batch decoding, bounded snapshot caches, and explicit cleanup of ONNX tensors and temporary canvas/`ImageData` buffers. Large brush overlays use a capped display canvas while retaining the source-resolution mask needed by the worker.
