// Super-resolution pipelines: pure TypeScript Lanczos-3 and optional tiled ONNX.
// The ONNX session is injected by the worker, keeping this module DOM-independent.

import type { UpscaleParams, ValueRange } from './protocol';
import { splitTiles, stitchTiles } from './tiler';
import { unsharpMask } from './dsp';

export interface UpscaleResult {
  data: Uint8ClampedArray;
  width: number;
  height: number;
  usedModel: boolean;
}

export interface ONNXUpscaler {
  scale: number;
  /** Fixed square input size, when the ONNX export requires one. */
  inputSize?: number;
  inputRange: ValueRange;
  outputRange: ValueRange;
  /** Return exactly 3 * (tw * scale) * (th * scale) NCHW float values. */
  infer(tile: Float32Array, tw: number, th: number): Promise<Float32Array>;
}

const LANCZOS_A = 3;
const WEIGHTS_PER_PIXEL = LANCZOS_A * 2 + 1;

function lanczos(x: number): number {
  if (x === 0) return 1;
  if (x <= -LANCZOS_A || x >= LANCZOS_A) return 0;
  const px = Math.PI * x;
  return (LANCZOS_A * Math.sin(px) * Math.sin(px / LANCZOS_A)) / (px * px);
}

function buildWeights(count: number, srcCount: number, scale: number): { idx: Int32Array; wgt: Float32Array } {
  const idx = new Int32Array(count * WEIGHTS_PER_PIXEL);
  const wgt = new Float32Array(count * WEIGHTS_PER_PIXEL);
  for (let destination = 0; destination < count; destination++) {
    const center = (destination + 0.5) / scale - 0.5;
    const left = Math.ceil(center - LANCZOS_A);
    const right = Math.floor(center + LANCZOS_A);
    const base = destination * WEIGHTS_PER_PIXEL;
    let sum = 0;
    let slot = 0;
    for (let source = left; source <= right; source++) {
      const weight = lanczos(center - source);
      idx[base + slot] = Math.min(srcCount - 1, Math.max(0, source));
      wgt[base + slot] = weight;
      sum += weight;
      slot++;
    }
    if (Math.abs(sum) < 1e-8) {
      idx[base] = Math.min(srcCount - 1, Math.max(0, Math.round(center)));
      wgt[base] = 1;
      sum = 1;
    }
    for (let k = 0; k < WEIGHTS_PER_PIXEL; k++) wgt[base + k] /= sum;
  }
  return { idx, wgt };
}

/** High-quality Lanczos-3 resampling without external dependencies. */
export function lanczosUpscale(
  src: Uint8ClampedArray,
  w: number,
  h: number,
  scale: number,
): Uint8ClampedArray {
  const ow = w * scale;
  const oh = h * scale;
  const horizontal = buildWeights(ow, w, scale);
  // Byte intermediate keeps peak memory close to the final RGBA buffer.
  const intermediate = new Uint8ClampedArray(ow * h * 4);
  for (let y = 0; y < h; y++) {
    const row = y * w;
    for (let x = 0; x < ow; x++) {
      const base = x * WEIGHTS_PER_PIXEL;
      let red = 0;
      let green = 0;
      let blue = 0;
      let alpha = 0;
      for (let k = 0; k < WEIGHTS_PER_PIXEL; k++) {
        const weight = horizontal.wgt[base + k];
        if (weight === 0) continue;
        const index = (row + horizontal.idx[base + k]) * 4;
        red += src[index] * weight;
        green += src[index + 1] * weight;
        blue += src[index + 2] * weight;
        alpha += src[index + 3] * weight;
      }
      const out = (y * ow + x) * 4;
      intermediate[out] = red;
      intermediate[out + 1] = green;
      intermediate[out + 2] = blue;
      intermediate[out + 3] = alpha;
    }
  }

  const vertical = buildWeights(oh, h, scale);
  const out = new Uint8ClampedArray(ow * oh * 4);
  for (let y = 0; y < oh; y++) {
    const base = y * WEIGHTS_PER_PIXEL;
    for (let x = 0; x < ow; x++) {
      let red = 0;
      let green = 0;
      let blue = 0;
      let alpha = 0;
      for (let k = 0; k < WEIGHTS_PER_PIXEL; k++) {
        const weight = vertical.wgt[base + k];
        if (weight === 0) continue;
        const index = (vertical.idx[base + k] * ow + x) * 4;
        red += intermediate[index] * weight;
        green += intermediate[index + 1] * weight;
        blue += intermediate[index + 2] * weight;
        alpha += intermediate[index + 3] * weight;
      }
      const dest = (y * ow + x) * 4;
      out[dest] = red;
      out[dest + 1] = green;
      out[dest + 2] = blue;
      out[dest + 3] = alpha;
    }
  }
  return out;
}

/** Bilinear RGBA resize, also used for the original side of a blend. */
export function bilinearResize(
  src: Uint8ClampedArray,
  w: number,
  h: number,
  ow: number,
  oh: number,
): Uint8ClampedArray {
  const out = new Uint8ClampedArray(ow * oh * 4);
  for (let y = 0; y < oh; y++) {
    const sourceY = ((y + 0.5) / oh) * h - 0.5;
    const y0 = Math.min(h - 1, Math.max(0, Math.floor(sourceY)));
    const y1 = Math.min(h - 1, y0 + 1);
    const fy = Math.min(1, Math.max(0, sourceY - y0));
    for (let x = 0; x < ow; x++) {
      const sourceX = ((x + 0.5) / ow) * w - 0.5;
      const x0 = Math.min(w - 1, Math.max(0, Math.floor(sourceX)));
      const x1 = Math.min(w - 1, x0 + 1);
      const fx = Math.min(1, Math.max(0, sourceX - x0));
      const i00 = (y0 * w + x0) * 4;
      const i10 = (y0 * w + x1) * 4;
      const i01 = (y1 * w + x0) * 4;
      const i11 = (y1 * w + x1) * 4;
      const dest = (y * ow + x) * 4;
      for (let channel = 0; channel < 4; channel++) {
        const top = src[i00 + channel] * (1 - fx) + src[i10 + channel] * fx;
        const bottom = src[i01 + channel] * (1 - fx) + src[i11 + channel] * fx;
        out[dest + channel] = top * (1 - fy) + bottom * fy;
      }
    }
  }
  return out;
}

export function blendWithOriginal(
  enhanced: Uint8ClampedArray,
  original: Uint8ClampedArray,
  w: number,
  h: number,
  ow: number,
  oh: number,
  blend: number,
): Uint8ClampedArray {
  const amount = Math.min(1, Math.max(0, blend));
  if (amount >= 1) return enhanced;
  const originalUp = bilinearResize(original, w, h, ow, oh);
  if (amount <= 0) return originalUp;
  const out = new Uint8ClampedArray(ow * oh * 4);
  for (let index = 0; index < out.length; index++) {
    out[index] = enhanced[index] * amount + originalUp[index] * (1 - amount);
  }
  return out;
}

function toCHW(
  src: Uint8ClampedArray,
  w: number,
  h: number,
  rx: number,
  ry: number,
  rw: number,
  rh: number,
  range: ValueRange,
): Float32Array {
  const chw = new Float32Array(3 * rw * rh);
  const scale = range === '0..1' ? 1 / 255 : range === '-1..1' ? 2 / 255 : 1;
  const offset = range === '-1..1' ? -1 : 0;
  for (let y = 0; y < rh; y++) {
    for (let x = 0; x < rw; x++) {
      const source = ((ry + y) * w + rx + x) * 4;
      const dest = y * rw + x;
      chw[dest] = src[source] * scale + offset;
      chw[rw * rh + dest] = src[source + 1] * scale + offset;
      chw[2 * rw * rh + dest] = src[source + 2] * scale + offset;
    }
  }
  return chw;
}

function chwToRGBA(chw: Float32Array, rw: number, rh: number, range: ValueRange): Uint8ClampedArray {
  const out = new Uint8ClampedArray(rw * rh * 4);
  const scale = range === '0..255' ? 1 : range === '-1..1' ? 127.5 : 255;
  const offset = range === '-1..1' ? 127.5 : 0;
  const plane = rw * rh;
  for (let index = 0; index < plane; index++) {
    out[index * 4] = chw[index] * scale + offset;
    out[index * 4 + 1] = chw[plane + index] * scale + offset;
    out[index * 4 + 2] = chw[2 * plane + index] * scale + offset;
    out[index * 4 + 3] = 255;
  }
  return out;
}

function hasTransparency(src: Uint8ClampedArray): boolean {
  for (let index = 3; index < src.length; index += 4) if (src[index] < 255) return true;
  return false;
}

function preserveAlpha(
  target: Uint8ClampedArray,
  source: Uint8ClampedArray,
  w: number,
  h: number,
  ow: number,
  oh: number,
): void {
  if (!hasTransparency(source)) return;
  const alpha = bilinearResize(source, w, h, ow, oh);
  for (let index = 0; index < ow * oh; index++) target[index * 4 + 3] = alpha[index * 4 + 3];
}

/** Neural upscale using overlapping input tiles and feathered output stitching. */
export async function onnxUpscale(
  src: Uint8ClampedArray,
  w: number,
  h: number,
  model: ONNXUpscaler,
  p: UpscaleParams,
  onProgress?: (done: number, total: number, stage: string) => void,
  cancel?: { cancelled: boolean },
): Promise<Uint8ClampedArray> {
  const scale = model.scale;
  const ow = w * scale;
  const oh = h * scale;
  // Fixed-shape exports should receive their native tile size whenever the
  // caller did not request a smaller one. This avoids upscaling a fixed model's
  // output a second time just to satisfy the requested output dimensions.
  const tileSize = Math.min(p.tileSize, model.inputSize ?? p.tileSize);
  const outputTile = tileSize * scale;
  const outputOverlap = p.overlap * scale;
  const inputTiles = splitTiles(w, h, tileSize, p.overlap);
  const out = new Uint8ClampedArray(ow * oh * 4);

  await stitchTiles(out, {
    outW: ow,
    outH: oh,
    tile: outputTile,
    overlap: outputOverlap,
    cancel,
    renderTile: async (rect, destination) => {
      if (cancel?.cancelled) throw new DOMException('Cancelled', 'AbortError');
      const rx = rect.x / scale;
      const ry = rect.y / scale;
      const rw = rect.w / scale;
      const rh = rect.h / scale;
      if (![rx, ry, rw, rh].every((value) => Number.isInteger(value))) {
        throw new Error('Tile boundaries could not be mapped to the source image');
      }
      const chw = toCHW(src, w, h, rx, ry, rw, rh, model.inputRange);
      const result = await model.infer(chw, rw, rh);
      if (cancel?.cancelled) throw new DOMException('Cancelled', 'AbortError');
      const expected = 3 * rw * scale * rh * scale;
      if (result.length !== expected) {
        throw new Error(`Model returned ${result.length} values; expected ${expected} for this tile`);
      }
      const rgba = chwToRGBA(result, rw * scale, rh * scale, model.outputRange);
      destination.set(rgba);
    },
    onTile: (done, total) => onProgress?.(done, total, `Tile ${done}/${total}`),
  });
  preserveAlpha(out, src, w, h, ow, oh);
  if (inputTiles.length === 0) throw new Error('No tiles were generated');
  onProgress?.(inputTiles.length, inputTiles.length, 'Stitching complete');
  return out;
}

/** Dispatch to neural upscaling when available, otherwise Lanczos-3. */
export async function runUpscale(
  src: Uint8ClampedArray,
  w: number,
  h: number,
  p: UpscaleParams,
  model: ONNXUpscaler | null,
  onProgress?: (done: number, total: number, stage: string) => void,
  cancel?: { cancelled: boolean },
): Promise<UpscaleResult> {
  if (cancel?.cancelled) throw new DOMException('Cancelled', 'AbortError');
  const scale = p.scale;
  const ow = w * scale;
  const oh = h * scale;

  // A zero blend is exactly the resampled input; do not run a model for it.
  if (p.blend <= 0) {
    onProgress?.(1, 1, 'Original resampled');
    return { data: bilinearResize(src, w, h, ow, oh), width: ow, height: oh, usedModel: false };
  }

  let enhanced: Uint8ClampedArray;
  let usedModel = false;
  if (model && p.useModel && model.scale === scale) {
    enhanced = await onnxUpscale(src, w, h, model, p, onProgress, cancel);
    usedModel = true;
  } else {
    onProgress?.(0, 1, `Lanczos ${scale}x…`);
    enhanced = lanczosUpscale(src, w, h, scale);
    onProgress?.(1, 1, `Lanczos ${scale}x complete`);
  }
  if (cancel?.cancelled) throw new DOMException('Cancelled', 'AbortError');
  if (p.postSharpen > 0) enhanced = unsharpMask(enhanced, ow, oh, p.postSharpen * 1.5, 2, 8);
  const data = blendWithOriginal(enhanced, src, w, h, ow, oh, p.blend);
  return { data, width: ow, height: oh, usedModel };
}
