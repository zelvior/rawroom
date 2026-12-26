// Background removal: segmentation model -> resized mask -> smooth RGBA matte.
// The model is injected by the worker so this module remains DOM-independent.

import type { BgRemoveParams } from './protocol';
import { separableBlur } from './dsp';

export interface BgRemoveResult {
  data: Uint8ClampedArray;
  width: number;
  height: number;
  usedModel: boolean;
}

export interface SegmentationModel {
  inputSize: number;
  infer(
    src: Uint8ClampedArray,
    w: number,
    h: number,
  ): Promise<{ mask: Float32Array; maskW: number; maskH: number }>;
}

function resizeMask(mask: Float32Array, mw: number, mh: number, w: number, h: number): Float32Array {
  const out = new Float32Array(w * h);
  for (let y = 0; y < h; y++) {
    const sourceY = ((y + 0.5) / h) * mh - 0.5;
    const y0 = Math.min(mh - 1, Math.max(0, Math.floor(sourceY)));
    const y1 = Math.min(mh - 1, y0 + 1);
    const fy = Math.min(1, Math.max(0, sourceY - y0));
    for (let x = 0; x < w; x++) {
      const sourceX = ((x + 0.5) / w) * mw - 0.5;
      const x0 = Math.min(mw - 1, Math.max(0, Math.floor(sourceX)));
      const x1 = Math.min(mw - 1, x0 + 1);
      const fx = Math.min(1, Math.max(0, sourceX - x0));
      const v00 = mask[y0 * mw + x0];
      const v10 = mask[y0 * mw + x1];
      const v01 = mask[y1 * mw + x0];
      const v11 = mask[y1 * mw + x1];
      const top = v00 * (1 - fx) + v10 * fx;
      const bottom = v01 * (1 - fx) + v11 * fx;
      out[y * w + x] = top * (1 - fy) + bottom * fy;
    }
  }
  return out;
}

function clamp01(value: number): number {
  return value < 0 ? 0 : value > 1 ? 1 : value;
}

/** Build a feathered alpha matte and optionally mix it with the original alpha. */
export function applyMatte(
  src: Uint8ClampedArray,
  w: number,
  h: number,
  mask: Float32Array,
  maskW: number,
  maskH: number,
  feather: number,
  choke: number,
  strength = 1,
): Uint8ClampedArray {
  let alpha = resizeMask(mask, maskW, maskH, w, h);
  if (choke !== 0) {
    for (let index = 0; index < alpha.length; index++) alpha[index] = clamp01(alpha[index] + choke);
  }

  if (feather > 0) {
    const radius = Math.max(1, Math.round(feather * Math.max(6, Math.min(w, h) / 40)));
    // Reuse the separable blur with alpha packed into RGB channels.
    const packed = new Uint8ClampedArray(w * h * 4);
    for (let index = 0; index < alpha.length; index++) {
      const value = Math.round(alpha[index] * 255);
      packed[index * 4] = value;
      packed[index * 4 + 1] = value;
      packed[index * 4 + 2] = value;
      packed[index * 4 + 3] = 255;
    }
    const blurred = separableBlur(packed, w, h, radius);
    for (let index = 0; index < alpha.length; index++) alpha[index] = clamp01(blurred[index * 4] / 255);
  }

  const amount = clamp01(strength);
  const out = new Uint8ClampedArray(w * h * 4);
  for (let index = 0; index < w * h; index++) {
    const source = index * 4;
    const matteAlpha = alpha[index];
    const originalAlpha = src[source + 3] / 255;
    out[source] = src[source];
    out[source + 1] = src[source + 1];
    out[source + 2] = src[source + 2];
    out[source + 3] = Math.round((matteAlpha * amount + originalAlpha * (1 - amount)) * 255);
  }
  return out;
}

export async function runBgRemove(
  src: Uint8ClampedArray,
  w: number,
  h: number,
  p: BgRemoveParams,
  model: SegmentationModel | null,
  onProgress?: (stage: string) => void,
  cancel?: { cancelled: boolean },
): Promise<BgRemoveResult> {
  if (p.strength <= 0) {
    return { data: new Uint8ClampedArray(src), width: w, height: h, usedModel: false };
  }
  if (!model) {
    throw new Error('Background removal needs a cached segmentation model. Download one in Model Manager.');
  }
  if (cancel?.cancelled) throw new DOMException('Cancelled', 'AbortError');
  onProgress?.('Segmenting…');
  const { mask, maskW, maskH } = await model.infer(src, w, h);
  if (cancel?.cancelled) throw new DOMException('Cancelled', 'AbortError');
  onProgress?.('Compositing matte…');
  const data = applyMatte(src, w, h, mask, maskW, maskH, p.feather, p.choke, p.strength);
  if (cancel?.cancelled) throw new DOMException('Cancelled', 'AbortError');
  return { data, width: w, height: h, usedModel: true };
}
