// ROI-based object removal.
//
// A brush mask is converted to a tight region of interest with context. The
// optional ONNX model and the built-in multi-scale diffusion fallback both run
// on that crop, never on the full image. Large ROIs are split into tiles.

import { separableBlur } from './dsp';
import { bilinearResize } from './upscale';
import { splitTiles, stitchTiles } from './tiler';

export interface MaskData {
  width: number;
  height: number;
  /** 0 = keep, 255 = inpaint. */
  data: Uint8Array;
}

export interface InpaintParams {
  mask: MaskData;
  /** Context around the mask bounds, in source pixels. */
  context: number;
  /** Soft edge width, 0..1. */
  feather: number;
  /** Mix the inpainted result with the source, 0..1. */
  strength: number;
  modelId: string | null;
}

export interface InpaintModel {
  inputSize?: number;
  infer(
    source: Uint8ClampedArray,
    mask: Uint8Array,
    width: number,
    height: number,
  ): Promise<Uint8ClampedArray>;
}

export interface InpaintResult {
  data: Uint8ClampedArray;
  width: number;
  height: number;
  usedModel: boolean;
  roi: { x: number; y: number; width: number; height: number } | null;
}

export interface InpaintCancel {
  cancelled: boolean;
}

export function emptyMask(width = 1, height = 1): MaskData {
  const safeWidth = Number.isFinite(width) ? Math.max(1, Math.floor(width)) : 1;
  const safeHeight = Number.isFinite(height) ? Math.max(1, Math.floor(height)) : 1;
  return { width: safeWidth, height: safeHeight, data: new Uint8Array(safeWidth * safeHeight) };
}

function checkCancelled(cancel?: InpaintCancel): void {
  if (cancel?.cancelled) throw new DOMException('Cancelled', 'AbortError');
}

function clamp(value: number, min: number, max: number): number {
  return value < min ? min : value > max ? max : value;
}

/** Resize a single-channel mask with bilinear interpolation. */
export function resizeMask(mask: MaskData, width: number, height: number): Uint8Array {
  if (mask.width === width && mask.height === height) return new Uint8Array(mask.data);
  const output = new Uint8Array(width * height);
  for (let y = 0; y < height; y++) {
    const sy = clamp(((y + 0.5) / height) * mask.height - 0.5, 0, mask.height - 1);
    const y0 = Math.floor(sy);
    const y1 = Math.min(mask.height - 1, y0 + 1);
    const fy = sy - y0;
    for (let x = 0; x < width; x++) {
      const sx = clamp(((x + 0.5) / width) * mask.width - 0.5, 0, mask.width - 1);
      const x0 = Math.floor(sx);
      const x1 = Math.min(mask.width - 1, x0 + 1);
      const fx = sx - x0;
      const v00 = mask.data[y0 * mask.width + x0];
      const v10 = mask.data[y0 * mask.width + x1];
      const v01 = mask.data[y1 * mask.width + x0];
      const v11 = mask.data[y1 * mask.width + x1];
      const top = v00 * (1 - fx) + v10 * fx;
      const bottom = v01 * (1 - fx) + v11 * fx;
      output[y * width + x] = Math.round(top * (1 - fy) + bottom * fy);
    }
  }
  return output;
}

export function maskBounds(mask: MaskData): { x: number; y: number; width: number; height: number } | null {
  let minX = mask.width;
  let minY = mask.height;
  let maxX = -1;
  let maxY = -1;
  for (let y = 0; y < mask.height; y++) {
    for (let x = 0; x < mask.width; x++) {
      if (mask.data[y * mask.width + x] === 0) continue;
      if (x < minX) minX = x;
      if (x > maxX) maxX = x;
      if (y < minY) minY = y;
      if (y > maxY) maxY = y;
    }
  }
  if (maxX < 0 || maxY < 0) return null;
  return { x: minX, y: minY, width: maxX - minX + 1, height: maxY - minY + 1 };
}

export function cropRGBA(
  source: Uint8ClampedArray,
  sourceWidth: number,
  sourceHeight: number,
  x: number,
  y: number,
  width: number,
  height: number,
): Uint8ClampedArray {
  const output = new Uint8ClampedArray(width * height * 4);
  for (let row = 0; row < height; row++) {
    const sourceStart = ((y + row) * sourceWidth + x) * 4;
    output.set(source.subarray(sourceStart, sourceStart + width * 4), row * width * 4);
  }
  return output;
}

function cropMask(mask: Uint8Array, maskWidth: number, x: number, y: number, width: number, height: number): Uint8Array {
  const output = new Uint8Array(width * height);
  for (let row = 0; row < height; row++) {
    output.set(mask.subarray((y + row) * maskWidth + x, (y + row) * maskWidth + x + width), row * width);
  }
  return output;
}

function averageKnownColor(source: Uint8ClampedArray, mask: Uint8Array): [number, number, number, number] {
  let red = 0;
  let green = 0;
  let blue = 0;
  let alpha = 0;
  let count = 0;
  for (let index = 0; index < mask.length; index++) {
    if (mask[index] !== 0) continue;
    const pixel = index * 4;
    red += source[pixel];
    green += source[pixel + 1];
    blue += source[pixel + 2];
    alpha += source[pixel + 3];
    count++;
  }
  if (count === 0) return [127, 127, 127, 255];
  return [red / count, green / count, blue / count, alpha / count];
}

/**
 * Deterministic Laplace/Telea-style diffusion. Known pixels are fixed; unknown
 * pixels are repeatedly filled from their neighbourhood. The multi-scale
 * wrapper supplies a coarse structural fill before finer detail passes.
 */
function diffuse(
  source: Uint8ClampedArray,
  mask: Uint8Array,
  width: number,
  height: number,
  iterations: number,
): Uint8ClampedArray {
  const average = averageKnownColor(source, mask);
  let current = new Uint8ClampedArray(source);
  for (let index = 0; index < mask.length; index++) {
    if (mask[index] === 0) continue;
    const pixel = index * 4;
    current[pixel] = average[0];
    current[pixel + 1] = average[1];
    current[pixel + 2] = average[2];
    current[pixel + 3] = average[3];
  }

  const next = new Uint8ClampedArray(current.length);
  for (let iteration = 0; iteration < iterations; iteration++) {
    next.set(current);
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        const index = y * width + x;
        if (mask[index] === 0) continue;
        let red = 0;
        let green = 0;
        let blue = 0;
        let alpha = 0;
        let count = 0;
        for (let dy = -1; dy <= 1; dy++) {
          const yy = y + dy;
          if (yy < 0 || yy >= height) continue;
          for (let dx = -1; dx <= 1; dx++) {
            if (dx === 0 && dy === 0) continue;
            const xx = x + dx;
            if (xx < 0 || xx >= width) continue;
            const neighbor = (yy * width + xx) * 4;
            red += current[neighbor];
            green += current[neighbor + 1];
            blue += current[neighbor + 2];
            alpha += current[neighbor + 3];
            count++;
          }
        }
        const pixel = index * 4;
        next[pixel] = red / count;
        next[pixel + 1] = green / count;
        next[pixel + 2] = blue / count;
        next[pixel + 3] = alpha / count;
      }
    }
    const swap = current;
    current = next;
    next.set(swap);
  }
  return current;
}

/** Multi-scale diffusion used when no inpainting model is available. */
export function diffusionInpaint(
  source: Uint8ClampedArray,
  mask: Uint8Array,
  width: number,
  height: number,
): Uint8ClampedArray {
  const levels: Array<{ source: Uint8ClampedArray; mask: Uint8Array; width: number; height: number }> = [];
  let currentSource = source;
  let currentMask = mask;
  let currentWidth = width;
  let currentHeight = height;

  while (Math.max(currentWidth, currentHeight) > 32 && levels.length < 6) {
    levels.push({ source: currentSource, mask: currentMask, width: currentWidth, height: currentHeight });
    const nextWidth = Math.max(1, Math.floor(currentWidth / 2));
    const nextHeight = Math.max(1, Math.floor(currentHeight / 2));
    currentSource = bilinearResize(currentSource, currentWidth, currentHeight, nextWidth, nextHeight);
    currentMask = resizeMask({ width: currentWidth, height: currentHeight, data: currentMask }, nextWidth, nextHeight);
    currentWidth = nextWidth;
    currentHeight = nextHeight;
  }

  let filled = diffuse(currentSource, currentMask, currentWidth, currentHeight, 24);
  for (let index = levels.length - 1; index >= 0; index--) {
    const level = levels[index];
    filled = bilinearResize(filled, currentWidth, currentHeight, level.width, level.height);
    filled = diffuse(filled, level.mask, level.width, level.height, 10);
    currentWidth = level.width;
    currentHeight = level.height;
  }
  return filled;
}

function featherMask(mask: Uint8Array, width: number, height: number, feather: number): Uint8Array {
  if (feather <= 0) return new Uint8Array(mask);
  const radius = Math.max(1, Math.round(feather * Math.max(4, Math.min(width, height) / 12)));
  const packed = new Uint8ClampedArray(width * height * 4);
  for (let index = 0; index < mask.length; index++) {
    const value = mask[index];
    packed[index * 4] = value;
    packed[index * 4 + 1] = value;
    packed[index * 4 + 2] = value;
    packed[index * 4 + 3] = 255;
  }
  const blurred = separableBlur(packed, width, height, radius);
  const output = new Uint8Array(mask.length);
  for (let index = 0; index < mask.length; index++) output[index] = blurred[index * 4];
  return output;
}

async function inpaintCrop(
  source: Uint8ClampedArray,
  mask: Uint8Array,
  width: number,
  height: number,
  model: InpaintModel | null,
  cancel?: InpaintCancel,
): Promise<{ data: Uint8ClampedArray; usedModel: boolean }> {
  checkCancelled(cancel);
  if (model) {
    try {
      const result = await model.infer(source, mask, width, height);
      checkCancelled(cancel);
      if (result.length !== source.length) throw new Error('Inpainting model returned an invalid buffer size');
      return { data: result, usedModel: true };
    } catch (error) {
      checkCancelled(cancel);
      // Model incompatibility or device loss falls back to the local algorithm;
      // the UI reports the stage change rather than hiding the fallback.
      if (!(error instanceof Error)) throw error;
    }
  }
  return { data: diffusionInpaint(source, mask, width, height), usedModel: false };
}

/**
 * Run inpainting only inside the mask ROI. The returned pixels outside the ROI
 * are exactly the source pixels; the mask edge is feathered during blend-back.
 */
export async function runInpaint(
  source: Uint8ClampedArray,
  width: number,
  height: number,
  params: InpaintParams,
  model: InpaintModel | null,
  onProgress?: (stage: string, done?: number, total?: number) => void,
  cancel?: InpaintCancel,
): Promise<InpaintResult> {
  if (source.length !== width * height * 4) throw new Error('Inpaint source buffer has an invalid length');
  const fullMask = resizeMask(params.mask, width, height);
  const bounds = maskBounds({ width, height, data: fullMask });
  if (!bounds || params.strength <= 0) {
    return { data: new Uint8ClampedArray(source), width, height, usedModel: false, roi: null };
  }

  const context = Math.max(0, Math.min(256, Math.round(params.context)));
  const roiX = Math.max(0, bounds.x - context);
  const roiY = Math.max(0, bounds.y - context);
  const roiRight = Math.min(width, bounds.x + bounds.width + context);
  const roiBottom = Math.min(height, bounds.y + bounds.height + context);
  const roiWidth = roiRight - roiX;
  const roiHeight = roiBottom - roiY;
  const roi: { x: number; y: number; width: number; height: number } = {
    x: roiX,
    y: roiY,
    width: roiWidth,
    height: roiHeight,
  };
  const roiSource = cropRGBA(source, width, height, roiX, roiY, roiWidth, roiHeight);
  const roiMask = cropMask(fullMask, width, roiX, roiY, roiWidth, roiHeight);
  const maxRoiPixels = 1_500_000;
  let roiResult: Uint8ClampedArray;
  let usedModel = false;

  if (roiWidth * roiHeight <= maxRoiPixels) {
    onProgress?.('Inpainting ROI…');
    const result = await inpaintCrop(roiSource, roiMask, roiWidth, roiHeight, model, cancel);
    roiResult = result.data;
    usedModel = result.usedModel;
  } else {
    const tileSize = 512;
    const overlap = 32;
    const output = new Uint8ClampedArray(roiWidth * roiHeight * 4);
    const tiles = splitTiles(roiWidth, roiHeight, tileSize, overlap);
    onProgress?.(`Inpainting ${tiles.length} ROI tiles…`);
    await stitchTiles(output, {
      outW: roiWidth,
      outH: roiHeight,
      tile: tileSize,
      overlap,
      cancel,
      renderTile: async (rect, destination) => {
        const tileSource = cropRGBA(roiSource, roiWidth, roiHeight, rect.x, rect.y, rect.w, rect.h);
        const tileMask = cropMask(roiMask, roiWidth, rect.x, rect.y, rect.w, rect.h);
        const result = await inpaintCrop(tileSource, tileMask, rect.w, rect.h, model, cancel);
        usedModel = usedModel || result.usedModel;
        destination.set(result.data);
      },
      onTile: (done, total) => onProgress?.(`ROI tile ${done}/${total}`, done, total),
    });
    roiResult = output;
  }

  checkCancelled(cancel);
  const softMask = featherMask(roiMask, roiWidth, roiHeight, params.feather);
  const output = new Uint8ClampedArray(source);
  const strength = clamp(params.strength, 0, 1);
  for (let y = 0; y < roiHeight; y++) {
    for (let x = 0; x < roiWidth; x++) {
      const roiIndex = y * roiWidth + x;
      const alpha = (softMask[roiIndex] / 255) * strength;
      if (alpha <= 0) continue;
      const sourceIndex = ((roiY + y) * width + roiX + x) * 4;
      const resultIndex = roiIndex * 4;
      for (let channel = 0; channel < 4; channel++) {
        output[sourceIndex + channel] =
          source[sourceIndex + channel] * (1 - alpha) + roiResult[resultIndex + channel] * alpha;
      }
    }
  }
  onProgress?.('Blending ROI…');
  return { data: output, width, height, usedModel, roi };
}
