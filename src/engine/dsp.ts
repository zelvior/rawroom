// Deterministic pixel filters for RGBA Uint8ClampedArray images.
// These functions have no DOM dependencies and run inside the processing worker.

import type { DspParams } from './protocol';

export interface DspCancel {
  cancelled: boolean;
}

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

function clampRadius(r: number): number {
  return clamp(Math.round(r), 1, 8);
}

function checkCancelled(cancel?: DspCancel): void {
  if (cancel?.cancelled) throw new DOMException('Cancelled', 'AbortError');
}

function gaussianKernel(radius: number): Float32Array {
  const sigma = radius <= 1 ? 0.6 : radius / 2.2;
  const size = radius * 2 + 1;
  const kernel = new Float32Array(size);
  let sum = 0;
  for (let i = -radius; i <= radius; i++) {
    const value = Math.exp(-(i * i) / (2 * sigma * sigma));
    kernel[i + radius] = value;
    sum += value;
  }
  for (let i = 0; i < size; i++) kernel[i] /= sum;
  return kernel;
}

/** Separable Gaussian blur. The intermediate uses one byte per channel. */
export function separableBlur(
  src: Uint8ClampedArray,
  w: number,
  h: number,
  radius: number,
): Uint8ClampedArray {
  const r = clampRadius(radius);
  const kernel = gaussianKernel(r);
  const tmp = new Uint8ClampedArray(w * h * 4);

  for (let y = 0; y < h; y++) {
    const row = y * w;
    for (let x = 0; x < w; x++) {
      let red = 0;
      let green = 0;
      let blue = 0;
      let alpha = 0;
      for (let i = -r; i <= r; i++) {
        const xx = clamp(x + i, 0, w - 1);
        const index = (row + xx) * 4;
        const weight = kernel[i + r];
        red += src[index] * weight;
        green += src[index + 1] * weight;
        blue += src[index + 2] * weight;
        alpha += src[index + 3] * weight;
      }
      const out = (row + x) * 4;
      tmp[out] = red;
      tmp[out + 1] = green;
      tmp[out + 2] = blue;
      tmp[out + 3] = alpha;
    }
  }

  const out = new Uint8ClampedArray(w * h * 4);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      let red = 0;
      let green = 0;
      let blue = 0;
      let alpha = 0;
      for (let i = -r; i <= r; i++) {
        const yy = clamp(y + i, 0, h - 1);
        const index = (yy * w + x) * 4;
        const weight = kernel[i + r];
        red += tmp[index] * weight;
        green += tmp[index + 1] * weight;
        blue += tmp[index + 2] * weight;
        alpha += tmp[index + 3] * weight;
      }
      const dest = (y * w + x) * 4;
      out[dest] = red;
      out[dest + 1] = green;
      out[dest + 2] = blue;
      out[dest + 3] = alpha;
    }
  }
  return out;
}

/** Edge-preserving bilateral denoise with independent strength and radius. */
export function bilateralDenoise(
  src: Uint8ClampedArray,
  w: number,
  h: number,
  radius: number,
  strength: number,
  sigmaColor = 32,
): Uint8ClampedArray {
  const r = clamp(Math.round(radius), 1, 5);
  const amount = clamp(strength, 0, 1);
  if (amount <= 0) return new Uint8ClampedArray(src);
  const colorVariance = 2 * sigmaColor * sigmaColor;
  const spatialSigma = Math.max(0.7, r / 2);
  const spatialVariance = 2 * spatialSigma * spatialSigma;
  const span = r * 2 + 1;
  const spatial = new Float32Array(span * span);
  for (let dy = -r; dy <= r; dy++) {
    for (let dx = -r; dx <= r; dx++) {
      spatial[(dy + r) * span + dx + r] = Math.exp(-(dx * dx + dy * dy) / spatialVariance);
    }
  }

  const out = new Uint8ClampedArray(src);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const center = (y * w + x) * 4;
      const cr = src[center];
      const cg = src[center + 1];
      const cb = src[center + 2];
      let sr = 0;
      let sg = 0;
      let sb = 0;
      let weightSum = 0;
      for (let dy = -r; dy <= r; dy++) {
        const yy = y + dy;
        if (yy < 0 || yy >= h) continue;
        for (let dx = -r; dx <= r; dx++) {
          const xx = x + dx;
          if (xx < 0 || xx >= w) continue;
          const index = (yy * w + xx) * 4;
          const dr = src[index] - cr;
          const dg = src[index + 1] - cg;
          const db = src[index + 2] - cb;
          const distance = dr * dr + dg * dg + db * db;
          const weight = spatial[(dy + r) * span + dx + r] * Math.exp(-distance / colorVariance);
          sr += src[index] * weight;
          sg += src[index + 1] * weight;
          sb += src[index + 2] * weight;
          weightSum += weight;
        }
      }
      out[center] = cr + (sr / weightSum - cr) * amount;
      out[center + 1] = cg + (sg / weightSum - cg) * amount;
      out[center + 2] = cb + (sb / weightSum - cb) * amount;
    }
  }
  return out;
}

/** Smooth selected 8x8 block boundaries without blurring block interiors. */
export function deblock(src: Uint8ClampedArray, w: number, h: number, strength: number): Uint8ClampedArray {
  const amount = clamp(strength, 0, 1);
  if (amount <= 0) return new Uint8ClampedArray(src);
  const out = new Uint8ClampedArray(src);
  const block = 8;
  for (let y = 0; y < h; y++) {
    const onH = y % block === 0 || y % block === 1 || y % block === block - 1;
    for (let x = 0; x < w; x++) {
      const onV = x % block === 0 || x % block === 1 || x % block === block - 1;
      if (!onV && !onH) continue;
      let red = 0;
      let green = 0;
      let blue = 0;
      let count = 0;
      if (onV) {
        if (x > 0) {
          const index = (y * w + x - 1) * 4;
          red += src[index]; green += src[index + 1]; blue += src[index + 2]; count++;
        }
        if (x + 1 < w) {
          const index = (y * w + x + 1) * 4;
          red += src[index]; green += src[index + 1]; blue += src[index + 2]; count++;
        }
      }
      if (onH) {
        if (y > 0) {
          const index = ((y - 1) * w + x) * 4;
          red += src[index]; green += src[index + 1]; blue += src[index + 2]; count++;
        }
        if (y + 1 < h) {
          const index = ((y + 1) * w + x) * 4;
          red += src[index]; green += src[index + 1]; blue += src[index + 2]; count++;
        }
      }
      if (count === 0) continue;
      const index = (y * w + x) * 4;
      out[index] = src[index] + (red / count - src[index]) * amount;
      out[index + 1] = src[index + 1] + (green / count - src[index + 1]) * amount;
      out[index + 2] = src[index + 2] + (blue / count - src[index + 2]) * amount;
    }
  }
  return out;
}

/** Unsharp mask with amount, radius, and a halo-suppressing threshold. */
export function unsharpMask(
  src: Uint8ClampedArray,
  w: number,
  h: number,
  amount: number,
  radius: number,
  threshold: number,
): Uint8ClampedArray {
  const strength = clamp(amount, 0, 3);
  if (strength <= 0) return new Uint8ClampedArray(src);
  const blur = separableBlur(src, w, h, radius);
  const cutoff = clamp(threshold, 0, 255);
  const out = new Uint8ClampedArray(src);
  for (let index = 0; index < src.length; index += 4) {
    for (let channel = 0; channel < 3; channel++) {
      const original = src[index + channel];
      const difference = original - blur[index + channel];
      if (Math.abs(difference) >= cutoff) out[index + channel] = original + difference * strength;
    }
  }
  return out;
}

/** Histogram black/white point stretch with a strength mix. */
export function autoLevels(src: Uint8ClampedArray, _w: number, _h: number, strength: number): Uint8ClampedArray {
  const amount = clamp(strength, 0, 1);
  if (amount <= 0) return new Uint8ClampedArray(src);
  const min = [255, 255, 255];
  const max = [0, 0, 0];
  for (let index = 0; index < src.length; index += 4) {
    for (let channel = 0; channel < 3; channel++) {
      const value = src[index + channel];
      if (value < min[channel]) min[channel] = value;
      if (value > max[channel]) max[channel] = value;
    }
  }
  const out = new Uint8ClampedArray(src);
  for (let index = 0; index < src.length; index += 4) {
    for (let channel = 0; channel < 3; channel++) {
      const span = max[channel] - min[channel] || 1;
      const stretched = ((src[index + channel] - min[channel]) / span) * 255;
      out[index + channel] = src[index + channel] + (stretched - src[index + channel]) * amount;
    }
  }
  return out;
}

/**
 * Run enabled passes in a stable order and mix the final result with the input.
 * Progress names describe real passes; no synthetic delay or percentage is used.
 */
export function applyDsp(
  data: Uint8ClampedArray,
  w: number,
  h: number,
  p: DspParams,
  onProgress?: (stage: string) => void,
  cancel?: DspCancel,
): Uint8ClampedArray {
  const original = data;
  if ((p.blend ?? 1) <= 0) return new Uint8ClampedArray(original);
  let current = data;
  let changed = false;
  const runPass = (name: string, pass: () => Uint8ClampedArray): void => {
    checkCancelled(cancel);
    onProgress?.(name);
    current = pass();
    changed = true;
    checkCancelled(cancel);
  };

  if (p.denoiseEnabled) {
    runPass('Bilateral denoise…', () =>
      bilateralDenoise(current, w, h, p.denoiseRadius, p.denoiseStrength, 28 + p.denoiseRadius * 6),
    );
  }
  if (p.deblockEnabled) {
    runPass('JPEG deblock…', () => deblock(current, w, h, p.deblockStrength));
  }
  if (p.sharpenEnabled) {
    runPass('Unsharp mask…', () =>
      unsharpMask(current, w, h, p.sharpenAmount, p.sharpenRadius, p.sharpenThreshold),
    );
  }
  if (p.autoLevelsEnabled) {
    runPass('Auto levels…', () => autoLevels(current, w, h, p.autoLevelsStrength));
  }
  checkCancelled(cancel);

  const blend = clamp(p.blend ?? 1, 0, 1);
  if (!changed || blend <= 0) return new Uint8ClampedArray(original);
  if (blend < 1) {
    const mixed = new Uint8ClampedArray(original.length);
    for (let index = 0; index < mixed.length; index++) {
      mixed[index] = current[index] * blend + original[index] * (1 - blend);
    }
    return mixed;
  }
  return current === original ? new Uint8ClampedArray(original) : current;
}
