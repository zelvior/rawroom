import type { ValueRange } from './protocol';

/** Bilinear NCHW RGB resize used at fixed-shape ONNX model boundaries. */
export function resizeChw(
  data: Float32Array,
  width: number,
  height: number,
  targetWidth: number,
  targetHeight: number,
): Float32Array {
  if (width === targetWidth && height === targetHeight) return data;
  if (width <= 0 || height <= 0 || targetWidth <= 0 || targetHeight <= 0) {
    throw new Error('Tensor resize dimensions must be positive');
  }
  const output = new Float32Array(3 * targetWidth * targetHeight);
  const sourcePlane = width * height;
  const targetPlane = targetWidth * targetHeight;
  for (let channel = 0; channel < 3; channel++) {
    for (let y = 0; y < targetHeight; y++) {
      const sourceY = Math.min(height - 1, Math.max(0, ((y + 0.5) / targetHeight) * height - 0.5));
      const y0 = Math.floor(sourceY);
      const y1 = Math.min(height - 1, y0 + 1);
      const fy = sourceY - y0;
      for (let x = 0; x < targetWidth; x++) {
        const sourceX = Math.min(width - 1, Math.max(0, ((x + 0.5) / targetWidth) * width - 0.5));
        const x0 = Math.floor(sourceX);
        const x1 = Math.min(width - 1, x0 + 1);
        const fx = sourceX - x0;
        const topLeft = channel * sourcePlane + y0 * width + x0;
        const topRight = channel * sourcePlane + y0 * width + x1;
        const bottomLeft = channel * sourcePlane + y1 * width + x0;
        const bottomRight = channel * sourcePlane + y1 * width + x1;
        const top = data[topLeft] * (1 - fx) + data[topRight] * fx;
        const bottom = data[bottomLeft] * (1 - fx) + data[bottomRight] * fx;
        output[channel * targetPlane + y * targetWidth + x] = top * (1 - fy) + bottom * fy;
      }
    }
  }
  return output;
}

/** Convert NCHW RGB model output to RGBA bytes using the declared value range. */
export function rgbaFromChw(
  data: Float32Array,
  width: number,
  height: number,
  range: ValueRange,
): Uint8ClampedArray {
  const plane = width * height;
  if (data.length < plane * 3) throw new Error('Model returned insufficient RGB data');
  const output = new Uint8ClampedArray(plane * 4);
  const scale = range === '0..255' ? 1 : range === '-1..1' ? 127.5 : 255;
  const offset = range === '-1..1' ? 127.5 : 0;
  for (let index = 0; index < plane; index++) {
    output[index * 4] = data[index] * scale + offset;
    output[index * 4 + 1] = data[plane + index] * scale + offset;
    output[index * 4 + 2] = data[2 * plane + index] * scale + offset;
    output[index * 4 + 3] = 255;
  }
  return output;
}
