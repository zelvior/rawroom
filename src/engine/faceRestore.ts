// Selective face restoration with normalized ROIs and elliptical blend-back.
// Detector and restoration models are injected by the worker. The local DSP
// fallback is intentionally conservative and only touches the face ellipse.

import { autoLevels, unsharpMask } from './dsp';

export interface FaceBox {
  id: string;
  /** Normalized coordinates in the current source image. */
  x: number;
  y: number;
  width: number;
  height: number;
  enabled: boolean;
  /** Per-face mix, 0..1. */
  strength: number;
}

export interface FaceRestoreParams {
  faces: FaceBox[];
  /** Global restoration strength, 0..1. */
  strength: number;
  modelId: string | null;
}

export interface FaceRestoreModel {
  inputSize?: number;
  infer(source: Uint8ClampedArray, width: number, height: number): Promise<Uint8ClampedArray>;
}

export interface FaceDetector {
  detect(source: Uint8ClampedArray, width: number, height: number): Promise<FaceBox[]>;
}

export interface FaceRestoreResult {
  data: Uint8ClampedArray;
  width: number;
  height: number;
  usedModel: boolean;
  faces: FaceBox[];
}

export interface FaceRestoreCancel {
  cancelled: boolean;
}

function clamp(value: number, min: number, max: number): number {
  if (!Number.isFinite(value)) return min;
  return value < min ? min : value > max ? max : value;
}

function checkCancelled(cancel?: FaceRestoreCancel): void {
  if (cancel?.cancelled) throw new DOMException('Cancelled', 'AbortError');
}

export function normalizeFaceBox(box: FaceBox): FaceBox {
  const width = clamp(Math.max(0.001, box.width), 0.001, 1);
  const height = clamp(Math.max(0.001, box.height), 0.001, 1);
  const x = clamp(box.x, 0, 1 - width);
  const y = clamp(box.y, 0, 1 - height);
  return { ...box, x, y, width, height, strength: clamp(box.strength, 0, 1) };
}

function crop(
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
    const start = ((y + row) * sourceWidth + x) * 4;
    output.set(source.subarray(start, start + width * 4), row * width * 4);
  }
  return output;
}

function localRestore(source: Uint8ClampedArray, width: number, height: number): Uint8ClampedArray {
  // Conservative local restoration: gentle tone normalization followed by a
  // small unsharp pass. No background or hair pixels are sent to this filter.
  const levels = autoLevels(source, width, height, 0.22);
  return unsharpMask(levels, width, height, 0.42, 2, 18);
}

function ellipticalAlpha(
  cropWidth: number,
  cropHeight: number,
  faceX: number,
  faceY: number,
  faceWidth: number,
  faceHeight: number,
  feather: number,
): Float32Array {
  const alpha = new Float32Array(cropWidth * cropHeight);
  const centerX = faceX + faceWidth / 2;
  const centerY = faceY + faceHeight / 2;
  const radiusX = Math.max(1, faceWidth * 0.52);
  const radiusY = Math.max(1, faceHeight * 0.56);
  const softness = clamp(feather, 0.02, 0.8);
  for (let y = 0; y < cropHeight; y++) {
    for (let x = 0; x < cropWidth; x++) {
      const dx = (x + 0.5 - centerX) / radiusX;
      const dy = (y + 0.5 - centerY) / radiusY;
      const distance = Math.sqrt(dx * dx + dy * dy);
      const inner = 1 - softness;
      let value = 0;
      if (distance <= inner) value = 1;
      else if (distance < 1) {
        const t = (distance - inner) / softness;
        value = 1 - t * t * (3 - 2 * t);
      }
      alpha[y * cropWidth + x] = value;
    }
  }
  return alpha;
}

/**
 * Restore each enabled face independently. A generous crop is used for model
 * context, but only the elliptical face region is blended into the output.
 */
export async function runFaceRestore(
  source: Uint8ClampedArray,
  width: number,
  height: number,
  params: FaceRestoreParams,
  model: FaceRestoreModel | null,
  onProgress?: (stage: string, done?: number, total?: number) => void,
  cancel?: FaceRestoreCancel,
): Promise<FaceRestoreResult> {
  if (source.length !== width * height * 4) throw new Error('Face restoration source buffer has an invalid length');
  const faces = params.faces.map(normalizeFaceBox);
  const enabled = faces.filter((face) => face.enabled && face.strength > 0 && params.strength > 0);
  if (enabled.length === 0) {
    return { data: new Uint8ClampedArray(source), width, height, usedModel: false, faces };
  }

  const output = new Uint8ClampedArray(source);
  let usedModel = false;
  for (let index = 0; index < enabled.length; index++) {
    checkCancelled(cancel);
    const face = enabled[index];
    const faceX = Math.round(face.x * width);
    const faceY = Math.round(face.y * height);
    const faceWidth = Math.max(1, Math.round(face.width * width));
    const faceHeight = Math.max(1, Math.round(face.height * height));
    const paddingX = Math.max(8, Math.round(faceWidth * 0.35));
    const paddingY = Math.max(8, Math.round(faceHeight * 0.35));
    const cropX = Math.max(0, faceX - paddingX);
    const cropY = Math.max(0, faceY - paddingY);
    const cropRight = Math.min(width, faceX + faceWidth + paddingX);
    const cropBottom = Math.min(height, faceY + faceHeight + paddingY);
    const cropWidth = Math.max(1, cropRight - cropX);
    const cropHeight = Math.max(1, cropBottom - cropY);
    onProgress?.(`Restoring face ${index + 1}/${enabled.length}…`, index, enabled.length);

    const sourceCrop = crop(source, width, height, cropX, cropY, cropWidth, cropHeight);
    let restored: Uint8ClampedArray;
    if (model) {
      try {
        const modelOutput = await model.infer(sourceCrop, cropWidth, cropHeight);
        checkCancelled(cancel);
        if (modelOutput.length !== sourceCrop.length) throw new Error('Face restoration model returned an invalid buffer size');
        restored = modelOutput;
        usedModel = true;
      } catch (error) {
        checkCancelled(cancel);
        if (!(error instanceof Error)) throw error;
        restored = localRestore(sourceCrop, cropWidth, cropHeight);
      }
    } else {
      restored = localRestore(sourceCrop, cropWidth, cropHeight);
    }

    const alpha = ellipticalAlpha(
      cropWidth,
      cropHeight,
      faceX - cropX,
      faceY - cropY,
      faceWidth,
      faceHeight,
      0.22,
    );
    const strength = clamp(face.strength * params.strength, 0, 1);
    for (let y = 0; y < cropHeight; y++) {
      for (let x = 0; x < cropWidth; x++) {
        const cropIndex = y * cropWidth + x;
        const blend = alpha[cropIndex] * strength;
        if (blend <= 0) continue;
        const outputIndex = ((cropY + y) * width + cropX + x) * 4;
        const cropPixel = cropIndex * 4;
        for (let channel = 0; channel < 4; channel++) {
          output[outputIndex + channel] =
            source[outputIndex + channel] * (1 - blend) + restored[cropPixel + channel] * blend;
        }
      }
    }
  }
  onProgress?.('Face restoration complete', enabled.length, enabled.length);
  return { data: output, width, height, usedModel, faces };
}

/** Validate detector output and convert it to normalized face boxes. */
export function detectorBoxes(
  values: Float32Array,
  rowLength: number,
  width: number,
  height: number,
): FaceBox[] {
  if (rowLength < 4) throw new Error('Face detector output must contain at least four coordinates');
  const boxes: FaceBox[] = [];
  const rows = Math.floor(values.length / rowLength);
  for (let row = 0; row < rows; row++) {
    const offset = row * rowLength;
    let score = 1;
    let coordinateOffset = offset;
    if (rowLength >= 5) {
      score = values[offset];
      coordinateOffset = offset + 1;
    }
    if (score < 0.35) continue;
    let x1 = values[coordinateOffset];
    let y1 = values[coordinateOffset + 1];
    let x2 = values[coordinateOffset + 2];
    let y2 = values[coordinateOffset + 3];
    // Accept both normalized xyxy and pixel xyxy detector exports.
    if (Math.max(Math.abs(x1), Math.abs(y1), Math.abs(x2), Math.abs(y2)) > 1.5) {
      x1 /= width;
      y1 /= height;
      x2 /= width;
      y2 /= height;
    }
    const x = clamp(Math.min(x1, x2), 0, 1);
    const y = clamp(Math.min(y1, y2), 0, 1);
    const right = clamp(Math.max(x1, x2), 0, 1);
    const bottom = clamp(Math.max(y1, y2), 0, 1);
    if (right - x < 0.01 || bottom - y < 0.01) continue;
    boxes.push({
      id: `face-${boxes.length + 1}`,
      x,
      y,
      width: right - x,
      height: bottom - y,
      enabled: true,
      strength: 0.75,
    });
  }
  return boxes;
}
