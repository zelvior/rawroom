// YuNet's ONNX export exposes class, objectness, box, and landmark tensors for
// three feature levels. OpenCV's FaceDetectorYN performs this decoding internally;
// RawRoom does the small amount needed here to produce normalized face ROIs.

import type { FaceBox } from './faceRestore';

export interface YuNetTensor {
  name: string;
  data: Float32Array;
  rows: number;
  columns: number;
}

interface Candidate {
  x: number;
  y: number;
  width: number;
  height: number;
  score: number;
}

const LEVELS = [8, 16, 32] as const;
const SCORE_THRESHOLD = 0.35;
const NMS_THRESHOLD = 0.45;
const MAX_FACES = 32;

function clamp(value: number, min: number, max: number): number {
  if (!Number.isFinite(value)) return min;
  return Math.min(max, Math.max(min, value));
}

function probability(value: number): number {
  // The upstream YuNet ONNX export already applies sigmoid to cls and obj.
  // Accept logits as well for compatible user-supplied exports.
  if (value < 0 || value > 1) return 1 / (1 + Math.exp(-clamp(value, -30, 30)));
  return clamp(value, 0, 1);
}

function findTensor(outputs: readonly YuNetTensor[], name: string): YuNetTensor | undefined {
  return outputs.find((tensor) => tensor.name === name);
}

function intersectionOverUnion(a: Candidate, b: Candidate): number {
  const left = Math.max(a.x, b.x);
  const top = Math.max(a.y, b.y);
  const right = Math.min(a.x + a.width, b.x + b.width);
  const bottom = Math.min(a.y + a.height, b.y + b.height);
  const intersection = Math.max(0, right - left) * Math.max(0, bottom - top);
  const union = a.width * a.height + b.width * b.height - intersection;
  return union > 0 ? intersection / union : 0;
}

/**
 * Decode YuNet cls_8/16/32, obj_8/16/32, and bbox_8/16/32 outputs.
 * Coordinates are returned in the same normalized xyxy-to-box form used by the
 * rest of RawRoom. Landmark tensors are intentionally not needed for ROIs.
 */
export function decodeYuNet(
  outputs: readonly YuNetTensor[],
  width: number,
  height: number,
): FaceBox[] {
  if (width <= 0 || height <= 0) throw new Error('YuNet input dimensions must be positive');
  const candidates: Candidate[] = [];

  for (const stride of LEVELS) {
    const cls = findTensor(outputs, `cls_${stride}`);
    const obj = findTensor(outputs, `obj_${stride}`);
    const bbox = findTensor(outputs, `bbox_${stride}`);
    if (!cls || !obj || !bbox) throw new Error(`YuNet is missing cls/obj/bbox outputs for stride ${stride}`);
    if (cls.columns < 1 || obj.columns < 1 || bbox.columns < 4) {
      throw new Error(`YuNet stride ${stride} has an invalid output shape`);
    }
    const rows = Math.min(cls.rows, obj.rows, bbox.rows);
    const featureWidth = Math.ceil(width / stride);
    const featureHeight = Math.ceil(height / stride);
    if (rows !== featureWidth * featureHeight) {
      throw new Error(`YuNet stride ${stride} output does not match its input dimensions`);
    }

    for (let index = 0; index < rows; index++) {
      const score = probability(cls.data[index * cls.columns]) * probability(obj.data[index * obj.columns]);
      if (score < SCORE_THRESHOLD) continue;
      const gridX = index % featureWidth;
      const gridY = Math.floor(index / featureWidth);
      const offset = index * bbox.columns;
      const centerX = bbox.data[offset] * stride + gridX * stride;
      const centerY = bbox.data[offset + 1] * stride + gridY * stride;
      const boxWidth = Math.exp(clamp(bbox.data[offset + 2], -20, 20)) * stride;
      const boxHeight = Math.exp(clamp(bbox.data[offset + 3], -20, 20)) * stride;
      const x1 = clamp((centerX - boxWidth / 2) / width, 0, 1);
      const y1 = clamp((centerY - boxHeight / 2) / height, 0, 1);
      const x2 = clamp((centerX + boxWidth / 2) / width, 0, 1);
      const y2 = clamp((centerY + boxHeight / 2) / height, 0, 1);
      if (x2 - x1 < 0.01 || y2 - y1 < 0.01) continue;
      candidates.push({ x: x1, y: y1, width: x2 - x1, height: y2 - y1, score });
    }
  }

  candidates.sort((a, b) => b.score - a.score);
  const kept: Candidate[] = [];
  for (const candidate of candidates) {
    if (kept.length >= MAX_FACES) break;
    if (kept.every((other) => intersectionOverUnion(candidate, other) <= NMS_THRESHOLD)) kept.push(candidate);
  }
  return kept.map((face, index) => ({
    id: `face-${index + 1}`,
    x: face.x,
    y: face.y,
    width: face.width,
    height: face.height,
    enabled: true,
    strength: 0.75,
  }));
}
