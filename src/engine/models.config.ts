// Central configuration for optional ONNX weights.
//
// DSP, Lanczos, diffusion inpainting, local face restoration, presets, and ZIP
// export need no model downloads. Replace empty URLs with CORS-enabled self-hosted
// exports to enable the corresponding neural path. Add a SHA-256 checksum when
// distributing weights.
//
// Expected I/O:
//   upscale: NCHW float32 RGB, spatial output scale equal to `scale`
//   segmentation: NCHW float32 RGB at `inputSize`, output [1,C,H,W] or [1,H,W]
//   inpaint: image NCHW RGB plus mask [1,1,H,W], or one NCHW RGBA tensor;
//            output NCHW RGB at the crop size (the adapter resizes as needed)
//   faceDetector: NCHW RGB at `inputSize`; output [N,4] xyxy or [N,5] score+xyxy
//   faceRestore: NCHW RGB crop; output NCHW RGB at the crop size

import type { ValueRange } from './protocol';

export type ModelPurpose = 'upscale' | 'segmentation' | 'inpaint' | 'faceDetector' | 'faceRestore';

export interface ModelEntry {
  id: string;
  name: string;
  purpose: ModelPurpose;
  scale?: 2 | 4;
  purposeLabel: string;
  description: string;
  /** Approximate size shown before response headers are available. */
  sizeMB: number;
  /** Direct, CORS-enabled URL to an ONNX file. Empty means not configured. */
  url: string;
  /** Optional SHA-256 hex digest, verified after download. */
  checksum?: string;
  inputRange: ValueRange;
  outputRange: ValueRange;
  inputSize?: number;
}

export const MODELS: readonly ModelEntry[] = [
  {
    id: 'realesrgan-x4',
    name: 'Real-ESRGAN (4x)',
    purpose: 'upscale',
    scale: 4,
    purposeLabel: 'Super-resolution · 4x',
    description: 'Optional neural 4x upscaler. Lanczos remains available without it.',
    sizeMB: 64,
    url: 'https://huggingface.co/skytnt/anime-series-upscaler/resolve/main/realesrgan_x4.onnx',
    inputRange: '0..1',
    outputRange: '0..1',
  },
  {
    id: 'realesrgan-x2',
    name: 'Real-ESRGAN (2x)',
    purpose: 'upscale',
    scale: 2,
    purposeLabel: 'Super-resolution · 2x',
    description: 'Optional neural 2x upscaler for smaller enlargement jobs.',
    sizeMB: 64,
    url: 'https://huggingface.co/skytnt/anime-series-upscaler/resolve/main/realesrgan_x2.onnx',
    inputRange: '0..1',
    outputRange: '0..1',
  },
  {
    id: 'u2net',
    name: 'U²-Net (background matte)',
    purpose: 'segmentation',
    purposeLabel: 'Segmentation · alpha matte',
    description: 'Optional salient-object segmentation model for background removal.',
    sizeMB: 180,
    url: 'https://huggingface.co/nh2/u2net/resolve/main/u2net.onnx',
    inputRange: '0..1',
    outputRange: '0..1',
    inputSize: 320,
  },
  {
    id: 'lama',
    name: 'LaMa inpainting',
    purpose: 'inpaint',
    purposeLabel: 'Object removal · ROI',
    description: 'Self-host a LaMa-compatible ONNX export. Diffusion works without it.',
    sizeMB: 200,
    url: '',
    inputRange: '0..1',
    outputRange: '0..1',
    inputSize: 512,
  },
  {
    id: 'face-detector',
    name: 'Face detector',
    purpose: 'faceDetector',
    purposeLabel: 'Face detection · ROIs',
    description: 'Optional lightweight detector. Manual ROI drawing works without it.',
    sizeMB: 5,
    url: '',
    inputRange: '0..1',
    outputRange: '0..1',
    inputSize: 320,
  },
  {
    id: 'face-restorer',
    name: 'Face restorer',
    purpose: 'faceRestore',
    purposeLabel: 'Selective restoration · crops',
    description: 'Optional crop restoration model. Conservative local DSP works without it.',
    sizeMB: 80,
    url: '',
    inputRange: '0..1',
    outputRange: '0..1',
    inputSize: 256,
  },
];

export function getModel(id: string | null | undefined): ModelEntry | undefined {
  if (!id) return undefined;
  return MODELS.find((model) => model.id === id);
}
