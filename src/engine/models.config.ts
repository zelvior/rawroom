// Central configuration for optional ONNX weights.
//
// DSP, Lanczos, diffusion inpainting, local face restoration, presets, and ZIP
// export need no model downloads. Neural assets are fetched only when requested
// and are verified against the SHA-256 digests below before entering IndexedDB.
//
// The six IDs are stable: existing presets and imported operation stacks keep
// referring to them. Names describe the actual bundled/downloadable graph; a
// legacy ID does not imply a different model architecture.
//
// Expected I/O:
//   upscale: NCHW float32 RGB. Fixed-shape exports are resized by the adapter.
//   segmentation: NCHW float32 RGB at `inputSize`, output [1,C,H,W] or [1,H,W]
//   inpaint: image NCHW RGB plus mask [1,1,H,W], or one NCHW RGBA tensor;
//            output NCHW RGB at the crop size (the adapter resizes as needed)
//   faceDetector: NCHW RGB at `inputSize`; xyxy output or YuNet's multi-output
//                 cls/obj/bbox/kps tensors (decoded with NMS)
//   faceRestore: NCHW RGB crop; output NCHW RGB at the crop size
import type { ValueRange } from './protocol';

export type ModelPurpose = 'upscale' | 'segmentation' | 'inpaint' | 'faceDetector' | 'faceRestore';
export type DetectorFormat = 'xyxy' | 'yunet';

export interface ModelEntry {
  id: string;
  name: string;
  purpose: ModelPurpose;
  scale?: 2 | 4;
  purposeLabel: string;
  description: string;
  /** Approximate size shown before response headers are available. */
  sizeMB: number;
  /** Direct, CORS-enabled URL to an ONNX file. Empty means import only. */
  url: string;
  /** SHA-256 hex digest for downloaded assets; optional for custom imports. */
  checksum?: string;
  inputRange: ValueRange;
  outputRange: ValueRange;
  /** Fixed square input size used by the bundled export, when applicable. */
  inputSize?: number;
  detectorFormat?: DetectorFormat;
  /** Human-readable provenance and license links shown in Model Manager. */
  sourceUrl?: string;
  license?: string;
  licenseUrl?: string;
}

const PHOTO_MODEL_REPOSITORY = 'hz01/photo-ai-models';
const photoModel = (path: string): string =>
  `https://raw.githubusercontent.com/${PHOTO_MODEL_REPOSITORY}/main/${path}`;
const photoLicense = `https://github.com/${PHOTO_MODEL_REPOSITORY}/blob/main/LICENSES.md`;

export const MODELS: readonly ModelEntry[] = [
  {
    id: 'realesrgan-x4',
    name: 'Real-ESRGAN anime (4x)',
    purpose: 'upscale',
    scale: 4,
    purposeLabel: 'Super-resolution · 4x',
    description: 'Real-ESRGAN x4plus anime 6B, exported for 128 px tiles. Lanczos remains available without it.',
    sizeMB: 8.6,
    url: photoModel('v1/anime_x4.onnx'),
    checksum: '7acf424567d0bccbf1266ed34dad597b429eb7f03ea0df8fc44f0ae64c343975',
    inputRange: '0..1',
    outputRange: '0..1',
    inputSize: 128,
    sourceUrl: `https://github.com/${PHOTO_MODEL_REPOSITORY}/blob/main/v1/anime_x4.onnx`,
    license: 'BSD 3-Clause · Real-ESRGAN',
    licenseUrl: photoLicense,
  },
  {
    id: 'realesrgan-x2',
    name: 'Photo detail (2x)',
    purpose: 'upscale',
    scale: 2,
    purposeLabel: 'Super-resolution · 2x',
    description: 'RealPLKSR photo upscaler with fixed 256 px tiles. The ID is retained for preset compatibility.',
    sizeMB: 14.3,
    url: photoModel('v3/photo_x2.onnx'),
    checksum: '54ff1ca7424e7e266dfa80c9546200cf3caa931c9b58944d004f5164270af6db',
    inputRange: '0..1',
    outputRange: '0..1',
    inputSize: 256,
    sourceUrl: `https://github.com/${PHOTO_MODEL_REPOSITORY}/blob/main/v3/photo_x2.onnx`,
    license: 'CC BY 4.0 · Philip Hofmann',
    licenseUrl: photoLicense,
  },
  {
    id: 'u2net',
    name: 'IS-Net (background matte)',
    purpose: 'segmentation',
    purposeLabel: 'Segmentation · alpha matte',
    description: 'IS-Net general-use salient-object mask at 1024 px. The legacy u2net ID keeps saved stacks working.',
    sizeMB: 49.2,
    url: photoModel('v3/cutout.onnx'),
    checksum: '67daaea1e6762a1cfc227a4a1d56e8ed62e29f62620454c2663e47b71f3e3984',
    inputRange: '0..1',
    outputRange: '0..1',
    inputSize: 1024,
    sourceUrl: `https://github.com/${PHOTO_MODEL_REPOSITORY}/blob/main/v3/cutout.onnx`,
    license: 'Apache 2.0 · IS-Net / rembg',
    licenseUrl: photoLicense,
  },
  {
    id: 'lama',
    name: 'LaMa inpainting',
    purpose: 'inpaint',
    purposeLabel: 'Object removal · ROI',
    description: 'Big-LaMa INT8 export with one RGBA input at 512 px. Diffusion remains the zero-download fallback.',
    sizeMB: 59.2,
    url: 'https://raw.githubusercontent.com/UknowNull/biliClipFlow/main/src-tauri/resources/inpaint/lama_512_int8.onnx',
    checksum: 'cab19978adc306622fe37ef60d4a52103b99c98141d499c2a2366a7ed1255dbe',
    inputRange: '0..1',
    outputRange: '0..1',
    inputSize: 512,
    sourceUrl: 'https://github.com/ThePaulin/ImageQA/blob/main/public/models/NOTICE.txt',
    license: 'Apache 2.0 · LaMa / g-ronimo export',
    licenseUrl: 'https://github.com/ThePaulin/ImageQA/blob/main/public/models/LICENSE-apache-2.0.txt',
  },
  {
    id: 'face-detector',
    name: 'YuNet face detector',
    purpose: 'faceDetector',
    purposeLabel: 'Face detection · ROIs',
    description: 'Lightweight YuNet small detector with three feature levels. Manual ROI drawing works without it.',
    sizeMB: 0.2,
    url: 'https://raw.githubusercontent.com/ShiqiYu/libfacedetection.train/master/onnx/yunet_s_320_320.onnx',
    checksum: 'beb05bf2378aee45cd7c41056da07265b7bb91041ed1b06f923819a9c744ec36',
    inputRange: '0..255',
    outputRange: '0..1',
    inputSize: 320,
    detectorFormat: 'yunet',
    sourceUrl: 'https://github.com/ShiqiYu/libfacedetection.train/blob/master/onnx/yunet_s_320_320.onnx',
    license: 'BSD 3-Clause · Shiqi Yu',
    licenseUrl: 'https://github.com/ShiqiYu/libfacedetection.train/blob/master/LICENSE',
  },
  {
    id: 'face-restorer',
    name: 'GFPGAN face restorer',
    purpose: 'faceRestore',
    purposeLabel: 'Selective restoration · crops',
    description: 'GFPGAN v1.4 restoration at 512 px. Conservative local DSP remains available for face crops.',
    sizeMB: 81.5,
    url: photoModel('v1/face_restore.onnx'),
    checksum: '4c5bd82998f879c9d662be7929a0e9baadfcbd3723d724b5ff8e3ca993d81ea5',
    inputRange: '0..1',
    outputRange: '0..1',
    inputSize: 512,
    sourceUrl: `https://github.com/${PHOTO_MODEL_REPOSITORY}/blob/main/v1/face_restore.onnx`,
    license: 'Apache 2.0 · GFPGAN / Tencent ARC',
    licenseUrl: photoLicense,
  },
];

export function getModel(id: string | null | undefined): ModelEntry | undefined {
  if (!id) return undefined;
  return MODELS.find((model) => model.id === id);
}
