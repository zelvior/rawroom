// Built-in, reusable RawRoom operation stacks. These are photo-editing
// presets, not camera-application XML. Image-specific masks and face ROIs are
// deliberately empty and are initialized when a preset is applied.

import {
  defaultOperation,
  type OperationKind,
  type PipelineOperation,
} from './pipeline';

export interface PhotoPreset {
  id: string;
  name: string;
  description: string;
  operations: PipelineOperation[];
}

function operation(
  kind: OperationKind,
  id: string,
  configure?: (value: PipelineOperation) => void,
): PipelineOperation {
  const value = defaultOperation(kind, id);
  value.enabled = true;
  configure?.(value);
  return value;
}

export const PHOTO_PRESETS: readonly PhotoPreset[] = [
  {
    id: 'portrait-finish',
    name: 'Portrait finish',
    description: 'Gentle denoise, balanced levels, and a restrained sharpness pass.',
    operations: [
      operation('denoise', 'preset-portrait-denoise', (value) => {
        if (value.kind === 'denoise') {
          value.radius = 2;
          value.strength = 0.35;
        }
      }),
      operation('levels', 'preset-portrait-levels', (value) => {
        if (value.kind === 'levels') value.strength = 0.35;
      }),
      operation('unsharp', 'preset-portrait-unsharp', (value) => {
        if (value.kind === 'unsharp') {
          value.amount = 0.45;
          value.radius = 2;
          value.threshold = 10;
        }
      }),
    ],
  },
  {
    id: 'landscape-detail',
    name: 'Landscape detail',
    description: 'Levels, 2x enlargement, and fine detail. Uses Lanczos until the 2x model is cached.',
    operations: [
      operation('levels', 'preset-landscape-levels', (value) => {
        if (value.kind === 'levels') value.strength = 0.25;
      }),
      operation('upscale', 'preset-landscape-upscale', (value) => {
        if (value.kind === 'upscale') {
          value.scale = 2;
          value.useModel = true;
          value.modelId = 'realesrgan-x2';
          value.tileSize = 256;
          value.overlap = 16;
          value.postSharpen = 0.25;
        }
      }),
      operation('unsharp', 'preset-landscape-unsharp', (value) => {
        if (value.kind === 'unsharp') {
          value.amount = 0.35;
          value.radius = 2;
          value.threshold = 14;
        }
      }),
    ],
  },
  {
    id: 'object-cleanup',
    name: 'Object cleanup',
    description: 'ROI-based removal with LaMa when cached and deterministic diffusion otherwise. Draw a mask after applying.',
    operations: [
      operation('inpaint', 'preset-object-inpaint', (value) => {
        if (value.kind === 'inpaint') {
          value.modelId = 'lama';
          value.context = 96;
          value.feather = 0.25;
          value.strength = 1;
        }
      }),
    ],
  },
  {
    id: 'scan-cleanup',
    name: 'Scan cleanup',
    description: 'JPEG deblock, light denoise, and controlled sharpening for photographed or scanned images.',
    operations: [
      operation('deblock', 'preset-scan-deblock', (value) => {
        if (value.kind === 'deblock') value.strength = 0.55;
      }),
      operation('denoise', 'preset-scan-denoise', (value) => {
        if (value.kind === 'denoise') {
          value.radius = 2;
          value.strength = 0.45;
        }
      }),
      operation('unsharp', 'preset-scan-unsharp', (value) => {
        if (value.kind === 'unsharp') {
          value.amount = 0.4;
          value.radius = 2;
          value.threshold = 16;
        }
      }),
    ],
  },
];

export function getPhotoPreset(id: string): PhotoPreset | undefined {
  return PHOTO_PRESETS.find((preset) => preset.id === id);
}
