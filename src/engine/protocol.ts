// Shared main-thread / worker message contract.

import type { PipelineOperation } from './pipeline';
import type { FaceBox } from './faceRestore';
import type { BatchFileInput, BatchItemResult } from './batch';

export type Backend = 'webgpu' | 'wasm' | 'dsp';
export type ImageFormat = 'png' | 'webp' | 'jpeg' | 'avif';
export type ValueRange = '0..1' | '-1..1' | '0..255';

export interface TransferImage {
  width: number;
  height: number;
  buffer: ArrayBuffer;
}

export interface DspParams {
  denoiseEnabled: boolean;
  denoiseRadius: number;
  denoiseStrength: number;
  deblockEnabled: boolean;
  deblockStrength: number;
  sharpenEnabled: boolean;
  sharpenAmount: number;
  sharpenRadius: number;
  sharpenThreshold: number;
  autoLevelsEnabled: boolean;
  autoLevelsStrength: number;
  blend: number;
}

export interface UpscaleParams {
  scale: 2 | 4;
  useModel: boolean;
  blend: number;
  postSharpen: number;
  tileSize: number;
  overlap: number;
  modelId: string | null;
}

export interface BgRemoveParams {
  feather: number;
  choke: number;
  strength: number;
  modelId: string | null;
}

/** Legacy single-pass parameters retained for the v1 worker route. */
export interface ProcessParams {
  bg: BgRemoveParams | null;
  upscale: UpscaleParams | null;
  dsp: DspParams | null;
}

export interface ExportParams {
  format: ImageFormat;
  quality: number;
  background: string | null;
  stripMetadata: boolean;
}

export type WorkerRequest =
  | { id: number; kind: 'init' }
  | {
      id: number;
      kind: 'process';
      source: TransferImage;
      params: ProcessParams;
      outMax: number;
    }
  | {
      id: number;
      kind: 'pipeline';
      source: TransferImage;
      operations: PipelineOperation[];
      /** Identifies the immutable source for the worker's LRU snapshot cache. */
      sourceKey: string;
      outMax: number;
    }
  | {
      id: number;
      kind: 'batch';
      files: BatchFileInput[];
      operations: PipelineOperation[];
      export: ExportParams;
      suffix: string;
      outMax: number;
    }
  | {
      id: number;
      kind: 'export';
      source: TransferImage;
      params: ExportParams;
    }
  | {
      id: number;
      kind: 'detectFaces';
      source: TransferImage;
      modelId: string | null;
    }
  | { id: number; kind: 'cancel' };

export type WorkerResponse =
  | { id: number; type: 'ready'; backend: Backend; webgpu: boolean; wasmThreads: boolean }
  | {
      id: number;
      type: 'progress';
      stage: string;
      done?: number;
      total?: number;
      bytes?: number;
      bytesTotal?: number;
      step?: number;
      steps?: number;
      cached?: boolean;
    }
  | {
      id: number;
      type: 'result';
      width: number;
      height: number;
      buffer: ArrayBuffer;
      backend: Backend;
      durationMs: number;
      usedModel: boolean;
    }
  | {
      id: number;
      type: 'exportResult';
      buffer: ArrayBuffer;
      mimeType: string;
      size: number;
    }
  | {
      id: number;
      type: 'batchProgress';
      fileIndex: number;
      fileName: string;
      status: 'processing' | 'done' | 'failed';
      step?: number;
      steps?: number;
      message?: string;
    }
  | {
      id: number;
      type: 'batchResult';
      zip: ArrayBuffer | null;
      items: BatchItemResult[];
    }
  | { id: number; type: 'faces'; faces: FaceBox[] }
  | { id: number; type: 'error'; message: string; fatal?: boolean; cancelled?: boolean };

export interface ModelRuntimeState {
  status: 'idle' | 'downloading' | 'cached' | 'error';
  bytesDownloaded: number;
  bytesTotal: number;
  error?: string;
}
