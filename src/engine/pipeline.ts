// Serializable, non-destructive operation stack with an LRU snapshot cache.
// The worker supplies the actual operation handlers; this module owns ordering,
// blending, cache keys, and progress bookkeeping.

import type { Backend } from './protocol';
import type { MaskData } from './inpaint';
import { emptyMask } from './inpaint';
import type { FaceBox } from './faceRestore';
import { bilinearResize } from './upscale';

export type OperationKind =
  | 'deblock'
  | 'denoise'
  | 'upscale'
  | 'faceRestore'
  | 'inpaint'
  | 'unsharp'
  | 'bgRemove'
  | 'levels';

interface OperationBase {
  id: string;
  enabled: boolean;
  /** Mix this operation with its input, 0..1. */
  blend: number;
}

export type PipelineOperation =
  | (OperationBase & { kind: 'deblock'; strength: number })
  | (OperationBase & { kind: 'denoise'; radius: number; strength: number })
  | (OperationBase & {
      kind: 'upscale';
      scale: 2 | 4;
      useModel: boolean;
      postSharpen: number;
      tileSize: number;
      overlap: number;
      modelId: string | null;
    })
  | (OperationBase & { kind: 'faceRestore'; faces: FaceBox[]; strength: number; modelId: string | null })
  | (OperationBase & {
      kind: 'inpaint';
      mask: MaskData;
      context: number;
      feather: number;
      strength: number;
      modelId: string | null;
    })
  | (OperationBase & { kind: 'unsharp'; amount: number; radius: number; threshold: number })
  | (OperationBase & {
      kind: 'bgRemove';
      feather: number;
      choke: number;
      strength: number;
      modelId: string | null;
    })
  | (OperationBase & { kind: 'levels'; strength: number });

export interface PipelineFrame {
  data: Uint8ClampedArray;
  width: number;
  height: number;
  backend: Backend;
  usedModel: boolean;
}

export interface PipelineRuntime {
  run(operation: PipelineOperation, frame: PipelineFrame): Promise<PipelineFrame>;
}

export interface PipelineProgress {
  stage: string;
  step: number;
  steps: number;
  cached?: boolean;
}

export interface PipelineCancel {
  cancelled: boolean;
}

export interface PipelineExecuteOptions {
  sourceKey: string;
  onProgress?: (progress: PipelineProgress) => void;
  cancel?: PipelineCancel;
}

export interface PipelineResult extends PipelineFrame {
  durationMs: number;
}

export function operationLabel(operation: PipelineOperation): string {
  switch (operation.kind) {
    case 'deblock':
      return 'JPEG deblock';
    case 'denoise':
      return 'Bilateral denoise';
    case 'upscale':
      return `Upscale ${operation.scale}x`;
    case 'faceRestore':
      return 'Face restoration';
    case 'inpaint':
      return 'Object removal';
    case 'unsharp':
      return 'Unsharp mask';
    case 'bgRemove':
      return 'Background remove';
    case 'levels':
      return 'Auto levels';
  }
}

export function defaultOperation(kind: OperationKind, id = `${kind}-${Date.now()}`): PipelineOperation {
  const base = { id, enabled: false, blend: 1 };
  switch (kind) {
    case 'deblock':
      return { ...base, kind, strength: 0.4 };
    case 'denoise':
      return { ...base, kind, radius: 3, strength: 0.6 };
    case 'upscale':
      return {
        ...base,
        kind,
        scale: 2,
        useModel: true,
        postSharpen: 0.3,
        tileSize: 256,
        overlap: 16,
        modelId: 'realesrgan-x2',
      };
    case 'faceRestore':
      return { ...base, kind, faces: [], strength: 0.75, modelId: null };
    case 'inpaint':
      return {
        ...base,
        kind,
        mask: emptyMask(),
        context: 96,
        feather: 0.25,
        strength: 1,
        modelId: null,
      };
    case 'unsharp':
      return { ...base, kind, amount: 0.6, radius: 2, threshold: 12 };
    case 'bgRemove':
      return { ...base, kind, feather: 0.25, choke: 0, strength: 1, modelId: 'u2net' };
    case 'levels':
      return { ...base, kind, strength: 0.5 };
  }
}

export function defaultPipeline(): PipelineOperation[] {
  const kinds: OperationKind[] = [
    'deblock',
    'denoise',
    'upscale',
    'faceRestore',
    'inpaint',
    'unsharp',
    'bgRemove',
    'levels',
  ];
  return kinds.map((kind, index) => {
    const operation = defaultOperation(kind, `${kind}-default-${index}`);
    if (kind === 'unsharp') return { ...operation, enabled: true };
    return operation;
  });
}

export function cloneOperations(operations: PipelineOperation[]): PipelineOperation[] {
  return operations.map((operation) => {
    if (operation.kind === 'inpaint') {
      return {
        ...operation,
        mask: {
          width: operation.mask.width,
          height: operation.mask.height,
          data: new Uint8Array(operation.mask.data),
        },
      };
    }
    if (operation.kind === 'faceRestore') {
      return { ...operation, faces: operation.faces.map((face) => ({ ...face })) };
    }
    return { ...operation };
  });
}

function hashBytes(bytes: Uint8Array): string {
  let hash = 2166136261;
  for (let index = 0; index < bytes.length; index++) {
    hash ^= bytes[index];
    hash = Math.imul(hash, 16777619);
  }
  return (hash >>> 0).toString(16);
}

function hashString(value: string): string {
  let hash = 2166136261;
  for (let index = 0; index < value.length; index++) {
    hash ^= value.charCodeAt(index);
    hash = Math.imul(hash, 16777619);
  }
  return (hash >>> 0).toString(16);
}

/** Stable-enough cache key without serializing large mask byte arrays into JSON. */
export function operationFingerprint(operation: PipelineOperation): string {
  const mask = operation.kind === 'inpaint'
    ? `${operation.mask.width}x${operation.mask.height}:${hashBytes(operation.mask.data)}`
    : null;
  const faces = operation.kind === 'faceRestore'
    ? operation.faces.map((face) => [face.id, face.x, face.y, face.width, face.height, face.enabled, face.strength])
    : null;
  return hashString(JSON.stringify({ ...operation, mask, faces }));
}

function checkCancelled(cancel?: PipelineCancel): void {
  if (cancel?.cancelled) throw new DOMException('Cancelled', 'AbortError');
}

function clamp01(value: number): number {
  return value < 0 ? 0 : value > 1 ? 1 : value;
}

/** Blend two frames, resampling the input when an upscale changed dimensions. */
export function blendFrames(input: PipelineFrame, output: PipelineFrame, blend: number): PipelineFrame {
  const amount = clamp01(blend);
  if (amount >= 1) return output;
  const resized = input.width === output.width && input.height === output.height
    ? input.data
    : bilinearResize(input.data, input.width, input.height, output.width, output.height);
  if (amount <= 0) {
    return { ...output, data: new Uint8ClampedArray(resized), backend: 'dsp', usedModel: false };
  }
  const data = new Uint8ClampedArray(output.data.length);
  for (let index = 0; index < data.length; index++) {
    data[index] = output.data[index] * amount + resized[index] * (1 - amount);
  }
  return { ...output, data };
}

interface CacheEntry {
  frame: PipelineFrame;
  bytes: number;
}

/** Small LRU with both entry-count and byte limits. */
export class PipelineCache {
  private entries = new Map<string, CacheEntry>();
  private bytes = 0;

  constructor(
    private readonly maxEntries = 5,
    private readonly maxBytes = 96 * 1024 * 1024,
  ) {}

  get(key: string): PipelineFrame | null {
    const entry = this.entries.get(key);
    if (!entry) return null;
    this.entries.delete(key);
    this.entries.set(key, entry);
    return entry.frame;
  }

  set(key: string, frame: PipelineFrame): void {
    const bytes = frame.data.byteLength;
    if (bytes > this.maxBytes) return;
    const previous = this.entries.get(key);
    if (previous) {
      this.bytes -= previous.bytes;
      this.entries.delete(key);
    }
    this.entries.set(key, { frame, bytes });
    this.bytes += bytes;
    while (this.entries.size > this.maxEntries || this.bytes > this.maxBytes) {
      const oldest = this.entries.keys().next();
      if (oldest.done) break;
      const entry = this.entries.get(oldest.value);
      if (entry) this.bytes -= entry.bytes;
      this.entries.delete(oldest.value);
    }
  }

  clear(): void {
    this.entries.clear();
    this.bytes = 0;
  }

  get size(): number {
    return this.entries.size;
  }
}

/**
 * Execute operations serially. Prefix snapshots let a final-step adjustment
 * reuse all earlier work; changing an earlier operation invalidates only its
 * suffix. Handlers must return new pixel buffers rather than mutating input.
 */
export class PipelineExecutor {
  private cache: PipelineCache;

  constructor(cache?: PipelineCache) {
    this.cache = cache ?? new PipelineCache();
  }

  clear(): void {
    this.cache.clear();
  }

  async execute(
    source: Uint8ClampedArray,
    width: number,
    height: number,
    operations: PipelineOperation[],
    runtime: PipelineRuntime,
    options: PipelineExecuteOptions,
  ): Promise<PipelineResult> {
    const started = performance.now();
    let frame: PipelineFrame = { data: source, width, height, backend: 'dsp', usedModel: false };
    let prefix = `${options.sourceKey}|`;
    const total = operations.length;

    for (let index = 0; index < total; index++) {
      checkCancelled(options.cancel);
      const operation = operations[index];
      prefix += `${operationFingerprint(operation)}|`;
      const cached = this.cache.get(prefix);
      if (cached) {
        frame = cached;
        options.onProgress?.({
          stage: `Reusing cached step ${index + 1}/${total}: ${operationLabel(operation)}`,
          step: index + 1,
          steps: total,
          cached: true,
        });
        continue;
      }
      options.onProgress?.({
        stage: `Step ${index + 1}/${total}: ${operationLabel(operation)}`,
        step: index + 1,
        steps: total,
      });
      if (operation.enabled) {
        checkCancelled(options.cancel);
        const result = await runtime.run(operation, frame);
        checkCancelled(options.cancel);
        frame = blendFrames(frame, result, operation.blend);
      }
      this.cache.set(prefix, frame);
    }
    return { ...frame, durationMs: performance.now() - started };
  }
}

export interface PipelinePreset {
  version: 1;
  name: string;
  operations: PipelineOperation[];
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function numberValue(value: unknown, fallback: number, min: number, max: number): number {
  return typeof value === 'number' && Number.isFinite(value) ? Math.min(max, Math.max(min, value)) : fallback;
}

function stringValue(value: unknown, fallback: string): string {
  return typeof value === 'string' ? value : fallback;
}

function booleanValue(value: unknown, fallback: boolean): boolean {
  return typeof value === 'boolean' ? value : fallback;
}

function parseOperation(value: unknown, index: number): PipelineOperation {
  if (!isRecord(value) || typeof value.kind !== 'string') throw new Error(`Preset operation ${index + 1} is invalid`);
  const kind = value.kind as OperationKind;
  const base = {
    id: stringValue(value.id, `${kind}-${index}`),
    enabled: booleanValue(value.enabled, false),
    blend: numberValue(value.blend, 1, 0, 1),
  };
  switch (kind) {
    case 'deblock':
      return { ...base, kind, strength: numberValue(value.strength, 0.4, 0, 1) };
    case 'denoise':
      return {
        ...base,
        kind,
        radius: numberValue(value.radius, 3, 1, 5),
        strength: numberValue(value.strength, 0.6, 0, 1),
      };
    case 'upscale':
      return {
        ...base,
        kind,
        scale: value.scale === 4 ? 4 : 2,
        useModel: booleanValue(value.useModel, true),
        postSharpen: numberValue(value.postSharpen, 0.3, 0, 1),
        tileSize: numberValue(value.tileSize, 256, 64, 512),
        overlap: numberValue(value.overlap, 16, 0, 32),
        modelId: typeof value.modelId === 'string' ? value.modelId : null,
      };
    case 'faceRestore':
      return {
        ...base,
        kind,
        faces: [],
        strength: numberValue(value.strength, 0.75, 0, 1),
        modelId: typeof value.modelId === 'string' ? value.modelId : null,
      };
    case 'inpaint':
      return {
        ...base,
        kind,
        // Image-specific brush data is deliberately not stored in presets.
        mask: emptyMask(),
        context: numberValue(value.context, 96, 0, 256),
        feather: numberValue(value.feather, 0.25, 0, 1),
        strength: numberValue(value.strength, 1, 0, 1),
        modelId: typeof value.modelId === 'string' ? value.modelId : null,
      };
    case 'unsharp':
      return {
        ...base,
        kind,
        amount: numberValue(value.amount, 0.6, 0, 3),
        radius: numberValue(value.radius, 2, 1, 8),
        threshold: numberValue(value.threshold, 12, 0, 128),
      };
    case 'bgRemove':
      return {
        ...base,
        kind,
        feather: numberValue(value.feather, 0.25, 0, 1),
        choke: numberValue(value.choke, 0, -0.5, 0.5),
        strength: numberValue(value.strength, 1, 0, 1),
        modelId: typeof value.modelId === 'string' ? value.modelId : null,
      };
    case 'levels':
      return { ...base, kind, strength: numberValue(value.strength, 0.5, 0, 1) };
    default:
      throw new Error(`Preset contains unknown operation “${kind}”`);
  }
}

/** Parse a local JSON preset and discard image-specific masks/ROIs. */
export function parsePipelinePreset(text: string, fallbackName = 'Imported preset'): PipelinePreset {
  let value: unknown;
  try {
    value = JSON.parse(text) as unknown;
  } catch {
    throw new Error('Preset is not valid JSON');
  }
  if (!isRecord(value) || !Array.isArray(value.operations)) throw new Error('Preset must contain an operations array');
  const operations = value.operations.map(parseOperation);
  return {
    version: 1,
    name: stringValue(value.name, fallbackName),
    operations,
  };
}

/** Clean JSON for portable presets; brush masks and detected faces are excluded. */
export function serializePipeline(operations: PipelineOperation[], name = 'RawRoom preset'): string {
  const preset: PipelinePreset = {
    version: 1,
    name,
    operations: cloneOperations(operations).map((operation) => {
      if (operation.kind === 'inpaint') return { ...operation, mask: emptyMask() };
      if (operation.kind === 'faceRestore') return { ...operation, faces: [] };
      return operation;
    }),
  };
  return JSON.stringify(preset, (_key, value: unknown) => {
    if (value instanceof Uint8Array || value instanceof Uint8ClampedArray) return Array.from(value);
    return value;
  }, 2);
}
