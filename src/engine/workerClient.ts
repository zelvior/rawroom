// Main-thread client for the processing/export/batch worker. Each job kind has
// an independent handle; the worker queue keeps actual execution sequential.

import type {
  Backend,
  ExportParams,
  ProcessParams,
  TransferImage,
  WorkerRequest,
  WorkerResponse,
} from './protocol';
import type { PipelineOperation } from './pipeline';
import type { BatchFileInput, BatchItemResult } from './batch';
import type { FaceBox } from './faceRestore';

export interface ProcessResult {
  width: number;
  height: number;
  buffer: ArrayBuffer;
  backend: Backend | string;
  durationMs: number;
  usedModel: boolean;
}

export interface ProgressInfo {
  step?: number;
  steps?: number;
  cached?: boolean;
}

export interface ProcessCallbacks {
  onProgress?: (
    stage: string,
    done?: number,
    total?: number,
    bytes?: number,
    bytesTotal?: number,
    info?: ProgressInfo,
  ) => void;
  onResult?: (result: ProcessResult) => void;
  onError?: (message: string, fatal?: boolean, cancelled?: boolean) => void;
}

export interface ExportCallbacks {
  onResult?: (blob: Blob) => void;
  onError?: (message: string, fatal?: boolean, cancelled?: boolean) => void;
}

export interface BatchCallbacks {
  onProgress?: (
    fileIndex: number,
    fileName: string,
    status: 'processing' | 'done' | 'failed',
    step?: number,
    steps?: number,
    message?: string,
  ) => void;
  onResult?: (zip: ArrayBuffer | null, items: BatchItemResult[]) => void;
  onError?: (message: string, fatal?: boolean, cancelled?: boolean) => void;
}

export interface DetectCallbacks {
  onResult?: (faces: FaceBox[]) => void;
  onError?: (message: string, fatal?: boolean, cancelled?: boolean) => void;
}

export interface ReadyInfo {
  webgpu: boolean;
  wasmThreads: boolean;
}

type JobKind = 'process' | 'pipeline' | 'export' | 'batch' | 'detectFaces';
type JobEntry =
  | { kind: 'process' | 'pipeline'; callbacks: ProcessCallbacks }
  | { kind: 'export'; callbacks: ExportCallbacks }
  | { kind: 'batch'; callbacks: BatchCallbacks }
  | { kind: 'detectFaces'; callbacks: DetectCallbacks };

export class WorkerClient {
  private worker: Worker;
  private nextId = 1;
  private ids = new Map<JobKind, number>();
  private jobs = new Map<number, JobEntry>();
  private readyCallback: ((info: ReadyInfo) => void) | null = null;

  constructor() {
    this.worker = new Worker(new URL('../workers/processor.worker.ts', import.meta.url), { type: 'module' });
    this.worker.onmessage = (event: MessageEvent<WorkerResponse>) => this.handle(event.data);
    this.worker.onerror = (event) => {
      const message = event.message || 'The processing worker stopped unexpectedly';
      for (const [id, entry] of this.jobs) {
        entry.callbacks.onError?.(message, true);
        this.jobs.delete(id);
        this.ids.delete(entry.kind === 'process' ? 'process' : entry.kind);
      }
      this.ids.clear();
    };
  }

  get busy(): boolean {
    return this.ids.size > 0;
  }

  init(callback: (info: ReadyInfo) => void): void {
    this.readyCallback = callback;
    this.worker.postMessage({ id: 0, kind: 'init' } satisfies WorkerRequest);
  }

  process(source: TransferImage, params: ProcessParams, outMax: number, callbacks: ProcessCallbacks): number {
    return this.start('process', { id: 0, kind: 'process', source, params, outMax } as WorkerRequest, callbacks);
  }

  pipeline(
    source: TransferImage,
    operations: PipelineOperation[],
    sourceKey: string,
    outMax: number,
    callbacks: ProcessCallbacks,
  ): number {
    const request: WorkerRequest = { id: 0, kind: 'pipeline', source, operations, sourceKey, outMax };
    return this.start('pipeline', request, callbacks);
  }

  encode(source: TransferImage, params: ExportParams, callbacks: ExportCallbacks): number {
    const request: WorkerRequest = { id: 0, kind: 'export', source, params };
    return this.start('export', request, callbacks);
  }

  batch(
    files: BatchFileInput[],
    operations: PipelineOperation[],
    exportOptions: ExportParams,
    suffix: string,
    outMax: number,
    callbacks: BatchCallbacks,
  ): number {
    const request: WorkerRequest = {
      id: 0,
      kind: 'batch',
      files,
      operations,
      export: exportOptions,
      suffix,
      outMax,
    };
    return this.start('batch', request, callbacks);
  }

  detectFaces(source: TransferImage, modelId: string | null, callbacks: DetectCallbacks): number {
    const request: WorkerRequest = { id: 0, kind: 'detectFaces', source, modelId };
    return this.start('detectFaces', request, callbacks);
  }

  cancel(kind?: JobKind): void {
    if (kind) {
      this.cancelKind(kind);
      return;
    }
    for (const jobKind of [...this.ids.keys()]) this.cancelKind(jobKind);
  }

  dispose(): void {
    this.cancel();
    this.worker.terminate();
  }

  private start(kind: JobKind, request: WorkerRequest, callbacks: ProcessCallbacks | ExportCallbacks | BatchCallbacks | DetectCallbacks): number {
    this.cancel(kind);
    const id = this.nextId++;
    const withId = { ...request, id } as WorkerRequest;
    let entry: JobEntry;
    if (kind === 'process' || kind === 'pipeline') entry = { kind, callbacks: callbacks as ProcessCallbacks };
    else if (kind === 'export') entry = { kind, callbacks: callbacks as ExportCallbacks };
    else if (kind === 'batch') entry = { kind, callbacks: callbacks as BatchCallbacks };
    else entry = { kind, callbacks: callbacks as DetectCallbacks };
    this.ids.set(kind, id);
    this.jobs.set(id, entry);
    const transfer = 'source' in withId ? [withId.source.buffer] : undefined;
    try {
      if (transfer) this.worker.postMessage(withId, transfer);
      else this.worker.postMessage(withId);
    } catch (error) {
      this.jobs.delete(id);
      this.ids.delete(kind);
      callbacks.onError?.(error instanceof Error ? error.message : 'Could not start worker job', true);
    }
    return id;
  }

  private cancelKind(kind: JobKind): void {
    const id = this.ids.get(kind);
    if (id === undefined) return;
    this.worker.postMessage({ id, kind: 'cancel' } satisfies WorkerRequest);
    const entry = this.jobs.get(id);
    entry?.callbacks.onError?.('Cancelled', false, true);
    this.jobs.delete(id);
    this.ids.delete(kind);
  }

  private handle(message: WorkerResponse): void {
    if (message.type === 'ready') {
      if (message.id === -1 || message.id === 0) {
        this.readyCallback?.({ webgpu: message.webgpu, wasmThreads: message.wasmThreads });
      }
      return;
    }
    const entry = this.jobs.get(message.id);
    if (!entry) return;
    if (this.ids.get(entry.kind === 'process' ? 'process' : entry.kind) !== message.id) return;

    if (message.type === 'progress') {
      if (entry.kind === 'process' || entry.kind === 'pipeline') {
        entry.callbacks.onProgress?.(
          message.stage,
          message.done,
          message.total,
          message.bytes,
          message.bytesTotal,
          { step: message.step, steps: message.steps, cached: message.cached },
        );
      }
      return;
    }
    if (message.type === 'batchProgress') {
      if (entry.kind === 'batch') {
        entry.callbacks.onProgress?.(
          message.fileIndex,
          message.fileName,
          message.status,
          message.step,
          message.steps,
          message.message,
        );
      }
      return;
    }

    this.jobs.delete(message.id);
    this.ids.delete(entry.kind === 'process' ? 'process' : entry.kind);
    if (message.type === 'result' && (entry.kind === 'process' || entry.kind === 'pipeline')) {
      entry.callbacks.onResult?.({
        width: message.width,
        height: message.height,
        buffer: message.buffer,
        backend: message.backend,
        durationMs: message.durationMs,
        usedModel: message.usedModel,
      });
    } else if (message.type === 'exportResult' && entry.kind === 'export') {
      entry.callbacks.onResult?.(new Blob([message.buffer], { type: message.mimeType }));
    } else if (message.type === 'batchResult' && entry.kind === 'batch') {
      entry.callbacks.onResult?.(message.zip, message.items);
    } else if (message.type === 'faces' && entry.kind === 'detectFaces') {
      entry.callbacks.onResult?.(message.faces);
    } else if (message.type === 'error') {
      entry.callbacks.onError?.(message.message, message.fatal, message.cancelled);
    }
  }
}
