// Export UI helpers. Pixel encoding happens in processor.worker.ts; this module
// only requests Blobs, reports their real sizes, and creates the download.

import type { WorkerClient } from '../engine/workerClient';
import type { ExportParams, ImageFormat } from '../engine/protocol';

export type ExportFormat = ImageFormat;
export type ExportOptions = ExportParams;

function copyBuffer(data: Uint8ClampedArray): ArrayBuffer {
  const buffer = new ArrayBuffer(data.byteLength);
  new Uint8ClampedArray(buffer).set(data);
  return buffer;
}

function encodeWithWorker(
  client: WorkerClient,
  data: Uint8ClampedArray,
  width: number,
  height: number,
  options: ExportOptions,
): Promise<Blob> {
  return new Promise((resolve, reject) => {
    const buffer = copyBuffer(data);
    try {
      client.encode({ width, height, buffer }, options, {
        onResult: resolve,
        onError: (message, _fatal, cancelled) => reject(new Error(cancelled ? 'Export cancelled' : message)),
      });
    } catch (error) {
      reject(error instanceof Error ? error : new Error('Could not start export encoding'));
    }
  });
}

/** Encode once in the worker to obtain the actual byte size before download. */
export async function estimateSize(
  data: Uint8ClampedArray,
  width: number,
  height: number,
  options: ExportOptions,
  client: WorkerClient,
): Promise<number> {
  const blob = await encodeWithWorker(client, data, width, height, options);
  return blob.size;
}

export function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

export async function exportImage(
  data: Uint8ClampedArray,
  width: number,
  height: number,
  options: ExportOptions,
  client: WorkerClient,
  filenameBase = 'rawroom-export',
): Promise<Blob> {
  const blob = await encodeWithWorker(client, data, width, height, options);
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement('a');
  anchor.href = url;
  anchor.download = `${filenameBase}.${options.format}`;
  document.body.append(anchor);
  anchor.click();
  anchor.remove();
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
  return blob;
}
