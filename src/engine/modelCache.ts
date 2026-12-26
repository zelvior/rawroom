// IndexedDB-backed ONNX model cache with streaming progress and optional
// SHA-256 verification. Model weights are cached; image pixels are never sent
// to this downloader or to any application backend.

import type { ModelEntry } from './models.config';

const DB_NAME = 'rawroom-models';
const STORE = 'models';
const DB_VERSION = 1;

function idbOpen(dbName: string): Promise<IDBDatabase> {
  return new Promise((resolve, reject) => {
    const request = indexedDB.open(dbName, DB_VERSION);
    request.onupgradeneeded = () => {
      const db = request.result;
      if (!db.objectStoreNames.contains(STORE)) db.createObjectStore(STORE);
    };
    request.onsuccess = () => resolve(request.result);
    request.onerror = () => reject(request.error ?? new Error('Failed to open IndexedDB'));
    request.onblocked = () => reject(new Error('IndexedDB model cache is blocked by another tab'));
  });
}

function idbGet(db: IDBDatabase, key: string): Promise<Blob | undefined> {
  return new Promise((resolve, reject) => {
    const tx = db.transaction(STORE, 'readonly');
    const request = tx.objectStore(STORE).get(key);
    request.onsuccess = () => resolve(request.result as Blob | undefined);
    request.onerror = () => reject(request.error);
  });
}

function idbPut(db: IDBDatabase, key: string, value: Blob): Promise<void> {
  return new Promise((resolve, reject) => {
    const tx = db.transaction(STORE, 'readwrite');
    tx.objectStore(STORE).put(value, key);
    tx.oncomplete = () => resolve();
    tx.onerror = () => reject(tx.error);
    tx.onabort = () => reject(tx.error);
  });
}

function idbDelete(db: IDBDatabase, key: string): Promise<void> {
  return new Promise((resolve, reject) => {
    const tx = db.transaction(STORE, 'readwrite');
    tx.objectStore(STORE).delete(key);
    tx.oncomplete = () => resolve();
    tx.onerror = () => reject(tx.error);
    tx.onabort = () => reject(tx.error);
  });
}

function idbKeys(db: IDBDatabase): Promise<string[]> {
  return new Promise((resolve, reject) => {
    const tx = db.transaction(STORE, 'readonly');
    const request = tx.objectStore(STORE).getAllKeys();
    request.onsuccess = () => resolve(request.result as string[]);
    request.onerror = () => reject(request.error);
  });
}

async function sha256(buffer: ArrayBuffer): Promise<string> {
  const digest = await crypto.subtle.digest('SHA-256', buffer);
  const bytes = new Uint8Array(digest);
  let hex = '';
  for (const byte of bytes) hex += byte.toString(16).padStart(2, '0');
  return hex;
}

function throwIfAborted(signal?: AbortSignal): void {
  if (signal?.aborted) throw new DOMException('Download cancelled', 'AbortError');
}

export class ModelCache {
  private dbPromise: Promise<IDBDatabase> | null = null;

  private db(): Promise<IDBDatabase> {
    if (!this.dbPromise) this.dbPromise = idbOpen(DB_NAME);
    return this.dbPromise;
  }

  async has(id: string): Promise<boolean> {
    try {
      return (await idbGet(await this.db(), id)) !== undefined;
    } catch {
      return false;
    }
  }

  async getArrayBuffer(id: string): Promise<ArrayBuffer | null> {
    const blob = await idbGet(await this.db(), id);
    return blob ? blob.arrayBuffer() : null;
  }

  async cachedIds(): Promise<string[]> {
    try {
      return await idbKeys(await this.db());
    } catch {
      return [];
    }
  }

  async clear(id: string): Promise<void> {
    await idbDelete(await this.db(), id);
  }

  /** Store a user-selected, self-hosted ONNX file without making a request. */
  async store(
    entry: ModelEntry,
    buffer: ArrayBuffer,
    signal?: AbortSignal,
    verifyChecksum = true,
  ): Promise<void> {
    if (buffer.byteLength === 0) throw new Error(`The ONNX file for ${entry.name} is empty`);
    if (buffer.byteLength > 1024 * 1024 * 1024) throw new Error(`The ONNX file for ${entry.name} exceeds the 1 GB import limit`);
    await this.storeAndVerify(entry, buffer, signal, verifyChecksum);
  }

  async clearAll(): Promise<void> {
    const ids = await this.cachedIds();
    await Promise.all(ids.map((id) => this.clear(id)));
  }

  /** Stream a model into IndexedDB and return its bytes. */
  async download(
    entry: ModelEntry,
    onProgress?: (bytes: number, total: number) => void,
    signal?: AbortSignal,
  ): Promise<ArrayBuffer> {
    if (!entry.url) throw new Error(`No download URL is configured for ${entry.name}`);
    throwIfAborted(signal);
    let response: Response;
    try {
      response = await fetch(entry.url, { signal });
    } catch (error) {
      if (signal?.aborted || (error instanceof DOMException && error.name === 'AbortError')) throw error;
      const detail = error instanceof Error ? error.message : String(error);
      throw new Error(`Could not download ${entry.name}: ${detail}`);
    }
    if (!response.ok) throw new Error(`Download failed (HTTP ${response.status}) for ${entry.name}`);
    const contentLength = Number(response.headers.get('content-length') ?? 0);
    const total = Number.isFinite(contentLength) && contentLength > 0 ? contentLength : 0;

    if (!response.body) {
      const buffer = await response.arrayBuffer();
      throwIfAborted(signal);
      onProgress?.(buffer.byteLength, buffer.byteLength);
      await this.storeAndVerify(entry, buffer, signal);
      return buffer;
    }

    const reader = response.body.getReader();
    const chunks: Uint8Array[] = [];
    let received = 0;
    for (;;) {
      throwIfAborted(signal);
      const { done, value } = await reader.read();
      if (done) break;
      if (value) {
        chunks.push(value);
        received += value.byteLength;
        // Zero total means Content-Length was unavailable; do not invent a %.
        onProgress?.(received, total);
      }
    }
    throwIfAborted(signal);
    const buffer = concat(chunks, received);
    await this.storeAndVerify(entry, buffer, signal);
    return buffer;
  }

  private async storeAndVerify(
    entry: ModelEntry,
    buffer: ArrayBuffer,
    signal?: AbortSignal,
    verifyChecksum = true,
  ): Promise<void> {
    throwIfAborted(signal);
    if (verifyChecksum && entry.checksum) {
      const actual = await sha256(buffer);
      if (actual.toLowerCase() !== entry.checksum.toLowerCase()) {
        throw new Error(`Checksum mismatch for ${entry.name}: expected ${entry.checksum}, got ${actual}`);
      }
    }
    throwIfAborted(signal);
    await idbPut(await this.db(), entry.id, new Blob([buffer], { type: 'application/octet-stream' }));
  }
}

function concat(chunks: Uint8Array[], total: number): ArrayBuffer {
  const output = new Uint8Array(total);
  let offset = 0;
  for (const chunk of chunks) {
    output.set(chunk, offset);
    offset += chunk.byteLength;
  }
  return output.buffer;
}

/** Shared singleton used by both the worker and the main-thread Model Manager. */
export const modelCache = new ModelCache();
