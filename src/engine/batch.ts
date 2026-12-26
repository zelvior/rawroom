// Sequential batch queue and a dependency-free ZIP writer.
// ZIP entries use the store method; encoded image bytes are not recompressed.

import type { ExportParams, ImageFormat } from './protocol';

export interface BatchFileInput {
  id: string;
  name: string;
  file: File;
}

export type BatchItemStatus = 'queued' | 'processing' | 'done' | 'failed' | 'cancelled';

export interface BatchItemResult {
  id: string;
  name: string;
  status: 'done' | 'failed';
  message?: string;
  size?: number;
}

export interface ZipEntry {
  name: string;
  data: Uint8Array;
}

/** A small sequential queue. The handler is awaited before the next item. */
export class BatchQueue<T> {
  private items: T[] = [];
  private cancelled = false;

  add(items: T[]): void {
    this.items.push(...items);
  }

  cancel(): void {
    this.cancelled = true;
  }

  async run(handler: (item: T, index: number) => Promise<void>): Promise<void> {
    for (let index = 0; index < this.items.length; index++) {
      if (this.cancelled) return;
      await handler(this.items[index], index);
    }
  }

  get length(): number {
    return this.items.length;
  }
}

const CRC_TABLE = (() => {
  const table = new Uint32Array(256);
  for (let index = 0; index < 256; index++) {
    let value = index;
    for (let bit = 0; bit < 8; bit++) value = value & 1 ? 0xedb88320 ^ (value >>> 1) : value >>> 1;
    table[index] = value >>> 0;
  }
  return table;
})();

function crc32(data: Uint8Array): number {
  let crc = 0xffffffff;
  for (let index = 0; index < data.length; index++) crc = CRC_TABLE[(crc ^ data[index]) & 0xff] ^ (crc >>> 8);
  return (crc ^ 0xffffffff) >>> 0;
}

function write16(view: DataView, offset: number, value: number): void {
  view.setUint16(offset, value, true);
}

function write32(view: DataView, offset: number, value: number): void {
  view.setUint32(offset, value >>> 0, true);
}

function dosDateTime(date: Date): { time: number; date: number } {
  const year = Math.max(1980, date.getFullYear());
  return {
    time: (date.getHours() << 11) | (date.getMinutes() << 5) | Math.floor(date.getSeconds() / 2),
    date: ((year - 1980) << 9) | ((date.getMonth() + 1) << 5) | date.getDate(),
  };
}

/**
 * Create a valid ZIP archive without compression or external dependencies.
 * Names are UTF-8 and sizes are checked before allocating the final buffer.
 */
export function createZip(entries: ZipEntry[]): ArrayBuffer {
  const encoder = new TextEncoder();
  const named = entries.map((entry) => ({ ...entry, encodedName: encoder.encode(entry.name) }));
  const timestamp = dosDateTime(new Date());
  let localSize = 0;
  let centralSize = 0;
  for (const entry of named) {
    if (entry.data.byteLength > 0xffffffff || entry.encodedName.byteLength > 0xffff) {
      throw new Error(`ZIP entry is too large: ${entry.name}`);
    }
    localSize += 30 + entry.encodedName.byteLength + entry.data.byteLength;
    centralSize += 46 + entry.encodedName.byteLength;
  }
  if (localSize + centralSize + 22 > 0xffffffff) throw new Error('ZIP archive exceeds the 4 GB limit');

  const output = new Uint8Array(localSize + centralSize + 22);
  const view = new DataView(output.buffer);
  const centralOffsets: number[] = [];
  let offset = 0;
  for (const entry of named) {
    const crc = crc32(entry.data);
    centralOffsets.push(offset);
    write32(view, offset, 0x04034b50);
    write16(view, offset + 4, 20);
    write16(view, offset + 6, 0x0800);
    write16(view, offset + 8, 0);
    write16(view, offset + 10, timestamp.time);
    write16(view, offset + 12, timestamp.date);
    write32(view, offset + 14, crc);
    write32(view, offset + 18, entry.data.byteLength);
    write32(view, offset + 22, entry.data.byteLength);
    write16(view, offset + 26, entry.encodedName.byteLength);
    write16(view, offset + 28, 0);
    output.set(entry.encodedName, offset + 30);
    output.set(entry.data, offset + 30 + entry.encodedName.byteLength);
    offset += 30 + entry.encodedName.byteLength + entry.data.byteLength;
  }

  const centralStart = offset;
  for (let index = 0; index < named.length; index++) {
    const entry = named[index];
    write32(view, offset, 0x02014b50);
    write16(view, offset + 4, 20);
    write16(view, offset + 6, 20);
    write16(view, offset + 8, 0x0800);
    write16(view, offset + 10, 0);
    write16(view, offset + 12, timestamp.time);
    write16(view, offset + 14, timestamp.date);
    write32(view, offset + 16, crc32(entry.data));
    write32(view, offset + 20, entry.data.byteLength);
    write32(view, offset + 24, entry.data.byteLength);
    write16(view, offset + 28, entry.encodedName.byteLength);
    write16(view, offset + 30, 0);
    write16(view, offset + 32, 0);
    write16(view, offset + 34, 0);
    write16(view, offset + 36, 0);
    write32(view, offset + 38, 0);
    write32(view, offset + 42, centralOffsets[index]);
    output.set(entry.encodedName, offset + 46);
    offset += 46 + entry.encodedName.byteLength;
  }

  write32(view, offset, 0x06054b50);
  write16(view, offset + 4, 0);
  write16(view, offset + 6, 0);
  write16(view, offset + 8, named.length);
  write16(view, offset + 10, named.length);
  write32(view, offset + 12, centralSize);
  write32(view, offset + 16, centralStart);
  write16(view, offset + 20, 0);
  return output.buffer;
}

export function extensionForFormat(format: ImageFormat): string {
  return format === 'jpeg' ? 'jpg' : format;
}

/** Preserve the original basename and append a user-configurable suffix. */
export function batchOutputName(originalName: string, suffix: string, format: ImageFormat): string {
  const basename = originalName.split(/[\\/]/).pop() ?? 'image';
  const withoutExtension = basename.replace(/\.[^.]+$/, '') || 'image';
  const safeBase = withoutExtension.replace(/[^a-z0-9_-]/gi, '_');
  const safeSuffix = suffix.replace(/[^a-z0-9_-]/gi, '_');
  return `${safeBase}${safeSuffix}.${extensionForFormat(format)}`;
}

export function exportMime(format: ExportParams['format']): string {
  if (format === 'jpeg') return 'image/jpeg';
  if (format === 'webp') return 'image/webp';
  if (format === 'avif') return 'image/avif';
  return 'image/png';
}
