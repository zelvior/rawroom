// Optional, explicitly enabled localhost companion bridge.
//
// JSON contract:
//   GET  /health
//   POST /process
//     {
//       "source": { "width": 640, "height": 480, "dataBase64": "..." },
//       "pipelineJson": "[{\"kind\":\"unsharp\",...}]"
//     }
//   Response:
//     {
//       "width": 640, "height": 480, "dataBase64": "...",
//       "backend": "cuda", "durationMs": 123.4, "usedModel": true
//     }
//
// pipelineJson is a JSON array of PipelineOperation objects. For an inpaint
// operation, mask.data is replaced by mask.dataBase64. No image data is sent
// until process() is called after the user enables companion mode.

import type { Backend, TransferImage } from './protocol';
import type { PipelineOperation } from './pipeline';

export interface CompanionHealth {
  ok: boolean;
  status: string;
}

export interface CompanionProcessResult {
  width: number;
  height: number;
  data: Uint8ClampedArray;
  backend: string;
  durationMs: number;
  usedModel: boolean;
}

interface CompanionResponse {
  width: unknown;
  height: unknown;
  dataBase64: unknown;
  backend: unknown;
  durationMs: unknown;
  usedModel: unknown;
}

export function bytesToBase64(bytes: Uint8Array): string {
  let binary = '';
  const chunk = 0x8000;
  for (let offset = 0; offset < bytes.length; offset += chunk) {
    binary += String.fromCharCode(...bytes.subarray(offset, Math.min(offset + chunk, bytes.length)));
  }
  return btoa(binary);
}

export function base64ToBytes(value: string): Uint8Array {
  const binary = atob(value);
  const output = new Uint8Array(binary.length);
  for (let index = 0; index < binary.length; index++) output[index] = binary.charCodeAt(index);
  return output;
}

/** Only loopback HTTP endpoints are accepted; external URLs are rejected. */
export function localEndpoint(input: string): string {
  let url: URL;
  try {
    url = new URL(input.trim());
  } catch {
    throw new Error('Enter a complete localhost endpoint, for example http://127.0.0.1:8000');
  }
  const hostname = url.hostname.toLowerCase();
  if (
    url.protocol !== 'http:' ||
    (hostname !== '127.0.0.1' && hostname !== 'localhost' && hostname !== '[::1]') ||
    url.username ||
    url.password ||
    (url.pathname !== '/' && url.pathname !== '') ||
    url.search ||
    url.hash
  ) {
    throw new Error('Companion endpoints must use http://127.0.0.1, http://localhost, or http://[::1] with no path');
  }
  return url.origin;
}

export function serializeCompanionPipeline(operations: PipelineOperation[]): string {
  const serialized = operations.map((operation) => {
    if (operation.kind !== 'inpaint') return operation;
    return {
      ...operation,
      mask: {
        width: operation.mask.width,
        height: operation.mask.height,
        dataBase64: bytesToBase64(operation.mask.data),
      },
    };
  });
  return JSON.stringify(serialized);
}

export class LocalBridge {
  enabled = false;
  endpoint = 'http://127.0.0.1:8000';

  configure(enabled: boolean, endpoint: string): void {
    this.endpoint = localEndpoint(endpoint);
    this.enabled = enabled;
  }

  private origin(): string {
    if (!this.enabled) throw new Error('Enable Local Companion execution mode first');
    return localEndpoint(this.endpoint);
  }

  async probe(signal?: AbortSignal): Promise<CompanionHealth> {
    const origin = this.origin();
    let response: Response;
    try {
      response = await fetch(`${origin}/health`, { signal, headers: { Accept: 'application/json' } });
    } catch (error) {
      if (signal?.aborted) throw error;
      throw new Error(`Companion health check failed: ${error instanceof Error ? error.message : String(error)}`);
    }
    if (!response.ok) throw new Error(`Companion health check returned HTTP ${response.status}`);
    let status = 'Healthy';
    try {
      const body = (await response.json()) as unknown;
      if (typeof body === 'object' && body !== null && 'status' in body && typeof body.status === 'string') {
        status = body.status;
      }
    } catch {
      // A healthy HTTP response is sufficient; status text is optional.
    }
    return { ok: true, status };
  }

  async process(
    source: TransferImage,
    operations: PipelineOperation[],
    signal?: AbortSignal,
  ): Promise<CompanionProcessResult> {
    const origin = this.origin();
    if (source.buffer.byteLength !== source.width * source.height * 4) {
      throw new Error('Companion source buffer has an invalid length');
    }
    const request = {
      source: {
        width: source.width,
        height: source.height,
        dataBase64: bytesToBase64(new Uint8Array(source.buffer)),
      },
      pipelineJson: serializeCompanionPipeline(operations),
    };
    let response: Response;
    try {
      response = await fetch(`${origin}/process`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', Accept: 'application/json' },
        body: JSON.stringify(request),
        signal,
      });
    } catch (error) {
      if (signal?.aborted) throw error;
      throw new Error(`Companion request failed: ${error instanceof Error ? error.message : String(error)}`);
    }
    if (!response.ok) throw new Error(`Companion process returned HTTP ${response.status}`);
    const body = (await response.json()) as CompanionResponse;
    if (
      typeof body.width !== 'number' ||
      typeof body.height !== 'number' ||
      typeof body.dataBase64 !== 'string' ||
      typeof body.backend !== 'string' ||
      typeof body.durationMs !== 'number' ||
      typeof body.usedModel !== 'boolean'
    ) {
      throw new Error('Companion returned an invalid process response');
    }
    const bytes = base64ToBytes(body.dataBase64);
    if (bytes.length !== body.width * body.height * 4) throw new Error('Companion returned an invalid pixel buffer');
    return {
      width: body.width,
      height: body.height,
      data: new Uint8ClampedArray(bytes),
      backend: body.backend as Backend | string,
      durationMs: body.durationMs,
      usedModel: body.usedModel,
    };
  }
}
