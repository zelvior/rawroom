/// <reference lib="webworker" />

import * as ort from 'onnxruntime-web';
import { getModel, type ModelEntry } from '../engine/models.config';
import { modelCache } from '../engine/modelCache';
import { autoLevels, bilateralDenoise, deblock, unsharpMask } from '../engine/dsp';
import { runUpscale, bilinearResize, type ONNXUpscaler } from '../engine/upscale';
import { runBgRemove, type SegmentationModel } from '../engine/bgRemove';
import {
  resizeMask,
  runInpaint,
  type InpaintModel,
} from '../engine/inpaint';
import {
  detectorBoxes,
  runFaceRestore,
  type FaceBox,
  type FaceDetector,
  type FaceRestoreModel,
} from '../engine/faceRestore';
import { decodeYuNet, type YuNetTensor } from '../engine/yunet';
import { resizeChw, rgbaFromChw } from '../engine/tensor';
import {
  PipelineExecutor,
  type PipelineFrame,
  type PipelineOperation,
  type PipelineRuntime,
} from '../engine/pipeline';
import {
  BatchQueue,
  batchOutputName,
  createZip,
  exportMime,
  type BatchFileInput,
  type BatchItemResult,
  type ZipEntry,
} from '../engine/batch';
import type {
  Backend,
  ExportParams,
  WorkerRequest,
  WorkerResponse,
  UpscaleParams,
  BgRemoveParams,
  TransferImage,
} from '../engine/protocol';

type ProcessRequest = Extract<WorkerRequest, { kind: 'process' }>;
type PipelineRequest = Extract<WorkerRequest, { kind: 'pipeline' }>;
type BatchRequest = Extract<WorkerRequest, { kind: 'batch' }>;
type ExportRequest = Extract<WorkerRequest, { kind: 'export' }>;
type DetectRequest = Extract<WorkerRequest, { kind: 'detectFaces' }>;
type JobRequest = ProcessRequest | PipelineRequest | BatchRequest | ExportRequest | DetectRequest;
type ModelBackend = Exclude<Backend, 'dsp'>;

interface JobToken {
  id: number;
  cancelled: boolean;
  controller: AbortController;
}

interface QueuedJob {
  request: JobRequest;
  token: JobToken;
}

interface SessionHandle {
  session: ort.InferenceSession;
  buffer: ArrayBuffer;
  backend: ModelBackend;
}

interface ResolvedModel<T> {
  model: T;
  backend: ModelBackend;
}

interface EncodedFrame {
  buffer: ArrayBuffer;
  mimeType: string;
  size: number;
}

const ctx = self as unknown as DedicatedWorkerGlobalScope;
const webgpuSupported = typeof navigator !== 'undefined' && 'gpu' in navigator;
const threadsSupported = typeof globalThis.crossOriginIsolated !== 'undefined' && globalThis.crossOriginIsolated;
const wasmThreads = threadsSupported ? Math.max(1, Math.min(4, navigator.hardwareConcurrency || 1)) : 1;

const workerUrl = new URL(self.location.href);
const assetUrl = workerUrl.pathname.includes('/src/workers/')
  ? new URL('/ort-wasm/', workerUrl.origin)
  : new URL('../ort-wasm/', workerUrl);
ort.env.wasm.wasmPaths = assetUrl.href;
ort.env.wasm.numThreads = wasmThreads;

const sessionCache = new Map<string, SessionHandle>();
const pipelineExecutor = new PipelineExecutor();
const queue: QueuedJob[] = [];
let activeJob: QueuedJob | null = null;

function post(message: WorkerResponse, transfer?: Transferable[]): void {
  if (transfer && transfer.length > 0) ctx.postMessage(message, transfer);
  else ctx.postMessage(message);
}

function readyMessage(id: number): WorkerResponse {
  return { id, type: 'ready', backend: 'dsp', webgpu: webgpuSupported, wasmThreads: wasmThreads > 1 };
}

function throwIfCancelled(token: JobToken): void {
  if (token.cancelled) throw new DOMException('Cancelled', 'AbortError');
}

function copyBuffer(buffer: ArrayBuffer, byteOffset = 0, byteLength = buffer.byteLength - byteOffset): ArrayBuffer {
  const output = new ArrayBuffer(byteLength);
  new Uint8Array(output).set(new Uint8Array(buffer, byteOffset, byteLength));
  return output;
}

async function createSession(buffer: ArrayBuffer, preferWebGPU: boolean): Promise<SessionHandle> {
  if (preferWebGPU) {
    try {
      const session = await ort.InferenceSession.create(buffer, {
        executionProviders: ['webgpu'],
        graphOptimizationLevel: 'all',
      });
      return { session, buffer, backend: 'webgpu' };
    } catch {
      // Try WASM when WebGPU is present but lacks a required operator/device.
    }
  }
  const session = await ort.InferenceSession.create(buffer, {
    executionProviders: ['wasm'],
    graphOptimizationLevel: 'all',
    enableMemPattern: true,
  });
  return { session, buffer, backend: 'wasm' };
}

async function getSession(entry: ModelEntry, token: JobToken): Promise<SessionHandle> {
  const cached = sessionCache.get(entry.id);
  if (cached) return cached;
  throwIfCancelled(token);
  let buffer = await modelCache.getArrayBuffer(entry.id);
  if (!buffer) {
    if (!entry.url) throw new Error(`${entry.name} is not cached; import a local ONNX file first`);
    buffer = await modelCache.download(
      entry,
      (bytes, total) => {
        if (!token.cancelled) {
          post({
            id: token.id,
            type: 'progress',
            stage: `Downloading ${entry.name}`,
            bytes,
            bytesTotal: total,
          });
        }
      },
      token.controller.signal,
    );
  }
  throwIfCancelled(token);
  const handle = await createSession(buffer, webgpuSupported);
  sessionCache.set(entry.id, handle);
  return handle;
}

async function resolveSession(entry: ModelEntry, token: JobToken): Promise<SessionHandle | null> {
  try {
    return await getSession(entry, token);
  } catch (error) {
    throwIfCancelled(token);
    if (error instanceof DOMException && error.name === 'AbortError') throw error;
    // A cached but incompatible model must not disable the zero-download path.
    return null;
  }
}

async function runSession(
  entry: ModelEntry,
  handle: SessionHandle,
  feeds: Record<string, ort.Tensor>,
  token: JobToken,
): Promise<ort.InferenceSession.OnnxValueMapType> {
  throwIfCancelled(token);
  try {
    return await handle.session.run(feeds);
  } catch (error) {
    throwIfCancelled(token);
    if (handle.backend !== 'webgpu') throw error;
    const replacement = await createSession(handle.buffer, false);
    const previous = handle.session;
    handle.session = replacement.session;
    handle.backend = 'wasm';
    sessionCache.set(entry.id, handle);
    await previous.release().catch(() => undefined);
    return await handle.session.run(feeds);
  }
}

function normalization(range: '0..1' | '-1..1' | '0..255'): { scale: number; offset: number } {
  if (range === '0..1') return { scale: 1 / 255, offset: 0 };
  if (range === '-1..1') return { scale: 2 / 255, offset: -1 };
  return { scale: 1, offset: 0 };
}

async function floatData(tensor: ort.Tensor): Promise<Float32Array> {
  const data = await tensor.getData();
  if (data instanceof Float32Array) return data;
  throw new Error(`Model output must be float32, received ${tensor.type}`);
}

function disposeSessionValues(output: ort.InferenceSession.OnnxValueMapType | undefined): void {
  if (!output) return;
  for (const value of Object.values(output)) if (value instanceof ort.Tensor) value.dispose();
}

async function extractUpscaleOutput(
  tensor: ort.Tensor,
  tileWidth: number,
  tileHeight: number,
  scale: number,
): Promise<Float32Array> {
  const data = await floatData(tensor);
  const dims = tensor.dims;
  if (dims.length < 3) throw new Error('Upscale model output must have spatial dimensions');
  const outputH = dims[dims.length - 2];
  const outputW = dims[dims.length - 1];
  const channels = dims.length >= 4 ? dims[dims.length - 3] : 3;
  if (channels < 3 || outputW < 1 || outputH < 1) throw new Error('Upscale model returned an invalid shape');
  const sourcePlane = outputW * outputH;
  if (data.length < channels * sourcePlane) throw new Error('Upscale model returned insufficient data');

  const destW = tileWidth * scale;
  const destH = tileHeight * scale;
  const destPlane = destW * destH;
  const result = new Float32Array(destPlane * 3);
  const crop = outputW >= destW && outputH >= destH;
  for (let channel = 0; channel < 3; channel++) {
    for (let y = 0; y < destH; y++) {
      const sourceY = crop ? y : Math.min(outputH - 1, Math.floor((y * outputH) / destH));
      for (let x = 0; x < destW; x++) {
        const sourceX = crop ? x : Math.min(outputW - 1, Math.floor((x * outputW) / destW));
        result[channel * destPlane + y * destW + x] =
          data[channel * sourcePlane + sourceY * outputW + sourceX];
      }
    }
  }
  return result;
}

function makeUpscaler(handle: SessionHandle, entry: ModelEntry, token: JobToken): ONNXUpscaler {
  const scale = entry.scale ?? 2;
  const fixedSize = entry.inputSize;
  return {
    scale,
    inputSize: fixedSize,
    inputRange: entry.inputRange,
    outputRange: entry.outputRange,
    async infer(chw, tw, th) {
      throwIfCancelled(token);
      const paddedW = Math.ceil(tw / scale) * scale;
      const paddedH = Math.ceil(th / scale) * scale;
      let input = chw;
      if (paddedW !== tw || paddedH !== th) {
        input = new Float32Array(3 * paddedW * paddedH);
        const sourcePlane = tw * th;
        const paddedPlane = paddedW * paddedH;
        for (let channel = 0; channel < 3; channel++) {
          for (let y = 0; y < paddedH; y++) {
            const sourceY = Math.min(th - 1, y);
            for (let x = 0; x < paddedW; x++) {
              const sourceX = Math.min(tw - 1, x);
              input[channel * paddedPlane + y * paddedW + x] =
                chw[channel * sourcePlane + sourceY * tw + sourceX];
            }
          }
        }
      }
      let inputWidth = paddedW;
      let inputHeight = paddedH;
      if (fixedSize && (inputWidth !== fixedSize || inputHeight !== fixedSize)) {
        input = resizeChw(input, inputWidth, inputHeight, fixedSize, fixedSize);
        inputWidth = fixedSize;
        inputHeight = fixedSize;
      }
      const tensor = new ort.Tensor('float32', input, [1, 3, inputHeight, inputWidth]);
      const feeds: Record<string, ort.Tensor> = { [handle.session.inputNames[0]]: tensor };
      let output: ort.InferenceSession.OnnxValueMapType | undefined;
      try {
        output = await runSession(entry, handle, feeds, token);
        const outputTensor = output[handle.session.outputNames[0]];
        if (!outputTensor) throw new Error('Upscale model did not return its declared output');
        const extracted = await extractUpscaleOutput(outputTensor, inputWidth, inputHeight, scale);
        const outputWidth = inputWidth * scale;
        const outputHeight = inputHeight * scale;
        return resizeChw(extracted, outputWidth, outputHeight, tw * scale, th * scale);
      } finally {
        tensor.dispose();
        disposeSessionValues(output);
      }
    },
  };
}

function makeSegmenter(handle: SessionHandle, entry: ModelEntry, token: JobToken): SegmentationModel {
  const size = entry.inputSize ?? 320;
  return {
    inputSize: size,
    async infer(src, w, h) {
      throwIfCancelled(token);
      const resized = bilinearResize(src, w, h, size, size);
      const input = new Float32Array(3 * size * size);
      const { scale, offset } = normalization(entry.inputRange);
      const plane = size * size;
      for (let index = 0; index < plane; index++) {
        const source = index * 4;
        input[index] = resized[source] * scale + offset;
        input[plane + index] = resized[source + 1] * scale + offset;
        input[2 * plane + index] = resized[source + 2] * scale + offset;
      }
      const tensor = new ort.Tensor('float32', input, [1, 3, size, size]);
      const feeds: Record<string, ort.Tensor> = { [handle.session.inputNames[0]]: tensor };
      let output: ort.InferenceSession.OnnxValueMapType | undefined;
      try {
        output = await runSession(entry, handle, feeds, token);
        const outputTensor = output[handle.session.outputNames[0]];
        if (!outputTensor) throw new Error('Segmentation model did not return its declared output');
        const data = await floatData(outputTensor);
        const dims = outputTensor.dims;
        if (dims.length < 2) throw new Error('Segmentation output must have spatial dimensions');
        const maskH = dims[dims.length - 2];
        const maskW = dims[dims.length - 1];
        const channels = dims.length >= 3 ? dims[dims.length - 3] : 1;
        const planeOut = maskW * maskH;
        if (channels < 1 || data.length < planeOut * channels) throw new Error('Segmentation model returned an invalid shape');
        const mask = new Float32Array(planeOut);
        let needsSigmoid = false;
        for (let index = 0; index < planeOut; index++) {
          const value = data[index];
          mask[index] = value;
          if (value < 0 || value > 1) needsSigmoid = true;
        }
        for (let index = 0; index < planeOut; index++) {
          const value = needsSigmoid ? 1 / (1 + Math.exp(-mask[index])) : mask[index];
          mask[index] = Math.min(1, Math.max(0, value));
        }
        return { mask, maskW, maskH };
      } finally {
        tensor.dispose();
        disposeSessionValues(output);
      }
    },
  };
}

function modelInput(
  source: Uint8ClampedArray,
  mask: Uint8Array | null,
  width: number,
  height: number,
  range: '0..1' | '-1..1' | '0..255',
  channels: 3 | 4,
): { data: Float32Array; dims: number[] } {
  const { scale, offset } = normalization(range);
  const plane = width * height;
  const data = new Float32Array(plane * channels);
  for (let index = 0; index < plane; index++) {
    const pixel = index * 4;
    data[index] = source[pixel] * scale + offset;
    data[plane + index] = source[pixel + 1] * scale + offset;
    data[2 * plane + index] = source[pixel + 2] * scale + offset;
    if (channels === 4 && mask) data[3 * plane + index] = mask[index] / 255;
  }
  return { data, dims: [1, channels, height, width] };
}

function makeInpainter(handle: SessionHandle, entry: ModelEntry, token: JobToken): InpaintModel {
  const size = entry.inputSize ?? 512;
  return {
    inputSize: size,
    async infer(source, mask, width, height) {
      throwIfCancelled(token);
      const resizedSource = width === size && height === size
        ? source
        : bilinearResize(source, width, height, size, size);
      const resizedMask = resizeMask({ width, height, data: mask }, size, size);
      const inputNames = handle.session.inputNames;
      const twoInputs = inputNames.length >= 2;
      const image = modelInput(resizedSource, twoInputs ? null : resizedMask, size, size, entry.inputRange, twoInputs ? 3 : 4);
      const tensors: ort.Tensor[] = [];
      const feeds: Record<string, ort.Tensor> = {};
      if (twoInputs) {
        const imageTensor = new ort.Tensor('float32', image.data, image.dims);
        const maskTensor = new ort.Tensor('float32', resizedMask, [1, 1, size, size]);
        tensors.push(imageTensor, maskTensor);
        const maskName = inputNames.find((name) => /mask|alpha/i.test(name)) ?? inputNames[1];
        const imageName = inputNames.find((name) => name !== maskName) ?? inputNames[0];
        feeds[imageName] = imageTensor;
        feeds[maskName] = maskTensor;
      } else {
        const tensor = new ort.Tensor('float32', image.data, image.dims);
        tensors.push(tensor);
        feeds[inputNames[0]] = tensor;
      }
      let output: ort.InferenceSession.OnnxValueMapType | undefined;
      try {
        output = await runSession(entry, handle, feeds, token);
        const outputTensor = output[handle.session.outputNames[0]];
        if (!outputTensor) throw new Error('Inpainting model did not return its declared output');
        const data = await floatData(outputTensor);
        const dims = outputTensor.dims;
        if (dims.length < 3) throw new Error('Inpainting output must have spatial dimensions');
        const outputH = dims[dims.length - 2];
        const outputW = dims[dims.length - 1];
        const rgba = rgbaFromChw(data, outputW, outputH, entry.outputRange);
        return width === outputW && height === outputH
          ? rgba
          : bilinearResize(rgba, outputW, outputH, width, height);
      } finally {
        for (const tensor of tensors) tensor.dispose();
        disposeSessionValues(output);
      }
    },
  };
}

function makeFaceRestorer(handle: SessionHandle, entry: ModelEntry, token: JobToken): FaceRestoreModel {
  const size = entry.inputSize ?? 256;
  return {
    inputSize: size,
    async infer(source, width, height) {
      throwIfCancelled(token);
      const resized = width === size && height === size ? source : bilinearResize(source, width, height, size, size);
      const input = modelInput(resized, null, size, size, entry.inputRange, 3);
      const tensor = new ort.Tensor('float32', input.data, input.dims);
      const feeds: Record<string, ort.Tensor> = { [handle.session.inputNames[0]]: tensor };
      let output: ort.InferenceSession.OnnxValueMapType | undefined;
      try {
        output = await runSession(entry, handle, feeds, token);
        const outputTensor = output[handle.session.outputNames[0]];
        if (!outputTensor) throw new Error('Face restoration model did not return its declared output');
        const data = await floatData(outputTensor);
        const dims = outputTensor.dims;
        if (dims.length < 3) throw new Error('Face restoration output must have spatial dimensions');
        const outputH = dims[dims.length - 2];
        const outputW = dims[dims.length - 1];
        const rgba = rgbaFromChw(data, outputW, outputH, entry.outputRange);
        return width === outputW && height === outputH
          ? rgba
          : bilinearResize(rgba, outputW, outputH, width, height);
      } finally {
        tensor.dispose();
        disposeSessionValues(output);
      }
    },
  };
}

function makeFaceDetector(handle: SessionHandle, entry: ModelEntry, token: JobToken): FaceDetector {
  const size = entry.inputSize ?? 320;
  return {
    async detect(source, width, height) {
      throwIfCancelled(token);
      const resized = bilinearResize(source, width, height, size, size);
      const input = modelInput(resized, null, size, size, entry.inputRange, 3);
      const tensor = new ort.Tensor('float32', input.data, input.dims);
      const feeds: Record<string, ort.Tensor> = { [handle.session.inputNames[0]]: tensor };
      let output: ort.InferenceSession.OnnxValueMapType | undefined;
      try {
        output = await runSession(entry, handle, feeds, token);
        if (entry.detectorFormat === 'yunet') {
          const tensors: YuNetTensor[] = [];
          for (const name of handle.session.outputNames) {
            const outputTensor = output[name];
            if (!outputTensor) throw new Error(`Face detector did not return ${name}`);
            const data = await floatData(outputTensor);
            const dims = outputTensor.dims;
            if (dims.length < 2) throw new Error(`YuNet output ${name} has no spatial rows`);
            tensors.push({
              name,
              data,
              rows: dims[dims.length - 2],
              columns: dims[dims.length - 1],
            });
          }
          return decodeYuNet(tensors, size, size);
        }
        const outputTensor = output[handle.session.outputNames[0]];
        if (!outputTensor) throw new Error('Face detector did not return its declared output');
        const data = await floatData(outputTensor);
        const dims = outputTensor.dims;
        const rowLength = dims[dims.length - 1];
        if (rowLength !== 4 && rowLength !== 5) {
          throw new Error('Face detector output must have shape [N,4] or [N,5]');
        }
        return detectorBoxes(data, rowLength, size, size);
      } finally {
        tensor.dispose();
        disposeSessionValues(output);
      }
    },
  };
}

async function resolveUpscaler(params: UpscaleParams, token: JobToken): Promise<ResolvedModel<ONNXUpscaler> | null> {
  if (!params.useModel || !params.modelId) return null;
  const entry = getModel(params.modelId);
  if (!entry || entry.purpose !== 'upscale' || entry.scale !== params.scale) return null;
  if (!(await modelCache.has(entry.id))) return null;
  const handle = await resolveSession(entry, token);
  if (!handle) return null;
  return { model: makeUpscaler(handle, entry, token), backend: handle.backend };
}

async function resolveSegmenter(params: BgRemoveParams, token: JobToken): Promise<ResolvedModel<SegmentationModel> | null> {
  if (!params.modelId) return null;
  const entry = getModel(params.modelId);
  if (!entry || entry.purpose !== 'segmentation') return null;
  if (!(await modelCache.has(entry.id))) return null;
  const handle = await resolveSession(entry, token);
  if (!handle) return null;
  return { model: makeSegmenter(handle, entry, token), backend: handle.backend };
}

async function resolveInpainter(modelId: string | null, token: JobToken): Promise<ResolvedModel<InpaintModel> | null> {
  if (!modelId) return null;
  const entry = getModel(modelId);
  if (!entry || entry.purpose !== 'inpaint') return null;
  if (!(await modelCache.has(entry.id))) return null;
  const handle = await resolveSession(entry, token);
  if (!handle) return null;
  return { model: makeInpainter(handle, entry, token), backend: handle.backend };
}

async function resolveFaceRestorer(modelId: string | null, token: JobToken): Promise<ResolvedModel<FaceRestoreModel> | null> {
  if (!modelId) return null;
  const entry = getModel(modelId);
  if (!entry || entry.purpose !== 'faceRestore') return null;
  if (!(await modelCache.has(entry.id))) return null;
  const handle = await resolveSession(entry, token);
  if (!handle) return null;
  return { model: makeFaceRestorer(handle, entry, token), backend: handle.backend };
}

async function resolveFaceDetector(modelId: string | null, token: JobToken): Promise<ResolvedModel<FaceDetector> | null> {
  if (!modelId) return null;
  const entry = getModel(modelId);
  if (!entry || entry.purpose !== 'faceDetector') return null;
  if (!(await modelCache.has(entry.id))) return null;
  const handle = await resolveSession(entry, token);
  if (!handle) return null;
  return { model: makeFaceDetector(handle, entry, token), backend: handle.backend };
}

function frameWith(
  frame: PipelineFrame,
  data: Uint8ClampedArray,
  width = frame.width,
  height = frame.height,
  usedModel = frame.usedModel,
  backend = frame.backend,
): PipelineFrame {
  return { data, width, height, usedModel, backend };
}

async function runPipelineOperation(
  operation: PipelineOperation,
  frame: PipelineFrame,
  token: JobToken,
): Promise<PipelineFrame> {
  const progress = (stage: string, done?: number, total?: number): void => {
    if (!token.cancelled) post({ id: token.id, type: 'progress', stage, done, total });
  };
  switch (operation.kind) {
    case 'deblock':
      return frameWith(frame, deblock(frame.data, frame.width, frame.height, operation.strength));
    case 'denoise':
      return frameWith(
        frame,
        bilateralDenoise(frame.data, frame.width, frame.height, operation.radius, operation.strength, 28 + operation.radius * 6),
      );
    case 'unsharp':
      return frameWith(
        frame,
        unsharpMask(frame.data, frame.width, frame.height, operation.amount, operation.radius, operation.threshold),
      );
    case 'levels':
      return frameWith(frame, autoLevels(frame.data, frame.width, frame.height, operation.strength));
    case 'upscale': {
      const params: UpscaleParams = {
        scale: operation.scale,
        useModel: operation.useModel,
        blend: 1,
        postSharpen: operation.postSharpen,
        tileSize: operation.tileSize,
        overlap: operation.overlap,
        modelId: operation.modelId,
      };
      const resolved = await resolveUpscaler(params, token);
      if (operation.useModel && !resolved) progress(`Model unavailable — using Lanczos ${operation.scale}x`);
      let activeResolved = resolved;
      let result: Awaited<ReturnType<typeof runUpscale>>;
      try {
        result = await runUpscale(
          frame.data,
          frame.width,
          frame.height,
          params,
          resolved?.model ?? null,
          (done, total, stage) => progress(stage, done, total),
          token,
        );
      } catch (error) {
        throwIfCancelled(token);
        if (!resolved || (error instanceof DOMException && error.name === 'AbortError')) throw error;
        progress('Upscale model failed — using Lanczos');
        activeResolved = null;
        result = await runUpscale(
          frame.data,
          frame.width,
          frame.height,
          params,
          null,
          (done, total, stage) => progress(stage, done, total),
          token,
        );
      }
      return frameWith(
        frame,
        result.data,
        result.width,
        result.height,
        frame.usedModel || result.usedModel,
        result.usedModel && activeResolved ? activeResolved.backend : frame.backend,
      );
    }
    case 'bgRemove': {
      const params: BgRemoveParams = {
        feather: operation.feather,
        choke: operation.choke,
        strength: operation.strength,
        modelId: operation.modelId,
      };
      const resolved = await resolveSegmenter(params, token);
      const result = await runBgRemove(
        frame.data,
        frame.width,
        frame.height,
        params,
        resolved?.model ?? null,
        (stage) => progress(stage),
        token,
      );
      return frameWith(
        frame,
        result.data,
        result.width,
        result.height,
        frame.usedModel || result.usedModel,
        result.usedModel && resolved ? resolved.backend : frame.backend,
      );
    }
    case 'inpaint': {
      const resolved = await resolveInpainter(operation.modelId, token);
      if (operation.modelId && !resolved) progress('Inpainting model unavailable — using local diffusion');
      const result = await runInpaint(
        frame.data,
        frame.width,
        frame.height,
        {
          mask: operation.mask,
          context: operation.context,
          feather: operation.feather,
          strength: operation.strength,
          modelId: operation.modelId,
        },
        resolved?.model ?? null,
        (stage, done, total) => progress(stage, done, total),
        token,
      );
      return frameWith(
        frame,
        result.data,
        result.width,
        result.height,
        frame.usedModel || result.usedModel,
        result.usedModel && resolved ? resolved.backend : frame.backend,
      );
    }
    case 'faceRestore': {
      const resolved = await resolveFaceRestorer(operation.modelId, token);
      if (operation.modelId && !resolved) progress('Face model unavailable — using local DSP');
      const result = await runFaceRestore(
        frame.data,
        frame.width,
        frame.height,
        { faces: operation.faces, strength: operation.strength, modelId: operation.modelId },
        resolved?.model ?? null,
        (stage, done, total) => progress(stage, done, total),
        token,
      );
      return frameWith(
        frame,
        result.data,
        result.width,
        result.height,
        frame.usedModel || result.usedModel,
        result.usedModel && resolved ? resolved.backend : frame.backend,
      );
    }
  }
}

function pipelineRuntime(token: JobToken): PipelineRuntime {
  return { run: (operation, frame) => runPipelineOperation(operation, frame, token) };
}

function validateSource(source: TransferImage): void {
  if (source.width < 1 || source.height < 1 || source.buffer.byteLength !== source.width * source.height * 4) {
    throw new Error('The source image buffer is invalid');
  }
}

async function executePipelineFrame(
  source: TransferImage,
  operations: PipelineOperation[],
  sourceKey: string,
  outMax: number,
  token: JobToken,
  executor: PipelineExecutor,
  onProgress?: (stage: string, step: number, steps: number, cached?: boolean) => void,
): Promise<PipelineFrame & { durationMs: number }> {
  validateSource(source);
  let scale = 1;
  for (const operation of operations) if (operation.enabled && operation.kind === 'upscale') scale *= operation.scale;
  const outputBytes = source.width * source.height * scale * scale * 4;
  if (!Number.isSafeInteger(outputBytes) || outputBytes > outMax) {
    throw new Error(
      `Output would exceed the safe memory cap (${Math.round(outputBytes / 1048576)} MB). Use a smaller source or scale.`,
    );
  }
  const pixels = new Uint8ClampedArray(source.buffer);
  return await executor.execute(
    pixels,
    source.width,
    source.height,
    operations,
    pipelineRuntime(token),
    {
      sourceKey,
      cancel: token,
      onProgress: (progress) => onProgress?.(progress.stage, progress.step, progress.steps, progress.cached),
    },
  );
}

function postPipelineResult(request: PipelineRequest, frame: PipelineFrame & { durationMs: number }): void {
  const output = copyBuffer(frame.data.buffer as ArrayBuffer, frame.data.byteOffset, frame.data.byteLength);
  post(
    {
      id: request.id,
      type: 'result',
      width: frame.width,
      height: frame.height,
      buffer: output,
      backend: frame.backend,
      durationMs: frame.durationMs,
      usedModel: frame.usedModel,
    },
    [output],
  );
}

async function runPipeline(request: PipelineRequest, token: JobToken): Promise<void> {
  const frame = await executePipelineFrame(
    request.source,
    request.operations,
    request.sourceKey,
    request.outMax,
    token,
    pipelineExecutor,
    (stage, step, steps, cached) => {
      if (!token.cancelled) post({ id: request.id, type: 'progress', stage, step, steps, cached });
    },
  );
  throwIfCancelled(token);
  postPipelineResult(request, frame);
}

async function runLegacyProcess(request: ProcessRequest, token: JobToken): Promise<void> {
  const started = performance.now();
  const { source, params, outMax } = request;
  validateSource(source);
  const scale = params.upscale?.scale ?? 1;
  const outputBytes = source.width * source.height * scale * scale * 4;
  if (outputBytes > outMax) throw new Error('Output exceeds the safe memory cap');
  let current: Uint8ClampedArray = new Uint8ClampedArray(source.buffer);
  let width = source.width;
  let height = source.height;
  let usedModel = false;
  let backend: ModelBackend = webgpuSupported ? 'webgpu' : 'wasm';
  const progress = (stage: string, done?: number, total?: number): void => {
    if (!token.cancelled) post({ id: request.id, type: 'progress', stage, done, total });
  };
  if (params.bg) {
    const resolved = await resolveSegmenter(params.bg, token);
    const result = await runBgRemove(current, width, height, params.bg, resolved?.model ?? null, progress, token);
    current = result.data;
    usedModel = usedModel || result.usedModel;
    if (resolved) backend = resolved.backend;
  }
  if (params.upscale) {
    const resolved = await resolveUpscaler(params.upscale, token);
    const result = await runUpscale(
      current,
      width,
      height,
      params.upscale,
      resolved?.model ?? null,
      (done, total, stage) => progress(stage, done, total),
      token,
    );
    current = result.data;
    width = result.width;
    height = result.height;
    usedModel = usedModel || result.usedModel;
    if (resolved) backend = resolved.backend;
  }
  if (params.dsp) {
    const { applyDsp } = await import('../engine/dsp');
    current = applyDsp(current, width, height, params.dsp, progress, token);
  }
  throwIfCancelled(token);
  const output = copyBuffer(current.buffer as ArrayBuffer, current.byteOffset, current.byteLength);
  post(
    {
      id: request.id,
      type: 'result',
      width,
      height,
      buffer: output,
      backend: usedModel ? backend : 'dsp',
      durationMs: performance.now() - started,
      usedModel,
    },
    [output],
  );
}

async function encodeFrame(frame: PipelineFrame, options: ExportParams): Promise<EncodedFrame> {
  if (typeof OffscreenCanvas === 'undefined') throw new Error('OffscreenCanvas is required for worker export');
  const source = new OffscreenCanvas(frame.width, frame.height);
  const output = new OffscreenCanvas(frame.width, frame.height);
  let imageData: ImageData | null = null;
  try {
    const sourceContext = source.getContext('2d');
    const outputContext = output.getContext('2d');
    if (!sourceContext || !outputContext) throw new Error('Could not acquire a worker canvas context');
    imageData = new ImageData(new Uint8ClampedArray(frame.data), frame.width, frame.height);
    sourceContext.putImageData(imageData, 0, 0);
    const needsBackground = options.background !== null || options.format === 'jpeg';
    if (needsBackground) {
      outputContext.fillStyle = options.background ?? '#ffffff';
      outputContext.fillRect(0, 0, frame.width, frame.height);
      outputContext.drawImage(source, 0, 0);
    } else outputContext.drawImage(source, 0, 0);
    const type = exportMime(options.format);
    const quality = options.format === 'png' ? undefined : Math.min(1, Math.max(0.01, options.quality / 100));
    const blob = await output.convertToBlob({ type, quality });
    if (type !== 'image/png' && blob.type !== type) throw new Error(`${type} encoding is not supported by this browser`);
    const buffer = await blob.arrayBuffer();
    return { buffer, mimeType: blob.type, size: blob.size };
  } finally {
    imageData?.data.fill(0);
    source.width = 0;
    source.height = 0;
    output.width = 0;
    output.height = 0;
  }
}

async function runExport(request: ExportRequest, token: JobToken): Promise<void> {
  validateSource(request.source);
  if (request.source.width * request.source.height * 4 > 256 * 1024 * 1024) {
    throw new Error('Export image exceeds the safe memory cap');
  }
  throwIfCancelled(token);
  const encoded = await encodeFrame(
    {
      data: new Uint8ClampedArray(request.source.buffer),
      width: request.source.width,
      height: request.source.height,
      backend: 'dsp',
      usedModel: false,
    },
    request.params,
  );
  throwIfCancelled(token);
  post(
    { id: request.id, type: 'exportResult', buffer: encoded.buffer, mimeType: encoded.mimeType, size: encoded.size },
    [encoded.buffer],
  );
}

async function decodeBatchFile(file: BatchFileInput, outMax: number): Promise<TransferImage> {
  if (!file.file.type.startsWith('image/')) throw new Error(`${file.name} is not an image`);
  const bitmap = await createImageBitmap(file.file);
  let canvas: OffscreenCanvas | null = null;
  try {
    const inputCap = Math.min(24_000_000, Math.max(1, Math.floor(outMax / 4)));
    const ratio = Math.min(1, Math.sqrt(inputCap / (bitmap.width * bitmap.height)));
    const width = Math.max(1, Math.floor(bitmap.width * ratio));
    const height = Math.max(1, Math.floor(bitmap.height * ratio));
    canvas = new OffscreenCanvas(width, height);
    const context = canvas.getContext('2d', { willReadFrequently: true });
    if (!context) throw new Error(`Could not decode ${file.name}`);
    context.drawImage(bitmap, 0, 0, width, height);
    const image = context.getImageData(0, 0, width, height);
    const buffer = new ArrayBuffer(width * height * 4);
    new Uint8ClampedArray(buffer).set(image.data);
    image.data.fill(0);
    return { width, height, buffer };
  } finally {
    bitmap.close();
    if (canvas) {
      canvas.width = 0;
      canvas.height = 0;
    }
  }
}

function uniqueBatchName(name: string, used: Set<string>): string {
  if (!used.has(name)) {
    used.add(name);
    return name;
  }
  const dot = name.lastIndexOf('.');
  const base = dot > 0 ? name.slice(0, dot) : name;
  const extension = dot > 0 ? name.slice(dot) : '';
  let index = 2;
  while (used.has(`${base}-${index}${extension}`)) index++;
  const unique = `${base}-${index}${extension}`;
  used.add(unique);
  return unique;
}

async function runBatch(request: BatchRequest, token: JobToken): Promise<void> {
  if (request.files.length === 0) throw new Error('No batch files selected');
  const queue = new BatchQueue<BatchFileInput>();
  queue.add(request.files);
  const items: BatchItemResult[] = [];
  const entries: ZipEntry[] = [];
  const usedNames = new Set<string>();
  let zipBytes = 0;
  const maxZipBytes = 256 * 1024 * 1024;

  await queue.run(async (file, fileIndex) => {
    throwIfCancelled(token);
    post({
      id: request.id,
      type: 'batchProgress',
      fileIndex,
      fileName: file.name,
      status: 'processing',
      step: 0,
      steps: request.operations.length,
    });
    try {
      const source = await decodeBatchFile(file, request.outMax);
      const executor = new PipelineExecutor();
      const frame = await executePipelineFrame(
        source,
        request.operations,
        `batch:${request.id}:${file.id}`,
        request.outMax,
        token,
        executor,
        (stage, step, steps) => {
          if (!token.cancelled) {
            post({
              id: request.id,
              type: 'batchProgress',
              fileIndex,
              fileName: file.name,
              status: 'processing',
              step,
              steps,
              message: stage,
            });
          }
        },
      );
      const encoded = await encodeFrame(frame, request.export);
      throwIfCancelled(token);
      const outputName = uniqueBatchName(batchOutputName(file.name, request.suffix, request.export.format), usedNames);
      const data = new Uint8Array(encoded.buffer);
      if (zipBytes + data.byteLength > maxZipBytes) throw new Error('Batch ZIP exceeds the 256 MB safety cap');
      zipBytes += data.byteLength;
      entries.push({ name: outputName, data });
      items.push({ id: file.id, name: file.name, status: 'done', size: encoded.size });
      post({
        id: request.id,
        type: 'batchProgress',
        fileIndex,
        fileName: file.name,
        status: 'done',
        step: request.operations.length,
        steps: request.operations.length,
        message: `${encoded.size} bytes`,
      });
      executor.clear();
      frame.data.fill(0);
      new Uint8Array(source.buffer).fill(0);
      frame.data = new Uint8ClampedArray(0);
      source.buffer = new ArrayBuffer(0);
    } catch (error) {
      if (token.cancelled || (error instanceof DOMException && error.name === 'AbortError')) throw error;
      const message = error instanceof Error ? error.message : String(error);
      items.push({ id: file.id, name: file.name, status: 'failed', message });
      post({
        id: request.id,
        type: 'batchProgress',
        fileIndex,
        fileName: file.name,
        status: 'failed',
        message,
      });
    }
  });
  throwIfCancelled(token);
  const zip = createZip(entries);
  post({ id: request.id, type: 'batchResult', zip, items }, [zip]);
  for (const entry of entries) entry.data = new Uint8Array(0);
}

async function runDetectFaces(request: DetectRequest, token: JobToken): Promise<void> {
  validateSource(request.source);
  const resolved = await resolveFaceDetector(request.modelId, token);
  if (!resolved) throw new Error('No compatible cached face detector is available. Draw a face ROI instead.');
  const faces: FaceBox[] = await resolved.model.detect(
    new Uint8ClampedArray(request.source.buffer),
    request.source.width,
    request.source.height,
  );
  throwIfCancelled(token);
  post({ id: request.id, type: 'faces', faces });
}

async function runJob(request: JobRequest, token: JobToken): Promise<void> {
  switch (request.kind) {
    case 'process':
      return await runLegacyProcess(request, token);
    case 'pipeline':
      return await runPipeline(request, token);
    case 'batch':
      return await runBatch(request, token);
    case 'export':
      return await runExport(request, token);
    case 'detectFaces':
      return await runDetectFaces(request, token);
  }
}

function drainQueue(): void {
  if (activeJob || queue.length === 0) return;
  const job = queue.shift();
  if (!job) return;
  activeJob = job;
  void runJob(job.request, job.token)
    .catch((error: unknown) => {
      const cancelled = job.token.cancelled || (error instanceof DOMException && error.name === 'AbortError');
      const message = cancelled ? 'Cancelled' : error instanceof Error ? error.message : String(error);
      const fatal = !cancelled && /out of memory|rangeerror|device.*lost/i.test(message);
      post({ id: job.token.id, type: 'error', message, fatal, cancelled });
    })
    .finally(() => {
      if (activeJob === job) activeJob = null;
      drainQueue();
    });
}

// ORT can spawn this same module URL for its proxy/pthread workers. Those
// workers install their own runtime handler during import and must not be
// replaced by the application router.
const isOrtRuntimeWorker = self.name === 'ort-wasm-proxy-worker' || self.name?.startsWith('em-pthread') === true;
if (!isOrtRuntimeWorker) {
  ctx.onmessage = (event: MessageEvent<WorkerRequest>) => {
    const message = event.data;
    if (message.kind === 'init') {
      post(readyMessage(message.id));
      return;
    }
    if (message.kind === 'cancel') {
      if (activeJob?.token.id === message.id) {
        activeJob.token.cancelled = true;
        activeJob.token.controller.abort();
      }
      for (let index = queue.length - 1; index >= 0; index--) {
        if (queue[index].token.id === message.id) {
          queue[index].token.cancelled = true;
          queue[index].token.controller.abort();
          queue.splice(index, 1);
        }
      }
      return;
    }
    const token: JobToken = { id: message.id, cancelled: false, controller: new AbortController() };
    queue.push({ request: message, token });
    drainQueue();
  };
  post(readyMessage(-1));
}
