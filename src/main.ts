import './styles.css';
import { Controls } from './ui/controls';
import { Viewport, type ViewportMode } from './ui/viewport';
import { MaskBrush, type BrushSettings } from './ui/maskBrush';
import { HistoryPanel } from './ui/historyPanel';
import { BatchModal } from './ui/batchModal';
import { WorkerClient, type ProcessResult } from './engine/workerClient';
import { estimateSize, exportImage, formatBytes, type ExportOptions } from './ui/exporter';
import {
  cloneOperations,
  defaultOperation,
  operationFingerprint,
  parsePipelinePreset,
  serializePipeline,
  type OperationKind,
  type PipelineOperation,
  type PipelinePreset,
} from './engine/pipeline';
import { getPhotoPreset, PHOTO_PRESETS } from './engine/photoPresets';
import { emptyMask, type MaskData } from './engine/inpaint';
import type { FaceBox } from './engine/faceRestore';
import { LocalBridge } from './engine/localBridge';
import type { BatchFileInput } from './engine/batch';
import type { TransferImage } from './engine/protocol';

interface LoadedImage {
  name: string;
  width: number;
  height: number;
  bitmap: ImageBitmap;
  pixels: Uint8ClampedArray;
}

interface ProcessedImage {
  width: number;
  height: number;
  pixels: Uint8ClampedArray;
  bitmap: ImageBitmap | null;
  backend: string;
  durationMs: number;
  usedModel: boolean;
}

interface SavedPreset {
  id: string;
  preset: PipelinePreset;
}

const client = new WorkerClient();
const viewport = new Viewport();
const localBridge = new LocalBridge();
const memoryNavigator = navigator as Navigator & { deviceMemory?: number };
const lowMemory = (memoryNavigator.deviceMemory ?? 8) <= 4;
const inputPixelCap = lowMemory ? 8_000_000 : 24_000_000;
const outputPixelCap = lowMemory ? 12_000_000 : 32_000_000;
const outputByteCap = Math.min(256 * 1024 * 1024, outputPixelCap * 4);

let controls: Controls | null = null;
let historyPanel: HistoryPanel | null = null;
let batchModal: BatchModal | null = null;
let brush: MaskBrush | null = null;
let original: LoadedImage | null = null;
let processed: ProcessedImage | null = null;
let operations: PipelineOperation[] = [];
let activeOperationId: string | null = null;
let undoStack: PipelineOperation[][] = [];
let redoStack: PipelineOperation[][] = [];
let pendingExport: ExportOptions = { format: 'png', quality: 92, background: null, stripMetadata: true };
let savedPresets: SavedPreset[] = PHOTO_PRESETS.map((preset): SavedPreset => ({
  id: preset.id,
  preset: {
    version: 1,
    name: preset.name,
    operations: cloneOperations(preset.operations),
  },
}));
let sourceKey = '';
let requestSerial = 0;
let loadSerial = 0;
let estimateSerial = 0;
let processTimer: number | null = null;
let currentMode: ViewportMode = 'pan';
let modeBeforeSpace: ViewportMode = 'pan';
let spaceHeld = false;
let originalView = false;
let companionEnabled = false;
let companionController: AbortController | null = null;
let probeController: AbortController | null = null;
let batchBusy = false;
let activeBatchFiles: BatchFileInput[] = [];
let nextPresetId = 1;
let nextOperationId = 1;

const statusStage = required('status-stage');
const statusMemory = required('status-mem');
const statusProgress = required('status-progress') as HTMLProgressElement;
const cancelButton = required('cancel-btn') as HTMLButtonElement;
const notice = required('notice');
const fileInput = required('file-input') as HTMLInputElement;
const presetInput = required('preset-input') as HTMLInputElement;
const originalButton = required('original-btn') as HTMLButtonElement;

function required(id: string): HTMLElement {
  const element = document.getElementById(id);
  if (!element) throw new Error(`Missing required element #${id}`);
  return element;
}

function copyBuffer(pixels: Uint8ClampedArray): ArrayBuffer {
  const buffer = new ArrayBuffer(pixels.byteLength);
  new Uint8ClampedArray(buffer).set(pixels);
  return buffer;
}

function showNotice(message: string, kind: 'info' | 'error' = 'info'): void {
  notice.textContent = message;
  notice.className = `notice notice--${kind}`;
  notice.hidden = false;
}

function clearNotice(): void {
  notice.hidden = true;
  notice.textContent = '';
}

function setBusy(busy: boolean): void {
  cancelButton.disabled = !busy;
}

function setProgress(stage: string, done?: number, total?: number, bytes?: number, bytesTotal?: number): void {
  statusStage.textContent = stage;
  if (bytes !== undefined && bytesTotal !== undefined && bytesTotal > 0) {
    statusProgress.hidden = false;
    statusProgress.max = 1;
    statusProgress.value = Math.min(1, bytes / bytesTotal);
    statusStage.textContent = `${stage} · ${(bytes / 1048576).toFixed(1)} / ${(bytesTotal / 1048576).toFixed(1)} MB`;
    return;
  }
  if (done !== undefined && total !== undefined && total > 0) {
    statusProgress.hidden = false;
    statusProgress.max = 1;
    statusProgress.value = Math.min(1, done / total);
    return;
  }
  statusProgress.hidden = true;
  statusProgress.value = 0;
}

function updateReadouts(): void {
  if (!original) {
    required('image-info').textContent = 'No image loaded';
    statusMemory.textContent = '';
    return;
  }
  const outputWidth = processed?.width ?? original.width;
  const outputHeight = processed?.height ?? original.height;
  const outputPixels = processed?.pixels ?? original.pixels;
  required('image-info').textContent = `${original.name} · ${original.width}×${original.height} → ${outputWidth}×${outputHeight}`;
  const outputBytes = outputPixels === original.pixels ? 0 : outputPixels.byteLength;
  const bytes = original.pixels.byteLength + outputBytes + original.width * original.height * 4;
  statusMemory.textContent = `Buffers ~${formatBytes(bytes)}`;
}

function operationSignature(items: PipelineOperation[]): string {
  return items.map((operation) => operationFingerprint(operation)).join('|');
}

function updateHistoryButtons(): void {
  historyPanel?.setHistoryState(undoStack.length > 0, redoStack.length > 0);
}

function operationsBytes(items: PipelineOperation[]): number {
  let bytes = 0;
  for (const operation of items) {
    if (operation.kind === 'inpaint') bytes += operation.mask.data.byteLength;
  }
  return bytes;
}

function trimHistory(stack: PipelineOperation[][], maxBytes: number): void {
  let bytes = stack.reduce((total, items) => total + operationsBytes(items), 0);
  while (stack.length > 1 && (stack.length > 60 || bytes > maxBytes)) {
    bytes -= operationsBytes(stack.shift() ?? []);
  }
}

function selectedOperation(kind: 'inpaint' | 'faceRestore'): PipelineOperation | null {
  const selected = operations.find((operation) => operation.id === activeOperationId && operation.kind === kind);
  return selected ?? operations.find((operation) => operation.kind === kind) ?? null;
}

function selectOperation(operationId: string): void {
  activeOperationId = operationId;
  historyPanel?.setSelected(operationId);
  syncBrushMask();
}

function syncBrushMask(): void {
  if (!brush || !original) return;
  const operation = selectedOperation('inpaint');
  if (!operation || operation.kind !== 'inpaint') return;
  const current = brush.getMask();
  const same = current.width === operation.mask.width &&
    current.height === operation.mask.height &&
    current.data.length === operation.mask.data.length &&
    current.data.every((value, index) => value === operation.mask.data[index]);
  if (!same) brush.setMask(operation.mask);
}

function applyOperations(next: PipelineOperation[], structural = false, source = 'main', record = true): void {
  const cloned = cloneOperations(next);
  const changed = operationSignature(cloned) !== operationSignature(operations);
  if (record && changed) {
    undoStack.push(cloneOperations(operations));
    trimHistory(undoStack, 64 * 1024 * 1024);
    redoStack = [];
  }
  operations = cloned;
  if (activeOperationId && !operations.some((operation) => operation.id === activeOperationId)) activeOperationId = null;
  if (source !== 'history') historyPanel?.setOperations(operations);
  if (source !== 'controls') controls?.setOperations(operations);
  syncBrushMask();
  updateHistoryButtons();
  scheduleProcessing();
}

function undo(): void {
  const previous = undoStack.pop();
  if (!previous) return;
  redoStack.push(cloneOperations(operations));
  trimHistory(redoStack, 32 * 1024 * 1024);
  applyOperations(previous, true, 'main', false);
  setProgress('Undid operation edit');
}

function redo(): void {
  const next = redoStack.pop();
  if (!next) return;
  undoStack.push(cloneOperations(operations));
  trimHistory(undoStack, 64 * 1024 * 1024);
  applyOperations(next, true, 'main', false);
  setProgress('Redid operation edit');
}

function makeOperationId(kind: OperationKind): string {
  const random = typeof crypto !== 'undefined' && 'randomUUID' in crypto
    ? crypto.randomUUID()
    : `${Date.now()}-${nextOperationId++}`;
  return `${kind}-${random}`;
}

function addOperation(kind: OperationKind): void {
  const operation = defaultOperation(kind, makeOperationId(kind));
  operation.enabled = true;
  if (operation.kind === 'inpaint') {
    operation.mask = brush && original ? brush.getMask() : emptyMask(original?.width ?? 1, original?.height ?? 1);
  }
  applyOperations([...operations, operation], true, 'main');
  selectOperation(operation.id);
  if (kind === 'inpaint') setMode('brush');
  if (kind === 'faceRestore') setMode('face');
}

function ensureOperation(kind: 'inpaint' | 'faceRestore'): PipelineOperation | null {
  const existing = selectedOperation(kind);
  if (existing) {
    selectOperation(existing.id);
    if (!existing.enabled) {
      const next = cloneOperations(operations);
      const match = next.find((operation) => operation.id === existing.id);
      if (match) match.enabled = true;
      applyOperations(next, true, 'main');
    }
    return operations.find((operation) => operation.id === existing.id) ?? null;
  }
  addOperation(kind);
  return selectedOperation(kind);
}

function setMode(mode: ViewportMode): void {
  currentMode = mode;
  if (spaceHeld) {
    viewport.setInteractionMode('pan');
    brush?.setActive(false);
    return;
  }
  viewport.setInteractionMode(mode);
  brush?.setActive(mode === 'brush');
}

function setSpacePan(value: boolean): void {
  if (value === spaceHeld) return;
  spaceHeld = value;
  viewport.setSpacePan(value);
  if (value) {
    modeBeforeSpace = currentMode;
    viewport.setInteractionMode('pan');
    brush?.setActive(false);
  } else {
    currentMode = modeBeforeSpace;
    viewport.setInteractionMode(currentMode);
    brush?.setActive(currentMode === 'brush');
  }
}

function toggleOriginal(): void {
  if (!original) return;
  const showOriginal = viewport.getSplit() > 0.01;
  originalView = showOriginal;
  viewport.setSplit(showOriginal ? 0 : 1);
  originalButton.setAttribute('aria-pressed', String(showOriginal));
  setProgress(showOriginal ? 'Original view' : 'Processed view');
}

function handleBrushSettings(settings: BrushSettings): void {
  brush?.configure(settings);
  controls?.setBrushSettings(settings);
}

function handleBrushChange(mask: MaskData): void {
  if (!original) return;
  const next = cloneOperations(operations);
  let index = next.findIndex((operation) => operation.id === activeOperationId && operation.kind === 'inpaint');
  if (index < 0) index = next.findIndex((operation) => operation.kind === 'inpaint');
  if (index < 0) {
    const operation = defaultOperation('inpaint', makeOperationId('inpaint'));
    operation.enabled = true;
    if (operation.kind === 'inpaint') operation.mask = mask;
    next.push(operation);
  } else {
    const operation = next[index];
    if (operation.kind === 'inpaint') {
      operation.mask = mask;
      operation.enabled = true;
    }
  }
  const editedId = next[index >= 0 ? index : next.length - 1].id;
  activeOperationId = editedId;
  applyOperations(next, false, 'brush');
  selectOperation(editedId);
}

function handleFaceBox(box: FaceBox): void {
  if (!original) return;
  const next = cloneOperations(operations);
  let faceIndex = next.findIndex((item) => item.id === activeOperationId && item.kind === 'faceRestore');
  if (faceIndex < 0) faceIndex = next.findIndex((item) => item.kind === 'faceRestore');
  if (faceIndex < 0) {
    const created = defaultOperation('faceRestore', makeOperationId('faceRestore'));
    created.enabled = true;
    next.push(created);
    faceIndex = next.length - 1;
  }
  const operation = next[faceIndex];
  let faceCount = 0;
  if (operation.kind === 'faceRestore') {
    operation.faces.push(box);
    operation.enabled = true;
    faceCount = operation.faces.length;
  }
  applyOperations(next, true, 'main');
  selectOperation(operation.id);
  setProgress(`Face ROI added · ${faceCount}`);
}

function detectFaces(modelId: string | null): void {
  if (!original) {
    showNotice('Load an image before detecting faces.', 'error');
    return;
  }
  const source = original;
  const request = ++requestSerial;
  if (processTimer !== null) window.clearTimeout(processTimer);
  processTimer = null;
  client.cancel('pipeline');
  client.cancel('process');
  companionController?.abort();
  companionController = null;
  client.cancel('detectFaces');
  setBusy(true);
  setProgress('Detecting faces locally…');
  client.detectFaces(
    { width: source.width, height: source.height, buffer: copyBuffer(source.pixels) },
    modelId,
    {
      onResult: (faces) => {
        if (request !== requestSerial || original !== source) return;
        const next = cloneOperations(operations);
        let faceIndex = next.findIndex((item) => item.id === activeOperationId && item.kind === 'faceRestore');
        if (faceIndex < 0) faceIndex = next.findIndex((item) => item.kind === 'faceRestore');
        if (faceIndex < 0) {
          const created = defaultOperation('faceRestore', makeOperationId('faceRestore'));
          created.enabled = true;
          next.push(created);
          faceIndex = next.length - 1;
        }
        const operation = next[faceIndex];
        if (operation.kind === 'faceRestore') {
          operation.faces = faces;
          operation.enabled = true;
        }
        applyOperations(next, true, 'main');
        selectOperation(operation.id);
        setBusy(false);
        setProgress(faces.length > 0 ? `Detected ${faces.length} face ROI${faces.length === 1 ? '' : 's'}` : 'No faces detected · draw a manual ROI');
      },
      onError: (message, _fatal, cancelled) => {
        if (request !== requestSerial) return;
        setBusy(false);
        if (cancelled) setProgress('Cancelled');
        else {
          setProgress('Manual ROI available');
          showNotice(`${message} Draw a face ROI instead.`, 'error');
        }
      },
    },
  );
}

function outputScale(items: PipelineOperation[]): number {
  let scale = 1;
  for (const operation of items) {
    if (operation.enabled && operation.kind === 'upscale') scale *= operation.scale;
  }
  return scale;
}

function preflight(items: PipelineOperation[]): string | null {
  if (!original) return 'Load an image first';
  const scale = outputScale(items);
  const width = original.width * scale;
  const height = original.height * scale;
  const pixels = width * height;
  const bytes = pixels * 4;
  if (!Number.isSafeInteger(bytes) || pixels > outputPixelCap || bytes > outputByteCap) {
    return `Output would be ${width}×${height} (${formatBytes(bytes)}), above the safe ${formatBytes(outputByteCap)} cap. Choose a smaller scale or image.`;
  }
  return null;
}

function restoreOriginal(): void {
  if (!original) return;
  requestSerial++;
  client.cancel('pipeline');
  client.cancel('process');
  companionController?.abort();
  companionController = null;
  if (processed?.bitmap) processed.bitmap.close();
  processed = {
    width: original.width,
    height: original.height,
    pixels: original.pixels,
    bitmap: null,
    backend: 'dsp',
    durationMs: 0,
    usedModel: false,
  };
  viewport.setAfter(original.bitmap);
  controls?.setBackend('dsp');
  setBusy(false);
  setProgress('Ready');
  updateReadouts();
  void scheduleEstimate();
}

async function acceptResult(request: number, source: LoadedImage, result: ProcessResult): Promise<void> {
  if (request !== requestSerial || original !== source) return;
  setProgress('Preparing preview…');
  try {
    const pixels = new Uint8ClampedArray(result.buffer);
    const imageData = new ImageData(pixels, result.width, result.height);
    const bitmap = await createImageBitmap(imageData);
    imageData.data.fill(0);
    if (request !== requestSerial || original !== source) {
      bitmap.close();
      return;
    }
    if (processed?.bitmap) processed.bitmap.close();
    processed = {
      width: result.width,
      height: result.height,
      pixels,
      bitmap,
      backend: result.backend,
      durationMs: result.durationMs,
      usedModel: result.usedModel,
    };
    viewport.setAfter(bitmap);
    controls?.setBackend(result.backend);
    setBusy(false);
    setProgress(`Done in ${(result.durationMs / 1000).toFixed(1)}s${result.usedModel ? ' · model used' : ''}`);
    clearNotice();
    updateReadouts();
    await scheduleEstimate();
  } catch (error) {
    if (request !== requestSerial) return;
    setBusy(false);
    setProgress('Preview error');
    showNotice(error instanceof Error ? error.message : 'Could not prepare the processed preview', 'error');
  }
}

function companionBackend(backend: string): string {
  return backend === 'webgpu' || backend === 'wasm' || backend === 'dsp' ? backend : 'companion';
}

async function processCurrent(forceCompanion = false): Promise<void> {
  if (!original || batchBusy) return;
  if (companionEnabled && !forceCompanion) {
    setProgress('Companion mode · press Process with companion');
    return;
  }
  if (forceCompanion && !companionEnabled) {
    showNotice('Enable Local Companion before requesting companion processing.', 'error');
    return;
  }
  const source = original;
  const items = cloneOperations(operations);
  const request = ++requestSerial;
  client.cancel('pipeline');
  client.cancel('process');
  companionController?.abort();
  companionController = null;
  if (!items.some((operation) => operation.enabled)) {
    restoreOriginal();
    return;
  }
  const error = preflight(items);
  if (error) {
    setBusy(false);
    setProgress('Not processed');
    showNotice(error, 'error');
    return;
  }
  setBusy(true);
  if (companionEnabled) {
    const controller = new AbortController();
    companionController = controller;
    setProgress('Sending to localhost companion…');
    const transfer: TransferImage = { width: source.width, height: source.height, buffer: copyBuffer(source.pixels) };
    try {
      const result = await localBridge.process(transfer, items, controller.signal);
      if (request !== requestSerial || original !== source) return;
      const processResult: ProcessResult = {
        width: result.width,
        height: result.height,
        buffer: copyBuffer(result.data),
        backend: companionBackend(result.backend),
        durationMs: result.durationMs,
        usedModel: result.usedModel,
      };
      await acceptResult(request, source, processResult);
    } catch (cause) {
      if (request !== requestSerial) return;
      setBusy(false);
      if (controller.signal.aborted) setProgress('Cancelled');
      else {
        setProgress('Companion error');
        showNotice(cause instanceof Error ? cause.message : 'Companion processing failed', 'error');
      }
    } finally {
      if (companionController === controller) companionController = null;
    }
    return;
  }

  setProgress('Preparing worker…');
  client.pipeline(
    { width: source.width, height: source.height, buffer: copyBuffer(source.pixels) },
    items,
    sourceKey,
    outputByteCap,
    {
      onProgress: (stage, done, total, bytes, bytesTotal, info) => {
        if (request !== requestSerial) return;
        if (info?.step !== undefined && info.steps !== undefined) setProgress(stage, info.step, info.steps, bytes, bytesTotal);
        else setProgress(stage, done, total, bytes, bytesTotal);
      },
      onResult: (result) => {
        if (request === requestSerial) void acceptResult(request, source, result);
      },
      onError: (message, _fatal, cancelled) => {
        if (request !== requestSerial) return;
        setBusy(false);
        if (cancelled) setProgress('Cancelled');
        else {
          setProgress('Error');
          showNotice(message, 'error');
        }
      },
    },
  );
}

function scheduleProcessing(): void {
  if (processTimer !== null) window.clearTimeout(processTimer);
  processTimer = null;
  if (!original || batchBusy) return;
  if (companionEnabled) {
    setProgress('Companion mode · press Process with companion');
    return;
  }
  processTimer = window.setTimeout(() => {
    processTimer = null;
    void processCurrent();
  }, 300);
}

async function scheduleEstimate(): Promise<void> {
  if (!processed || !original || !controls) {
    controls?.setSizeEstimate(null);
    return;
  }
  const serial = ++estimateSerial;
  const image = processed;
  const options = { ...pendingExport };
  controls.setSizeEstimate(null);
  try {
    const bytes = await estimateSize(image.pixels, image.width, image.height, options, client);
    if (serial === estimateSerial && processed === image) controls.setSizeEstimate(bytes);
  } catch (error) {
    if (serial === estimateSerial && processed === image) {
      controls.setSizeEstimateError(error instanceof Error ? error.message : 'Size unavailable');
    }
  }
}

async function handleExport(options: ExportOptions): Promise<void> {
  if (!processed || !original) return;
  const image = processed;
  const serial = ++estimateSerial;
  pendingExport = { ...options };
  try {
    setProgress('Encoding export…');
    const blob = await exportImage(image.pixels, image.width, image.height, options, client, exportName(original.name));
    setProgress(`Export downloaded · ${formatBytes(blob.size)}`);
    if (serial === estimateSerial) await scheduleEstimate();
  } catch (error) {
    showNotice(error instanceof Error ? error.message : 'Export failed', 'error');
    setProgress('Export failed');
  }
}

function exportName(filename: string): string {
  const base = filename.replace(/\.[^.]+$/, '').replace(/[^a-z0-9_-]/gi, '-');
  return base || 'rawroom-export';
}

function downloadBlob(blob: Blob, filename: string): void {
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement('a');
  anchor.href = url;
  anchor.download = filename;
  document.body.append(anchor);
  anchor.click();
  anchor.remove();
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function refreshPresetChoices(): void {
  batchModal?.setPresets(savedPresets.map((entry) => ({ id: entry.id, name: entry.preset.name })));
}

function savePreset(): void {
  const name = `RawRoom preset ${savedPresets.length + 1}`;
  const preset = parsePipelinePreset(serializePipeline(operations, name), name);
  const id = `preset-${nextPresetId++}`;
  savedPresets.push({ id, preset });
  refreshPresetChoices();
  const blob = new Blob([serializePipeline(operations, name)], { type: 'application/json' });
  downloadBlob(blob, 'rawroom-preset.json');
  showNotice('Preset saved. Brush masks and face ROIs are not included.');
}

async function loadPreset(file: File): Promise<void> {
  try {
    const preset = parsePipelinePreset(await file.text(), file.name.replace(/\.json$/i, ''));
    const id = `preset-${nextPresetId++}`;
    savedPresets.push({ id, preset });
    refreshPresetChoices();
    applyOperations(preset.operations, true, 'main');
    showNotice(`Loaded ${preset.name}. Draw a new mask or face ROI if needed.`);
  } catch (error) {
    showNotice(error instanceof Error ? error.message : 'Could not load preset', 'error');
  }
}

function applyPhotoPreset(id: string): void {
  const preset = getPhotoPreset(id);
  if (!preset) {
    showNotice('That photo preset is not available.', 'error');
    return;
  }
  const next = cloneOperations(preset.operations).map((operation): PipelineOperation => {
    if (operation.kind === 'inpaint') {
      return { ...operation, mask: emptyMask(original?.width ?? 1, original?.height ?? 1) };
    }
    if (operation.kind === 'faceRestore') return { ...operation, faces: [] };
    return operation;
  });
  applyOperations(next, true, 'main');
  const roiOperation = next.find((operation) => operation.kind === 'inpaint' || operation.kind === 'faceRestore');
  if (roiOperation) selectOperation(roiOperation.id);
  if (original && next.some((operation) => operation.kind === 'inpaint')) setMode('brush');
  const instruction = preset.id === 'object-cleanup' && original
    ? ' Draw a mask on the image to begin removal.'
    : original
      ? ' Review the ordered operations or adjust them in the sidebar.'
      : ' Open a photo to process the stack.';
  showNotice(`Applied ${preset.name}.${instruction}`);
}

function resetOperationsForImage(width: number, height: number): void {
  operations = cloneOperations(operations).map((operation) => {
    if (operation.kind === 'inpaint') return { ...operation, mask: emptyMask(width, height) };
    if (operation.kind === 'faceRestore') return { ...operation, faces: [] };
    return operation;
  });
  undoStack = [];
  redoStack = [];
}

async function loadFile(file: File): Promise<void> {
  const supported = file.type.startsWith('image/') || /\.(png|jpe?g|webp|avif)$/i.test(file.name);
  if (!supported) {
    showNotice('Choose a PNG, JPEG, WebP, or AVIF image.', 'error');
    return;
  }
  if (batchBusy) cancelBatch();
  const serial = ++loadSerial;
  requestSerial++;
  client.cancel();
  companionController?.abort();
  companionController = null;
  if (processTimer !== null) window.clearTimeout(processTimer);
  processTimer = null;
  setBusy(false);
  setProgress('Decoding image…');
  clearNotice();
  let bitmap: ImageBitmap | null = null;
  let committed = false;
  try {
    bitmap = await createImageBitmap(file);
    if (serial !== loadSerial) {
      bitmap.close();
      return;
    }
    let warning = '';
    if (bitmap.width * bitmap.height > inputPixelCap) {
      const ratio = Math.sqrt(inputPixelCap / (bitmap.width * bitmap.height));
      const width = Math.max(1, Math.floor(bitmap.width * ratio));
      const height = Math.max(1, Math.floor(bitmap.height * ratio));
      const canvas = document.createElement('canvas');
      canvas.width = width;
      canvas.height = height;
      const context = canvas.getContext('2d');
      if (!context) throw new Error('Could not resize the image safely');
      context.drawImage(bitmap, 0, 0, width, height);
      const resized = await createImageBitmap(canvas);
      bitmap.close();
      bitmap = resized;
      canvas.width = 0;
      canvas.height = 0;
      warning = `Image exceeded the input cap and was resized to ${width}×${height}.`;
    }
    if (serial !== loadSerial || !bitmap) {
      bitmap?.close();
      return;
    }
    const canvas = document.createElement('canvas');
    canvas.width = bitmap.width;
    canvas.height = bitmap.height;
    const context = canvas.getContext('2d', { willReadFrequently: true });
    if (!context) throw new Error('Could not read the decoded image');
    context.drawImage(bitmap, 0, 0);
    const imageData = context.getImageData(0, 0, bitmap.width, bitmap.height);
    const pixels = new Uint8ClampedArray(imageData.data);
    imageData.data.fill(0);
    canvas.width = 0;
    canvas.height = 0;

    if (original?.bitmap) original.bitmap.close();
    if (processed?.bitmap) processed.bitmap.close();
    original = {
      name: file.name,
      width: bitmap.width,
      height: bitmap.height,
      bitmap,
      pixels,
    };
    processed = {
      width: bitmap.width,
      height: bitmap.height,
      pixels: original.pixels,
      bitmap: null,
      backend: 'dsp',
      durationMs: 0,
      usedModel: false,
    };
    committed = true;
    sourceKey = `image-${loadSerial}-${bitmap.width}x${bitmap.height}-${Date.now()}`;
    resetOperationsForImage(bitmap.width, bitmap.height);
    brush?.setImage(bitmap.width, bitmap.height);
    viewport.setImages(bitmap.width, bitmap.height, bitmap, bitmap);
    viewport.setSplit(originalView ? 0 : 1);
    required('sidebar').hidden = false;
    originalButton.disabled = false;
    originalButton.setAttribute('aria-pressed', String(originalView));
    controls?.setImageReady(true);
    controls?.setOperations(operations);
    controls?.setBackend('dsp');
    historyPanel?.setOperations(operations);
    updateHistoryButtons();
    syncBrushMask();
    updateReadouts();
    setProgress('Ready');
    if (warning) showNotice(warning);
    else if (lowMemory) showNotice(`Low-memory device detected. Output is capped at ${formatBytes(outputByteCap)}.`);
    if (operations.some((operation) => operation.enabled) && !companionEnabled) scheduleProcessing();
    else void scheduleEstimate();
  } catch (error) {
    if (!committed) bitmap?.close();
    if (serial !== loadSerial) return;
    setProgress('Could not decode image');
    showNotice(error instanceof Error ? `Could not decode ${file.name}: ${error.message}` : `Could not decode ${file.name}`, 'error');
  }
}

function configureCompanion(enabled: boolean, endpoint: string): void {
  try {
    localBridge.configure(enabled, endpoint);
    companionEnabled = enabled;
    requestSerial++;
    client.cancel('pipeline');
    client.cancel('process');
    companionController?.abort();
    companionController = null;
    probeController?.abort();
    probeController = null;
    setBusy(false);
    controls?.setCompanionState(
      enabled,
      localBridge.endpoint,
      enabled ? 'Companion enabled. Probe it or press Process with companion.' : 'Browser Local is active.',
    );
    setProgress(enabled ? 'Companion ready · process on demand' : 'Ready');
    if (!enabled) scheduleProcessing();
  } catch (error) {
    companionEnabled = false;
    localBridge.enabled = false;
    requestSerial++;
    client.cancel('pipeline');
    client.cancel('process');
    companionController?.abort();
    companionController = null;
    probeController?.abort();
    probeController = null;
    setBusy(false);
    const message = error instanceof Error ? error.message : 'Invalid companion endpoint';
    controls?.setCompanionState(false, endpoint, message, true);
    showNotice(message, 'error');
  }
}

async function probeCompanion(): Promise<void> {
  if (!companionEnabled) {
    showNotice('Enable Local Companion before probing it.', 'error');
    return;
  }
  probeController?.abort();
  const controller = new AbortController();
  probeController = controller;
  controls?.setCompanionStatus('Checking GET /health…');
  try {
    const health = await localBridge.probe(controller.signal);
    if (controller.signal.aborted) return;
    controls?.setCompanionStatus(`Companion healthy · ${health.status}`);
    setProgress('Local Companion healthy');
  } catch (error) {
    if (controller.signal.aborted) return;
    controls?.setCompanionStatus(error instanceof Error ? error.message : 'Health check failed', true);
    showNotice(error instanceof Error ? error.message : 'Health check failed', 'error');
  } finally {
    if (probeController === controller) probeController = null;
  }
}

function startBatch(options: { files: BatchFileInput[]; presetId: string; suffix: string }): void {
  if (batchBusy) return;
  if (companionEnabled) {
    batchModal?.setError('Batch processing uses Browser Local. Disable Local Companion before starting a batch.');
    return;
  }
  let items = cloneOperations(operations);
  if (options.presetId !== 'current') {
    const selected = savedPresets.find((entry) => entry.id === options.presetId);
    if (!selected) {
      batchModal?.setError('The selected preset is no longer available.');
      return;
    }
    items = cloneOperations(selected.preset.operations);
  }
  activeBatchFiles = options.files.map((file) => ({ ...file }));
  batchBusy = true;
  batchModal?.setBusy(true);
  batchModal?.setExportNote('Files are decoded and processed one at a time in Browser Local.');
  setBusy(true);
  setProgress(`Starting batch · ${options.files.length} file${options.files.length === 1 ? '' : 's'}`);
  client.batch(
    options.files,
    items,
    { ...pendingExport },
    options.suffix,
    outputByteCap,
    {
      onProgress: (fileIndex, _fileName, status, step, steps, message) => {
        const file = activeBatchFiles[fileIndex];
        if (!file) return;
        batchModal?.updateFile(file.id, status, message || status, step, steps);
        setProgress(`${file.name} · ${message || status}`, step, steps);
      },
      onResult: (zip, results) => {
        batchBusy = false;
        batchModal?.setResult(zip, results);
        setBusy(false);
        const done = results.filter((item) => item.status === 'done').length;
        setProgress(`Batch complete · ${done}/${results.length} exported`);
      },
      onError: (message, _fatal, cancelled) => {
        batchBusy = false;
        setBusy(false);
        if (cancelled) {
          batchModal?.setCancelled(activeBatchFiles.map((file) => file.id));
          setProgress('Batch cancelled');
        } else {
          batchModal?.setError(message);
          setProgress('Batch error');
          showNotice(message, 'error');
        }
      },
    },
  );
}

function cancelBatch(): void {
  if (!batchBusy) return;
  const ids = activeBatchFiles.map((file) => file.id);
  client.cancel('batch');
  batchBusy = false;
  batchModal?.setBusy(false);
  batchModal?.setCancelled(ids);
  setBusy(false);
  setProgress('Batch cancelled');
}

function bindFileInput(): void {
  const open = (): void => fileInput.click();
  required('open-btn').addEventListener('click', open);
  required('landing-open-btn').addEventListener('click', open);
  required('pick-btn').addEventListener('click', open);
  document.querySelectorAll<HTMLButtonElement>('[data-photo-preset]').forEach((button) => {
    button.addEventListener('click', () => applyPhotoPreset(button.dataset.photoPreset ?? ''));
  });
  fileInput.addEventListener('change', () => {
    const file = fileInput.files?.[0];
    if (file) void loadFile(file);
    fileInput.value = '';
  });
  presetInput.addEventListener('change', () => {
    const file = presetInput.files?.[0];
    if (file) void loadPreset(file);
    presetInput.value = '';
  });
  const viewportElement = required('viewport');
  viewportElement.addEventListener('dragover', (event) => {
    event.preventDefault();
    if (event.dataTransfer) event.dataTransfer.dropEffect = 'copy';
  });
  viewportElement.addEventListener('drop', (event) => {
    event.preventDefault();
    const file = event.dataTransfer?.files[0];
    if (file) void loadFile(file);
  });
  originalButton.addEventListener('click', toggleOriginal);
  required('batch-btn').addEventListener('click', () => {
    refreshPresetChoices();
    batchModal?.setExportNote(companionEnabled ? 'Batch uses Browser Local; companion mode is currently enabled.' : 'Files are processed sequentially in Browser Local.');
    batchModal?.open();
  });
  cancelButton.addEventListener('click', () => {
    if (batchBusy) {
      cancelBatch();
      return;
    }
    requestSerial++;
    client.cancel('pipeline');
    client.cancel('process');
    companionController?.abort();
    companionController = null;
    setBusy(false);
    setProgress('Cancelled');
  });
}

function isTypingTarget(target: EventTarget | null): boolean {
  if (!(target instanceof HTMLElement)) return false;
  return target.isContentEditable || ['INPUT', 'TEXTAREA', 'SELECT'].includes(target.tagName);
}

function bindKeyboard(): void {
  window.addEventListener('keydown', (event) => {
    if (event.code === 'Space' && !isTypingTarget(event.target)) {
      event.preventDefault();
      setSpacePan(true);
      return;
    }
    if (isTypingTarget(event.target)) return;
    const command = event.ctrlKey || event.metaKey;
    if (command && event.key.toLowerCase() === 'z') {
      event.preventDefault();
      if (event.shiftKey) redo();
      else undo();
      return;
    }
    if (event.key.toLowerCase() === 'b') {
      event.preventDefault();
      ensureOperation('inpaint');
      setMode('brush');
    } else if (event.key === '[' || event.key === ']') {
      event.preventDefault();
      if (!brush) return;
      const size = brush.adjustSize(event.key === ']' ? 4 : -4);
      handleBrushSettings({ ...brush.getSettings(), size });
    } else if (event.key === '\\') {
      event.preventDefault();
      toggleOriginal();
    } else if (event.key === 'Escape') {
      batchModal?.close();
      setMode('pan');
    }
  });
  window.addEventListener('keyup', (event) => {
    if (event.code === 'Space') setSpacePan(false);
  });
  window.addEventListener('blur', () => setSpacePan(false));
}

function bootstrap(): void {
  const controlPanel = new Controls(required('tools'), {
    onChange: (next, structural) => applyOperations(next, structural, 'controls'),
    onAddOperation: addOperation,
    onBrushSettingsChange: handleBrushSettings,
    onClearMask: () => {
      if (!original) showNotice('Load an image before editing a mask.', 'error');
      else brush?.clear();
    },
    onInvertMask: () => {
      if (!original) showNotice('Load an image before editing a mask.', 'error');
      else brush?.invert();
    },
    onDrawMask: () => {
      ensureOperation('inpaint');
      setMode('brush');
    },
    onDrawFace: () => {
      ensureOperation('faceRestore');
      setMode('face');
    },
    onDetectFaces: detectFaces,
    onExportChange: (options) => {
      pendingExport = { ...options };
      void scheduleEstimate();
    },
    onExport: (options) => void handleExport(options),
    onModelsChange: () => {
      if (original && operations.some((operation) => operation.enabled) && !companionEnabled) scheduleProcessing();
    },
    onCompanionChange: configureCompanion,
    onCompanionProbe: () => void probeCompanion(),
    onProcess: () => void processCurrent(true),
  });
  controls = controlPanel;

  const history = new HistoryPanel(required('history-panel'), {
    onChange: (next, structural) => applyOperations(next, structural, 'history'),
    onUndo: undo,
    onRedo: redo,
    onSave: savePreset,
    onLoad: () => presetInput.click(),
    onSelect: selectOperation,
  });
  historyPanel = history;

  const maskBrush = new MaskBrush({
    canvas: required('mask-canvas') as HTMLCanvasElement,
    stage: required('viewport-stage'),
    getPoint: (clientX, clientY) => viewport.clientToImage(clientX, clientY),
    getDisplaySize: () => viewport.getLogicalSize(),
    onChange: handleBrushChange,
  });
  brush = maskBrush;
  viewport.setFaceBoxCallback(handleFaceBox);

  const modal = new BatchModal(required('batch-modal'), required('batch-backdrop'), {
    onStart: startBatch,
    onCancel: cancelBatch,
    onDownload: (blob) => {
      downloadBlob(blob, 'rawroom-batch.zip');
      setProgress(`ZIP downloaded · ${formatBytes(blob.size)}`);
    },
  });
  batchModal = modal;

  controlPanel.setImageReady(false);
  controlPanel.setOperations([]);
  history.setOperations([]);
  refreshPresetChoices();
  bindFileInput();
  bindKeyboard();
  client.init((info) => {
    required('backend-badge').title = info.webgpu
      ? `WebGPU available${info.wasmThreads ? ' · WASM threads available' : ''}`
      : 'WebGPU unavailable · WASM fallback';
  });
  updateReadouts();
  setProgress('Idle');
}

bootstrap();

window.addEventListener('beforeunload', () => {
  if (processTimer !== null) window.clearTimeout(processTimer);
  probeController?.abort();
  companionController?.abort();
  brush?.dispose();
  client.dispose();
});
