// Right-sidebar controls for the serializable operation stack and local tools.

import { MODELS, type ModelEntry } from '../engine/models.config';
import { modelCache } from '../engine/modelCache';
import {
  cloneOperations,
  defaultOperation,
  operationLabel,
  type OperationKind,
  type PipelineOperation,
} from '../engine/pipeline';
import type { ExportOptions, ExportFormat } from './exporter';
import { formatBytes } from './exporter';
import type { BrushSettings } from './maskBrush';

function byId(id: string): HTMLElement {
  const element = document.getElementById(id);
  if (!element) throw new Error(`Missing required element #${id}`);
  return element;
}

function element<K extends keyof HTMLElementTagNameMap>(
  tag: K,
  className = '',
  text = '',
): HTMLElementTagNameMap[K] {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text) node.textContent = text;
  return node;
}

function button(label: string, className = 'btn btn--tiny'): HTMLButtonElement {
  const node = element('button', className, label);
  node.type = 'button';
  return node;
}

interface SliderControl {
  row: HTMLDivElement;
  input: HTMLInputElement;
  set: (value: number) => void;
}

function slider(
  labelText: string,
  min: number,
  max: number,
  step: number,
  value: number,
  format: (value: number) => string,
  onInput: (value: number) => void,
): SliderControl {
  const input = element('input', 'slider__input');
  input.type = 'range';
  input.min = String(min);
  input.max = String(max);
  input.step = String(step);
  input.value = String(value);
  input.setAttribute('aria-label', labelText);
  const valueLabel = element('span', 'slider__value', format(value));
  const head = element('div', 'slider__head');
  head.append(element('label', 'slider__label', labelText), valueLabel);
  const row = element('div', 'slider');
  row.append(head, input);
  input.addEventListener('input', () => {
    const next = Number(input.value);
    valueLabel.textContent = format(next);
    onInput(next);
  });
  return {
    row,
    input,
    set(next) {
      input.value = String(next);
      valueLabel.textContent = format(next);
    },
  };
}

interface ToggleControl {
  row: HTMLLabelElement;
  input: HTMLInputElement;
  set: (value: boolean) => void;
}

function toggle(labelText: string, checked: boolean, onChange: (value: boolean) => void): ToggleControl {
  const input = element('input', 'toggle__input');
  input.type = 'checkbox';
  input.checked = checked;
  const switchElement = element('span', 'toggle__switch');
  const row = element('label', 'toggle');
  row.append(input, switchElement, element('span', 'toggle__label', labelText));
  input.addEventListener('change', () => onChange(input.checked));
  return { row, input, set: (value) => (input.checked = value) };
}

interface SelectControl {
  row: HTMLDivElement;
  select: HTMLSelectElement;
}

function select(
  labelText: string,
  options: { id: string; label: string }[],
  value: string,
): SelectControl {
  const selectElement = element('select', 'select');
  selectElement.setAttribute('aria-label', labelText);
  for (const option of options) {
    const optionElement = element('option', '', option.label);
    optionElement.value = option.id;
    optionElement.selected = option.id === value;
    selectElement.append(optionElement);
  }
  const row = element('div', 'field');
  row.append(element('label', 'field__label', labelText), selectElement);
  return { row, select: selectElement };
}

interface Card {
  element: HTMLElement;
  body: HTMLDivElement;
}

function card(title: string, onReset?: () => void): Card {
  const section = element('section', 'card');
  const heading = element('span', 'card__title', title);
  const collapse = button('−', 'card__collapse');
  collapse.setAttribute('aria-label', `Collapse ${title}`);
  const body = element('div', 'card__body');
  const header = element('div', 'card__header');
  header.append(heading);
  if (onReset) {
    const reset = button('Reset');
    reset.addEventListener('click', onReset);
    header.append(reset);
  }
  header.append(collapse);
  section.append(header, body);
  collapse.addEventListener('click', () => {
    const collapsed = body.hidden;
    body.hidden = !collapsed;
    collapse.textContent = collapsed ? '−' : '+';
    collapse.setAttribute('aria-label', `${collapsed ? 'Collapse' : 'Expand'} ${title}`);
    section.classList.toggle('card--collapsed', !collapsed);
  });
  return { element: section, body };
}

function defaultExport(): ExportOptions {
  return { format: 'png', quality: 92, background: null, stripMetadata: true };
}

const operationKinds: { kind: OperationKind; label: string }[] = [
  { kind: 'upscale', label: 'Upscale' },
  { kind: 'denoise', label: 'Denoise' },
  { kind: 'deblock', label: 'JPEG deblock' },
  { kind: 'unsharp', label: 'Unsharp mask' },
  { kind: 'levels', label: 'Auto levels' },
  { kind: 'inpaint', label: 'Object removal' },
  { kind: 'faceRestore', label: 'Face restoration' },
  { kind: 'bgRemove', label: 'Background removal' },
];

export interface ControlsCallbacks {
  onChange: (operations: PipelineOperation[], structural?: boolean) => void;
  onAddOperation: (kind: OperationKind) => void;
  onBrushSettingsChange: (settings: BrushSettings) => void;
  onClearMask: () => void;
  onInvertMask: () => void;
  onDrawMask: () => void;
  onDrawFace: () => void;
  onDetectFaces: (modelId: string | null) => void;
  onExportChange: (options: ExportOptions) => void;
  onExport: (options: ExportOptions) => void;
  onModelsChange?: () => void;
  onCompanionChange: (enabled: boolean, endpoint: string) => void;
  onCompanionProbe: () => void;
  onProcess: () => void;
}

export class Controls {
  private root: HTMLElement;
  private callbacks: ControlsCallbacks;
  private operations: PipelineOperation[] = [];
  private cachedIds = new Set<string>();
  private backendBadge: HTMLElement;
  private sizeElement: HTMLElement | null = null;
  private exportButton: HTMLButtonElement | null = null;
  private imageReady = false;
  private exportOptions = defaultExport();
  private changeTimer: number | null = null;
  private exportTimer: number | null = null;
  private modelsList: HTMLElement | null = null;
  private brushSettings: BrushSettings = { size: 36, hardness: 0.65, mode: 'add' };
  private faceDetectorId: string | null = 'face-detector';
  private companionEnabled = false;
  private companionEndpoint = 'http://127.0.0.1:8000';
  private companionStatus: HTMLElement | null = null;
  private companionProcessButton: HTMLButtonElement | null = null;

  constructor(root: HTMLElement, callbacks: ControlsCallbacks) {
    this.root = root;
    this.callbacks = callbacks;
    this.backendBadge = byId('backend-badge');
    this.initModelsDrawer();
    this.rebuild();
  }

  getExportOptions(): ExportOptions {
    return { ...this.exportOptions };
  }

  setOperations(operations: PipelineOperation[]): void {
    if (this.changeTimer !== null) window.clearTimeout(this.changeTimer);
    this.changeTimer = null;
    this.operations = cloneOperations(operations);
    this.rebuild();
  }

  setBrushSettings(settings: BrushSettings): void {
    this.brushSettings = { ...settings };
    const size = this.root.querySelector<HTMLInputElement>('[data-brush-size]');
    const hardness = this.root.querySelector<HTMLInputElement>('[data-brush-hardness]');
    if (size) {
      size.value = String(settings.size);
      const label = size.closest('.slider')?.querySelector('.slider__value');
      if (label) label.textContent = `${settings.size}px`;
    }
    if (hardness) {
      hardness.value = String(Math.round(settings.hardness * 100));
      const label = hardness.closest('.slider')?.querySelector('.slider__value');
      if (label) label.textContent = `${Math.round(settings.hardness * 100)}%`;
    }
    this.root.querySelectorAll<HTMLButtonElement>('[data-brush-mode]').forEach((node) => {
      node.classList.toggle('is-active', node.dataset.brushMode === settings.mode);
      node.setAttribute('aria-pressed', String(node.dataset.brushMode === settings.mode));
    });
  }

  setImageReady(ready: boolean): void {
    this.imageReady = ready;
    if (this.exportButton) this.exportButton.disabled = !ready;
  }

  setSizeEstimate(bytes: number | null): void {
    if (!this.sizeElement) return;
    this.sizeElement.classList.remove('export__size--error');
    this.sizeElement.textContent = bytes === null ? '—' : formatBytes(bytes);
  }

  setSizeEstimateError(message: string): void {
    if (!this.sizeElement) return;
    this.sizeElement.classList.add('export__size--error');
    this.sizeElement.textContent = message;
  }

  setBackend(backend: string): void {
    const labels: Record<string, string> = { dsp: 'DSP', wasm: 'WASM', webgpu: 'WebGPU' };
    const label = labels[backend] ?? (backend === 'companion' ? 'Companion' : backend.toUpperCase());
    this.backendBadge.textContent = label;
    this.backendBadge.className = `badge badge--${backend === 'companion' ? 'companion' : backend}`;
  }

  setCompanionState(enabled: boolean, endpoint: string, status = '', error = false): void {
    this.companionEnabled = enabled;
    this.companionEndpoint = endpoint;
    this.root.querySelectorAll<HTMLButtonElement>('[data-companion-mode]').forEach((node) => {
      const selected = enabled ? node.dataset.companionMode === 'companion' : node.dataset.companionMode === 'browser';
      node.classList.toggle('is-active', selected);
      node.setAttribute('aria-pressed', String(selected));
    });
    if (this.companionProcessButton) this.companionProcessButton.disabled = !enabled;
    const endpointInput = this.root.querySelector<HTMLInputElement>('[data-companion-endpoint]');
    if (endpointInput) endpointInput.value = endpoint;
    this.setCompanionStatus(status, error);
  }

  setCompanionStatus(text: string, error = false): void {
    if (!this.companionStatus) return;
    this.companionStatus.textContent = text;
    this.companionStatus.classList.toggle('notice--error', error);
  }

  async refreshModels(): Promise<void> {
    await this.refreshModelsList();
  }

  private rebuild(): void {
    const previousCompanionStatus = this.companionStatus?.textContent ?? '';
    if (this.exportTimer !== null) window.clearTimeout(this.exportTimer);
    this.exportTimer = null;
    this.sizeElement = null;
    this.exportButton = null;
    this.companionStatus = null;
    this.companionProcessButton = null;
    const children: HTMLElement[] = [this.buildAddCard()];
    for (const operation of this.operations) children.push(this.buildOperationCard(operation));
    children.push(this.buildCompanionCard(), this.buildExportCard());
    this.root.replaceChildren(...children);
    this.setBrushSettings(this.brushSettings);
    const companionStatus = previousCompanionStatus || (this.companionEnabled
      ? 'Companion mode enabled; no request sent yet.'
      : 'Browser Local is active. Companion mode is off.');
    this.setCompanionState(this.companionEnabled, this.companionEndpoint, companionStatus);
  }

  private buildAddCard(): HTMLElement {
    const panel = card('Add operation');
    const kind = select(
      'Tool',
      operationKinds.map((entry) => ({ id: entry.kind, label: entry.label })),
      'upscale',
    );
    const add = button('Add to stack', 'btn btn--primary');
    add.addEventListener('click', () => this.callbacks.onAddOperation(kind.select.value as OperationKind));
    panel.body.append(kind.row, add, element('p', 'note', 'Operations run in the order shown in the stack. Nothing is overwritten until you export.'));
    return panel.element;
  }

  private edit(id: string, change: (operation: PipelineOperation) => void, structural = false): void {
    const next = cloneOperations(this.operations);
    const operation = next.find((item) => item.id === id);
    if (!operation) return;
    change(operation);
    this.operations = next;
    this.callbacks.onChange(cloneOperations(next), structural);
  }

  private resetOperation(operation: PipelineOperation): void {
    const replacement = defaultOperation(operation.kind, operation.id);
    if (operation.kind === 'inpaint' && replacement.kind === 'inpaint') replacement.mask = operation.mask;
    if (operation.kind === 'faceRestore' && replacement.kind === 'faceRestore') replacement.faces = operation.faces;
    this.edit(operation.id, (next) => {
      Object.assign(next, replacement);
    }, true);
  }

  private buildOperationCard(operation: PipelineOperation): HTMLElement {
    const panel = card(operationLabel(operation), () => this.resetOperation(operation));
    panel.element.dataset.operationCard = operation.id;
    panel.body.append(toggle('Enabled', operation.enabled, (value) => {
      this.edit(operation.id, (next) => { next.enabled = value; }, true);
    }).row);

    switch (operation.kind) {
      case 'deblock':
        panel.body.append(slider('Strength', 0, 100, 1, Math.round(operation.strength * 100), (value) => `${value}%`, (value) => {
          this.edit(operation.id, (next) => { if (next.kind === 'deblock') next.strength = value / 100; });
        }).row);
        break;
      case 'denoise':
        panel.body.append(
          slider('Radius', 1, 5, 1, operation.radius, String, (value) => {
            this.edit(operation.id, (next) => { if (next.kind === 'denoise') next.radius = value; });
          }).row,
          slider('Strength', 0, 100, 1, Math.round(operation.strength * 100), (value) => `${value}%`, (value) => {
            this.edit(operation.id, (next) => { if (next.kind === 'denoise') next.strength = value / 100; });
          }).row,
        );
        break;
      case 'unsharp':
        panel.body.append(
          slider('Amount', 0, 300, 5, Math.round(operation.amount * 100), (value) => `${(value / 100).toFixed(2)}×`, (value) => {
            this.edit(operation.id, (next) => { if (next.kind === 'unsharp') next.amount = value / 100; });
          }).row,
          slider('Radius', 1, 8, 1, operation.radius, String, (value) => {
            this.edit(operation.id, (next) => { if (next.kind === 'unsharp') next.radius = value; });
          }).row,
          slider('Threshold', 0, 128, 1, operation.threshold, String, (value) => {
            this.edit(operation.id, (next) => { if (next.kind === 'unsharp') next.threshold = value; });
          }).row,
        );
        break;
      case 'levels':
        panel.body.append(slider('Strength', 0, 100, 1, Math.round(operation.strength * 100), (value) => `${value}%`, (value) => {
          this.edit(operation.id, (next) => { if (next.kind === 'levels') next.strength = value / 100; });
        }).row);
        break;
      case 'upscale':
        this.buildUpscaleControls(panel.body, operation);
        break;
      case 'inpaint':
        this.buildInpaintControls(panel.body, operation);
        break;
      case 'faceRestore':
        this.buildFaceControls(panel.body, operation);
        break;
      case 'bgRemove':
        this.buildBackgroundControls(panel.body, operation);
        break;
    }
    return panel.element;
  }

  private buildUpscaleControls(body: HTMLElement, operation: Extract<PipelineOperation, { kind: 'upscale' }>): void {
    const scaleRow = element('div', 'field field--inline');
    scaleRow.append(element('span', 'field__label', 'Scale'));
    const scaleGroup = element('div', 'seg__group');
    for (const scale of [2, 4] as const) {
      const scaleButton = button(`${scale}×`, `seg__btn${operation.scale === scale ? ' is-active' : ''}`);
      scaleButton.setAttribute('aria-pressed', String(operation.scale === scale));
      scaleButton.addEventListener('click', () => {
        const match = MODELS.find((model) => model.purpose === 'upscale' && model.scale === scale);
        this.edit(operation.id, (next) => {
          if (next.kind !== 'upscale') return;
          next.scale = scale;
          if (match) next.modelId = match.id;
        }, true);
        this.setOperations(this.operations);
      });
      scaleGroup.append(scaleButton);
    }
    scaleRow.append(scaleGroup);
    const models = MODELS.filter((model) => model.purpose === 'upscale' && model.scale === operation.scale);
    const model = select('Neural model', models.map((entry) => ({ id: entry.id, label: entry.name })), operation.modelId ?? models[0]?.id ?? '');
    model.select.addEventListener('change', () => this.edit(operation.id, (next) => {
      if (next.kind === 'upscale') next.modelId = model.select.value || null;
    }));
    const useModel = toggle('Use neural model when cached', operation.useModel, (value) => {
      this.edit(operation.id, (next) => { if (next.kind === 'upscale') next.useModel = value; }, true);
    });
    body.append(
      scaleRow,
      model.row,
      useModel.row,
      element('p', 'note model-note', operation.useModel ? 'Lanczos is used until a matching model is cached.' : 'Lanczos only; no model download is needed.'),
      slider('Post-sharpen', 0, 100, 1, Math.round(operation.postSharpen * 100), (value) => `${value}%`, (value) => {
        this.edit(operation.id, (next) => { if (next.kind === 'upscale') next.postSharpen = value / 100; });
      }).row,
    );
    const advanced = element('details', 'advanced');
    advanced.append(element('summary', 'advanced__summary', 'Tiling'));
    advanced.append(
      slider('Tile size (px)', 64, 512, 64, operation.tileSize, String, (value) => {
        this.edit(operation.id, (next) => { if (next.kind === 'upscale') next.tileSize = value; });
      }).row,
      slider('Overlap (px)', 0, 32, 8, operation.overlap, String, (value) => {
        this.edit(operation.id, (next) => { if (next.kind === 'upscale') next.overlap = value; });
      }).row,
    );
    body.append(advanced);
  }

  private buildInpaintControls(body: HTMLElement, operation: Extract<PipelineOperation, { kind: 'inpaint' }>): void {
    const models = MODELS.filter((model) => model.purpose === 'inpaint');
    const model = select('ONNX model', [{ id: '', label: 'Multi-scale diffusion fallback' }, ...models.map((entry) => ({ id: entry.id, label: entry.name }))], operation.modelId ?? '');
    model.select.addEventListener('change', () => this.edit(operation.id, (next) => {
      if (next.kind === 'inpaint') next.modelId = model.select.value || null;
    }));
    const modeGroup = element('div', 'seg__group brush__modes');
    for (const mode of ['add', 'erase'] as const) {
      const modeButton = button(mode === 'add' ? 'Add mask' : 'Erase mask', `seg__btn${this.brushSettings.mode === mode ? ' is-active' : ''}`);
      modeButton.dataset.brushMode = mode;
      modeButton.setAttribute('aria-pressed', String(this.brushSettings.mode === mode));
      modeButton.addEventListener('click', () => {
        this.brushSettings = { ...this.brushSettings, mode };
        this.callbacks.onBrushSettingsChange(this.brushSettings);
        this.setBrushSettings(this.brushSettings);
      });
      modeGroup.append(modeButton);
    }
    const size = slider('Brush size (px)', 4, 240, 1, this.brushSettings.size, (value) => `${value}px`, (value) => {
      this.brushSettings = { ...this.brushSettings, size: value };
      this.callbacks.onBrushSettingsChange(this.brushSettings);
    });
    size.input.dataset.brushSize = 'true';
    const hardness = slider('Hardness / feather', 0, 100, 1, Math.round(this.brushSettings.hardness * 100), (value) => `${value}%`, (value) => {
      this.brushSettings = { ...this.brushSettings, hardness: value / 100 };
      this.callbacks.onBrushSettingsChange(this.brushSettings);
    });
    hardness.input.dataset.brushHardness = 'true';
    const draw = button('Draw mask', 'btn');
    draw.addEventListener('click', () => this.callbacks.onDrawMask());
    const clear = button('Clear mask');
    clear.addEventListener('click', () => this.callbacks.onClearMask());
    const invert = button('Invert mask');
    invert.addEventListener('click', () => this.callbacks.onInvertMask());
    const actions = element('div', 'button-row');
    actions.append(draw, clear, invert);
    body.append(
      modeGroup,
      size.row,
      hardness.row,
      actions,
      model.row,
      element('p', 'note', 'The brush edits a source-resolution mask. Saved presets exclude the mask.'),
      slider('ROI context (px)', 0, 256, 8, operation.context, String, (value) => {
        this.edit(operation.id, (next) => { if (next.kind === 'inpaint') next.context = value; });
      }).row,
      slider('Edge feather', 0, 100, 1, Math.round(operation.feather * 100), (value) => `${value}%`, (value) => {
        this.edit(operation.id, (next) => { if (next.kind === 'inpaint') next.feather = value / 100; });
      }).row,
      slider('Removal strength', 0, 100, 1, Math.round(operation.strength * 100), (value) => `${value}%`, (value) => {
        this.edit(operation.id, (next) => { if (next.kind === 'inpaint') next.strength = value / 100; });
      }).row,
    );
  }

  private buildFaceControls(body: HTMLElement, operation: Extract<PipelineOperation, { kind: 'faceRestore' }>): void {
    const restorers = MODELS.filter((model) => model.purpose === 'faceRestore');
    const restorer = select('Restoration model', [{ id: '', label: 'Conservative local DSP' }, ...restorers.map((entry) => ({ id: entry.id, label: entry.name }))], operation.modelId ?? '');
    restorer.select.addEventListener('change', () => this.edit(operation.id, (next) => {
      if (next.kind === 'faceRestore') next.modelId = restorer.select.value || null;
    }));
    const detectors = MODELS.filter((model) => model.purpose === 'faceDetector');
    const detector = select('Detector', detectors.map((entry) => ({ id: entry.id, label: entry.name })), this.faceDetectorId ?? '');
    detector.select.addEventListener('change', () => { this.faceDetectorId = detector.select.value || null; });
    const detect = button('Detect faces');
    detect.addEventListener('click', () => this.callbacks.onDetectFaces(this.faceDetectorId || null));
    const draw = button('Draw manual ROI', 'btn');
    draw.addEventListener('click', () => this.callbacks.onDrawFace());
    const actions = element('div', 'button-row');
    actions.append(detect, draw);
    const faces = element('div', 'face-list');
    if (operation.faces.length === 0) faces.append(element('p', 'note', 'No face ROIs. Detect faces or draw a rectangle on the image.'));
    for (const face of operation.faces) {
      const row = element('div', 'face-row');
      row.append(toggle(face.id, face.enabled, (value) => {
        this.edit(operation.id, (next) => {
          if (next.kind === 'faceRestore') {
            const match = next.faces.find((item) => item.id === face.id);
            if (match) match.enabled = value;
          }
        }, true);
      }).row);
      row.append(slider(`${face.id} strength`, 0, 100, 1, Math.round(face.strength * 100), (value) => `${value}%`, (value) => {
        this.edit(operation.id, (next) => {
          if (next.kind === 'faceRestore') {
            const match = next.faces.find((item) => item.id === face.id);
            if (match) match.strength = value / 100;
          }
        });
      }).row);
      faces.append(row);
    }
    body.append(
      restorer.row,
      detector.row,
      actions,
      slider('Restoration strength', 0, 100, 1, Math.round(operation.strength * 100), (value) => `${value}%`, (value) => {
        this.edit(operation.id, (next) => { if (next.kind === 'faceRestore') next.strength = value / 100; });
      }).row,
      faces,
      element('p', 'note', 'Each enabled face is blended back with an elliptical feather. ROIs are excluded from presets.'),
    );
  }

  private buildBackgroundControls(body: HTMLElement, operation: Extract<PipelineOperation, { kind: 'bgRemove' }>): void {
    const models = MODELS.filter((model) => model.purpose === 'segmentation');
    const model = select('Segmentation model', models.map((entry) => ({ id: entry.id, label: entry.name })), operation.modelId ?? models[0]?.id ?? '');
    model.select.addEventListener('change', () => this.edit(operation.id, (next) => {
      if (next.kind === 'bgRemove') next.modelId = model.select.value || null;
    }));
    body.append(
      model.row,
      element('p', 'note model-note', 'A cached segmentation model is required. No model is downloaded by processing.'),
      slider('Matte strength', 0, 100, 1, Math.round(operation.strength * 100), (value) => `${value}%`, (value) => {
        this.edit(operation.id, (next) => { if (next.kind === 'bgRemove') next.strength = value / 100; });
      }).row,
      slider('Edge feather', 0, 100, 1, Math.round(operation.feather * 100), (value) => `${value}%`, (value) => {
        this.edit(operation.id, (next) => { if (next.kind === 'bgRemove') next.feather = value / 100; });
      }).row,
      slider('Choke / expand', -50, 50, 1, Math.round(operation.choke * 100), (value) => `${value > 0 ? '+' : ''}${value}%`, (value) => {
        this.edit(operation.id, (next) => { if (next.kind === 'bgRemove') next.choke = value / 100; });
      }).row,
    );
  }

  private buildCompanionCard(): HTMLElement {
    const panel = card('Execution');
    const modeGroup = element('div', 'seg__group execution-modes');
    const browserMode = button('Browser Local', `seg__btn${this.companionEnabled ? '' : ' is-active'}`);
    browserMode.dataset.companionMode = 'browser';
    browserMode.setAttribute('aria-pressed', String(!this.companionEnabled));
    browserMode.addEventListener('click', () => this.callbacks.onCompanionChange(false, this.companionEndpoint));
    const companionMode = button('Local Companion (127.0.0.1:port)', `seg__btn${this.companionEnabled ? ' is-active' : ''}`);
    companionMode.dataset.companionMode = 'companion';
    companionMode.setAttribute('aria-pressed', String(this.companionEnabled));
    companionMode.addEventListener('click', () => this.callbacks.onCompanionChange(true, this.companionEndpoint));
    modeGroup.append(browserMode, companionMode);
    const endpoint = element('input', 'text-input');
    endpoint.type = 'url';
    endpoint.value = this.companionEndpoint;
    endpoint.dataset.companionEndpoint = 'true';
    endpoint.setAttribute('aria-label', 'Local Companion endpoint');
    endpoint.addEventListener('change', () => {
      this.companionEndpoint = endpoint.value;
      if (this.companionEnabled) this.callbacks.onCompanionChange(true, endpoint.value);
    });
    const endpointField = element('div', 'field');
    endpointField.append(element('label', 'field__label', 'Loopback endpoint'), endpoint);
    const probe = button('Probe /health');
    probe.addEventListener('click', () => this.callbacks.onCompanionProbe());
    this.companionProcessButton = button('Process with companion', 'btn btn--primary');
    this.companionProcessButton.disabled = !this.companionEnabled;
    this.companionProcessButton.addEventListener('click', () => this.callbacks.onProcess());
    this.companionStatus = element('p', 'note companion-status', this.companionEnabled ? 'Companion mode enabled; no request sent yet.' : 'Browser Local is active. Companion mode is off.');
    const documentation = element('details', 'advanced companion-docs');
    documentation.append(element('summary', 'advanced__summary', 'Companion HTTP contract'));
    const contract = element('pre', 'contract');
    contract.textContent = 'GET /health\n\nPOST /process\n{\n  "source": { "width": 640, "height": 480, "dataBase64": "..." },\n  "pipelineJson": "[...]"\n}\n\nResponse: width, height, dataBase64, backend, durationMs, usedModel';
    documentation.append(contract);
    panel.body.append(
      modeGroup,
      endpointField,
      probe,
      this.companionProcessButton,
      this.companionStatus,
      element('p', 'note', 'Opt-in only. The app never auto-connects to a companion or sends image data until Process is requested.'),
      documentation,
    );
    return panel.element;
  }

  private buildExportCard(): HTMLElement {
    const panel = card('Export', () => {
      this.exportOptions = defaultExport();
      this.rebuild();
      this.callbacks.onExportChange(this.getExportOptions());
    });
    const formatSelect = select('Format', [
      { id: 'png', label: 'PNG (lossless, alpha)' },
      { id: 'webp', label: 'WebP' },
      { id: 'jpeg', label: 'JPEG' },
      { id: 'avif', label: 'AVIF (browser support required)' },
    ], this.exportOptions.format);
    const quality = slider('Quality', 1, 100, 1, this.exportOptions.quality, String, (value) => {
      this.exportOptions.quality = value;
      this.scheduleExportChange();
    });
    quality.row.hidden = this.exportOptions.format === 'png';
    const colorInput = element('input', 'color');
    colorInput.type = 'color';
    colorInput.value = this.exportOptions.background ?? '#ffffff';
    colorInput.hidden = this.exportOptions.background === null;
    colorInput.setAttribute('aria-label', 'Solid export background');
    colorInput.addEventListener('input', () => {
      this.exportOptions.background = colorInput.value;
      this.scheduleExportChange();
    });
    const transparent = toggle('Transparent background', this.exportOptions.background === null, (value) => {
      this.exportOptions.background = value ? null : '#ffffff';
      colorInput.hidden = value;
      this.scheduleExportChange();
    });
    const estimate = element('div', 'export__estimate');
    this.sizeElement = element('span', 'export__size', '—');
    estimate.append(element('span', 'field__label', 'Encoded size'), this.sizeElement);
    this.exportButton = button('Export image', 'btn btn--primary');
    this.exportButton.disabled = !this.imageReady;
    this.exportButton.addEventListener('click', () => this.callbacks.onExport(this.getExportOptions()));
    formatSelect.select.addEventListener('change', () => {
      this.exportOptions.format = formatSelect.select.value as ExportFormat;
      quality.row.hidden = this.exportOptions.format === 'png';
      this.scheduleExportChange();
    });
    panel.body.append(
      formatSelect.row,
      quality.row,
      transparent.row,
      colorInput,
      element('p', 'note', 'Canvas export strips EXIF and other metadata. WebP/AVIF support depends on this browser.'),
      estimate,
      this.exportButton,
    );
    return panel.element;
  }

  private scheduleExportChange(): void {
    if (this.exportTimer !== null) window.clearTimeout(this.exportTimer);
    this.exportTimer = window.setTimeout(() => {
      this.exportTimer = null;
      this.callbacks.onExportChange(this.getExportOptions());
    }, 200);
  }

  private initModelsDrawer(): void {
    const drawer = byId('models-drawer');
    const backdrop = byId('drawer-backdrop');
    this.modelsList = byId('models-list');
    const open = (): void => {
      drawer.hidden = false;
      backdrop.hidden = false;
      drawer.setAttribute('aria-hidden', 'false');
      void this.refreshModelsList();
    };
    const close = (): void => {
      drawer.hidden = true;
      backdrop.hidden = true;
      drawer.setAttribute('aria-hidden', 'true');
    };
    byId('models-btn').addEventListener('click', open);
    byId('drawer-close').addEventListener('click', close);
    backdrop.addEventListener('click', close);
    window.addEventListener('keydown', (event) => {
      if (event.key === 'Escape' && !drawer.hidden) close();
    });
    void this.refreshModelsList();
  }

  private async refreshModelsList(): Promise<void> {
    const ids = await modelCache.cachedIds();
    const previous = this.cachedIds;
    const next = new Set(ids);
    const changed = previous.size !== next.size || ids.some((id) => !previous.has(id));
    this.cachedIds = next;
    if (this.modelsList) this.modelsList.replaceChildren(...MODELS.map((entry) => this.buildModelRow(entry)));
    this.root.querySelectorAll<HTMLElement>('.model-note').forEach((note) => {
      const id = note.dataset.modelId;
      if (id) note.textContent = this.cachedIds.has(id) ? 'Cached and ready.' : 'Not cached; local fallback or explicit model import is required.';
    });
    if (changed) this.callbacks.onModelsChange?.();
  }

  private buildModelRow(entry: ModelEntry): HTMLElement {
    const cached = this.cachedIds.has(entry.id);
    const row = element('article', 'model');
    row.dataset.modelId = entry.id;
    const name = element('div', 'model__name', entry.name);
    const purpose = element('div', 'model__purpose', entry.purposeLabel);
    const description = element('p', 'model__description', `${entry.sizeMB} MB · ${entry.description}`);
    const status = element('span', 'model__status', cached ? 'Cached' : entry.url ? 'Not downloaded' : 'Self-hosted ONNX required');
    const progress = element('progress', 'model__progress');
    progress.max = 1;
    progress.value = 0;
    progress.hidden = true;
    const action = button(cached ? 'Clear cache' : entry.url ? 'Download' : 'Import ONNX');
    const importAction = button('Import ONNX', 'btn btn--tiny');
    const fileInput = element('input');
    fileInput.type = 'file';
    fileInput.accept = '.onnx,application/octet-stream';
    fileInput.hidden = true;
    fileInput.addEventListener('change', () => {
      const file = fileInput.files?.[0];
      if (file) void this.handleModelImport(entry, file, importAction, status, progress);
      fileInput.value = '';
    });
    action.addEventListener('click', () => {
      if (!cached && !entry.url) fileInput.click();
      else void this.handleModelAction(entry, action, status, progress, cached);
    });
    importAction.addEventListener('click', () => fileInput.click());
    const head = element('div', 'model__head');
    const title = element('div');
    title.append(name, purpose);
    const actions = element('div', 'model__actions');
    actions.append(importAction, action);
    head.append(title, actions);
    row.append(head, description, progress, status, fileInput);
    if (entry.license || entry.sourceUrl) {
      const provenance = element('p', 'model__provenance');
      if (entry.license) provenance.append(element('span', '', entry.license));
      if (entry.sourceUrl) {
        const source = element('a', 'model__source', 'Source & license');
        source.href = entry.licenseUrl ?? entry.sourceUrl;
        source.target = '_blank';
        source.rel = 'noopener noreferrer';
        provenance.append(source);
      }
      row.append(provenance);
    }
    return row;
  }

  private async handleModelAction(
    entry: ModelEntry,
    action: HTMLButtonElement,
    status: HTMLElement,
    progress: HTMLProgressElement,
    wasCached: boolean,
  ): Promise<void> {
    action.disabled = true;
    progress.hidden = false;
    try {
      if (wasCached) {
        await modelCache.clear(entry.id);
        status.textContent = 'Cache cleared';
      } else {
        if (!entry.url) throw new Error('Choose a local ONNX file instead');
        status.textContent = 'Downloading model…';
        progress.removeAttribute('value');
        await modelCache.download(entry, (bytes, total) => {
          if (total > 0) {
            progress.value = Math.min(1, bytes / total);
            status.textContent = `${(bytes / 1048576).toFixed(1)} / ${(total / 1048576).toFixed(1)} MB`;
          } else {
            progress.removeAttribute('value');
            status.textContent = `${(bytes / 1048576).toFixed(1)} MB downloaded`;
          }
        });
        status.textContent = 'Cached';
      }
      await this.refreshModelsList();
    } catch (error) {
      status.textContent = error instanceof Error ? error.message : 'Model operation failed';
      action.textContent = wasCached ? 'Clear cache' : entry.url ? 'Retry' : 'Import ONNX';
      action.disabled = false;
    } finally {
      progress.hidden = true;
    }
  }

  private async handleModelImport(
    entry: ModelEntry,
    file: File,
    action: HTMLButtonElement,
    status: HTMLElement,
    progress: HTMLProgressElement,
  ): Promise<void> {
    if (file.size === 0) {
      status.textContent = 'The selected ONNX file is empty';
      return;
    }
    action.disabled = true;
    status.textContent = `Importing ${(file.size / 1048576).toFixed(1)} MB…`;
    try {
      const buffer = await file.arrayBuffer();
      // A user-selected local file may be a different compatible export. Remote
      // downloads always use the configured digest; custom imports are explicit.
      await modelCache.store(entry, buffer, undefined, false);
      status.textContent = 'Cached locally · custom import';
      await this.refreshModelsList();
    } catch (error) {
      status.textContent = error instanceof Error ? error.message : 'Could not import ONNX file';
      action.disabled = false;
    } finally {
      progress.hidden = true;
    }
  }
}
