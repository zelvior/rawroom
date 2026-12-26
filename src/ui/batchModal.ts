// Multi-file batch queue modal. Files remain File objects until the worker
// decodes them sequentially; no image data is uploaded by this UI.

import type { BatchFileInput, BatchItemResult, BatchItemStatus } from '../engine/batch';

export interface BatchStartOptions {
  files: BatchFileInput[];
  presetId: string;
  suffix: string;
}

export interface BatchModalCallbacks {
  onStart: (options: BatchStartOptions) => void;
  onCancel: () => void;
  onDownload: (blob: Blob) => void;
}

export interface BatchPresetOption {
  id: string;
  name: string;
}

interface FileRow {
  id: string;
  file: File;
  row: HTMLElement;
  status: HTMLElement;
  progress: HTMLProgressElement;
}

function element<K extends keyof HTMLElementTagNameMap>(tag: K, className = '', text = ''): HTMLElementTagNameMap[K] {
  const node = document.createElement(tag);
  node.className = className;
  node.textContent = text;
  return node;
}

function button(label: string, className = 'btn'): HTMLButtonElement {
  const node = element('button', className, label);
  node.type = 'button';
  return node;
}

export class BatchModal {
  private root: HTMLElement;
  private backdrop: HTMLElement;
  private callbacks: BatchModalCallbacks;
  private input: HTMLInputElement;
  private list: HTMLElement;
  private preset: HTMLSelectElement;
  private suffix: HTMLInputElement;
  private startButton: HTMLButtonElement;
  private chooseButton: HTMLButtonElement;
  private cancelButton: HTMLButtonElement;
  private downloadButton: HTMLButtonElement;
  private rows = new Map<string, FileRow>();
  private files: BatchFileInput[] = [];
  private zip: Blob | null = null;
  private busy = false;
  private nextId = 1;

  constructor(root: HTMLElement, backdrop: HTMLElement, callbacks: BatchModalCallbacks) {
    this.root = root;
    this.backdrop = backdrop;
    this.callbacks = callbacks;
    const panel = element('div', 'modal__panel');
    const header = element('div', 'modal__head');
    header.append(element('h2', 'modal__title', 'Batch processing'));
    const close = button('Close', 'btn btn--ghost');
    close.addEventListener('click', () => this.close());
    this.backdrop.addEventListener('click', () => this.close());
    header.append(close);

    this.input = element('input');
    this.input.type = 'file';
    this.input.accept = 'image/png,image/jpeg,image/webp,image/avif';
    this.input.multiple = true;
    this.input.hidden = true;
    this.input.addEventListener('change', () => {
      if (this.input.files) this.addFiles([...this.input.files]);
      this.input.value = '';
    });
    const dropzone = element('div', 'dropzone dropzone--compact');
    dropzone.append(
      element('p', 'dropzone__title', 'Drop images here'),
      element('p', 'dropzone__hint', 'or choose multiple files'),
    );
    const choose = button('Choose images', 'btn btn--tiny');
    this.chooseButton = choose;
    choose.addEventListener('click', () => this.input.click());
    dropzone.append(choose, this.input);
    dropzone.addEventListener('dragover', (event) => {
      event.preventDefault();
      if (event.dataTransfer) event.dataTransfer.dropEffect = 'copy';
    });
    dropzone.addEventListener('drop', (event) => {
      event.preventDefault();
      if (this.busy) return;
      if (event.dataTransfer) this.addFiles([...event.dataTransfer.files]);
    });

    this.preset = element('select', 'select');
    this.preset.setAttribute('aria-label', 'Batch operation preset');
    this.preset.append(this.option('current', 'Current operation stack'));
    const presetField = element('div', 'field');
    presetField.append(element('label', 'field__label', 'Shared preset'), this.preset);
    this.suffix = element('input', 'text-input');
    this.suffix.type = 'text';
    this.suffix.value = '_enhanced';
    this.suffix.maxLength = 40;
    this.suffix.setAttribute('aria-label', 'Output filename suffix');
    const suffixField = element('div', 'field');
    suffixField.append(element('label', 'field__label', 'Filename suffix'), this.suffix);
    const settings = element('div', 'batch-modal__settings');
    settings.append(presetField, suffixField);

    this.list = element('div', 'batch-modal__list');
    this.list.append(element('p', 'batch-modal__empty', 'No files selected.'));
    const actions = element('div', 'modal__actions');
    this.startButton = button('Start batch', 'btn btn--primary');
    this.cancelButton = button('Cancel queue', 'btn btn--danger');
    this.downloadButton = button('Download ZIP', 'btn');
    this.startButton.disabled = true;
    this.cancelButton.disabled = true;
    this.downloadButton.disabled = true;
    this.startButton.addEventListener('click', () => this.start());
    this.cancelButton.addEventListener('click', () => this.callbacks.onCancel());
    this.downloadButton.addEventListener('click', () => {
      if (this.zip) this.callbacks.onDownload(this.zip);
    });
    actions.append(this.startButton, this.cancelButton, this.downloadButton);
    panel.append(header, dropzone, settings, this.list, actions);
    this.root.append(panel);
    this.root.hidden = true;
    this.backdrop.hidden = true;
  }

  open(): void {
    this.root.hidden = false;
    this.backdrop.hidden = false;
    this.root.setAttribute('aria-hidden', 'false');
  }

  close(): void {
    if (this.busy) this.callbacks.onCancel();
    this.root.hidden = true;
    this.backdrop.hidden = true;
    this.root.setAttribute('aria-hidden', 'true');
  }

  setPresets(presets: BatchPresetOption[]): void {
    const selected = this.preset.value;
    this.preset.replaceChildren(this.option('current', 'Current operation stack'));
    for (const preset of presets) this.preset.append(this.option(preset.id, preset.name));
    if ([...this.preset.options].some((option) => option.value === selected)) this.preset.value = selected;
  }

  setExportNote(text: string): void {
    let note = this.root.querySelector<HTMLElement>('.batch-modal__export-note');
    if (!note) {
      note = element('p', 'note batch-modal__export-note');
      this.root.querySelector('.modal__panel')?.append(note);
    }
    note.textContent = text;
  }

  updateFile(
    id: string,
    status: BatchItemStatus,
    message = '',
    step?: number,
    steps?: number,
  ): void {
    const row = this.rows.get(id);
    if (!row) return;
    row.status.textContent = message || status;
    row.row.dataset.status = status;
    if (step !== undefined && steps !== undefined && steps > 0) {
      row.progress.hidden = false;
      row.progress.max = 1;
      row.progress.value = Math.min(1, step / steps);
    } else row.progress.hidden = true;
  }

  setBusy(busy: boolean): void {
    this.busy = busy;
    this.startButton.disabled = busy || this.files.length === 0;
    this.chooseButton.disabled = busy;
    this.input.disabled = busy;
    this.preset.disabled = busy;
    this.suffix.disabled = busy;
    this.cancelButton.disabled = !busy;
    this.downloadButton.disabled = busy || !this.zip;
  }

  setResult(zip: ArrayBuffer | null, items: BatchItemResult[]): void {
    this.zip = zip ? new Blob([zip], { type: 'application/zip' }) : null;
    for (const item of items) {
      this.updateFile(item.id, item.status, item.message || item.status);
    }
    this.setBusy(false);
    this.downloadButton.disabled = !this.zip || !items.some((item) => item.status === 'done');
  }

  setCancelled(ids: string[]): void {
    const cancelled = new Set(ids);
    for (const [id, row] of this.rows) {
      if (cancelled.has(id) && row.row.dataset.status !== 'done') {
        this.updateFile(id, 'cancelled', 'Cancelled');
      }
    }
    this.setBusy(false);
    this.downloadButton.disabled = true;
  }

  setError(message: string): void {
    this.setBusy(false);
    this.cancelButton.disabled = true;
    this.updateFile('batch', 'failed', message);
    let error = this.root.querySelector<HTMLElement>('.batch-modal__error');
    if (!error) {
      error = element('p', 'notice notice--error batch-modal__error');
      this.root.querySelector('.modal__panel')?.prepend(error);
    }
    error.textContent = message;
    error.hidden = false;
  }

  private option(id: string, label: string): HTMLOptionElement {
    const option = element('option', '', label);
    option.value = id;
    return option;
  }

  private addFiles(files: File[]): void {
    if (this.busy) return;
    this.root.querySelector<HTMLElement>('.batch-modal__error')?.setAttribute('hidden', '');
    const images = files.filter((file) => file.type.startsWith('image/'));
    if (images.length !== files.length) this.setError('Some selected files are not supported images.');
    for (const file of images) {
      const id = `batch-${this.nextId++}`;
      const input: BatchFileInput = { id, name: file.name, file };
      this.files.push(input);
      const row = element('article', 'batch-file');
      const title = element('div', 'batch-file__title', file.name);
      const status = element('span', 'batch-file__status', 'Queued');
      const progress = element('progress', 'batch-file__progress');
      progress.max = 1;
      progress.value = 0;
      progress.hidden = true;
      row.append(title, status, progress);
      this.list.append(row);
      this.rows.set(id, { id, file, row, status, progress });
      this.updateFile(id, 'queued');
    }
    this.list.querySelector('.batch-modal__empty')?.remove();
    this.zip = null;
    this.downloadButton.disabled = true;
    this.startButton.disabled = this.busy || this.files.length === 0;
  }

  private start(): void {
    if (this.files.length === 0 || this.busy) return;
    this.root.querySelector<HTMLElement>('.batch-modal__error')?.setAttribute('hidden', '');
    this.zip = null;
    this.downloadButton.disabled = true;
    for (const input of this.files) this.updateFile(input.id, 'queued');
    this.callbacks.onStart({
      files: this.files.map((input) => ({ ...input })),
      presetId: this.preset.value,
      suffix: this.suffix.value || '_enhanced',
    });
  }
}
