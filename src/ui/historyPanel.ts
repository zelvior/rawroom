// Non-destructive operation stack UI.

import {
  cloneOperations,
  operationLabel,
  type PipelineOperation,
} from '../engine/pipeline';

export interface HistoryPanelCallbacks {
  onChange: (operations: PipelineOperation[], structural?: boolean) => void;
  onUndo: () => void;
  onRedo: () => void;
  onSave: () => void;
  onLoad: () => void;
  onSelect?: (operationId: string) => void;
}

function element<K extends keyof HTMLElementTagNameMap>(tag: K, className = '', text = ''): HTMLElementTagNameMap[K] {
  const node = document.createElement(tag);
  node.className = className;
  node.textContent = text;
  return node;
}

function button(label: string, className = 'btn btn--tiny'): HTMLButtonElement {
  const node = element('button', className, label);
  node.type = 'button';
  return node;
}

export class HistoryPanel {
  private root: HTMLElement;
  private callbacks: HistoryPanelCallbacks;
  private operations: PipelineOperation[] = [];
  private undoButton: HTMLButtonElement;
  private redoButton: HTMLButtonElement;
  private list: HTMLElement;
  private selectedId: string | null = null;

  constructor(root: HTMLElement, callbacks: HistoryPanelCallbacks) {
    this.root = root;
    this.callbacks = callbacks;
    const header = element('div', 'history__header');
    const title = element('div', 'history__title', 'Operation stack');
    const actions = element('div', 'history__actions');
    this.undoButton = button('Undo');
    this.redoButton = button('Redo');
    const save = button('Save preset');
    const load = button('Load preset');
    this.undoButton.addEventListener('click', callbacks.onUndo);
    this.redoButton.addEventListener('click', callbacks.onRedo);
    save.addEventListener('click', callbacks.onSave);
    load.addEventListener('click', callbacks.onLoad);
    actions.append(this.undoButton, this.redoButton, save, load);
    header.append(title, actions);
    this.list = element('div', 'history__list');
    this.root.append(header, this.list);
    this.setHistoryState(false, false);
    this.render();
  }

  setOperations(operations: PipelineOperation[]): void {
    this.operations = cloneOperations(operations);
    if (this.selectedId && !this.operations.some((operation) => operation.id === this.selectedId)) this.selectedId = null;
    this.render();
  }

  setSelected(operationId: string | null): void {
    this.selectedId = operationId;
    this.render();
  }

  setHistoryState(canUndo: boolean, canRedo: boolean): void {
    this.undoButton.disabled = !canUndo;
    this.redoButton.disabled = !canRedo;
  }

  private render(): void {
    this.list.replaceChildren();
    if (this.operations.length === 0) {
      this.list.append(element('p', 'history__empty', 'No operations. Add a tool from the sidebar.'));
      return;
    }
    this.operations.forEach((operation, index) => this.list.append(this.row(operation, index)));
  }

  private row(operation: PipelineOperation, index: number): HTMLElement {
    const row = element('article', `history__row${this.selectedId === operation.id ? ' is-selected' : ''}`);
    row.dataset.operationId = operation.id;
    row.addEventListener('click', (event) => {
      if ((event.target as HTMLElement).closest('button, input, select, label')) return;
      this.selectedId = operation.id;
      this.render();
      this.callbacks.onSelect?.(operation.id);
    });
    const header = element('div', 'history__row-head');
    const title = element('div', 'history__row-title', `${index + 1}. ${operationLabel(operation)}`);
    const controls = element('div', 'history__row-controls');

    const visibility = button('', 'history__visibility');
    visibility.setAttribute('aria-label', `${operation.enabled ? 'Hide' : 'Show'} ${operationLabel(operation)}`);
    visibility.setAttribute('aria-pressed', String(operation.enabled));
    visibility.title = operation.enabled ? 'Hide operation' : 'Show operation';
    visibility.append(element('span', `eye-icon${operation.enabled ? ' is-on' : ''}`));
    visibility.addEventListener('click', () => {
      operation.enabled = !operation.enabled;
      this.changed(true);
    });

    const up = button('Up');
    up.disabled = index === 0;
    up.addEventListener('click', () => this.move(index, -1));
    const down = button('Down');
    down.disabled = index === this.operations.length - 1;
    down.addEventListener('click', () => this.move(index, 1));
    const remove = button('Remove', 'btn btn--tiny btn--danger');
    remove.addEventListener('click', () => {
      this.operations = this.operations.filter((item) => item.id !== operation.id);
      this.changed(true);
    });
    controls.append(visibility, up, down, remove);
    header.append(title, controls);

    const blendId = `blend-${operation.id}`;
    const label = element('label', 'history__blend-label', 'Blend');
    label.htmlFor = blendId;
    const value = element('span', 'history__blend-value', `${Math.round(operation.blend * 100)}%`);
    const input = element('input', 'history__blend');
    input.type = 'range';
    input.id = blendId;
    input.min = '0';
    input.max = '100';
    input.step = '1';
    input.value = String(Math.round(operation.blend * 100));
    input.setAttribute('aria-label', `${operationLabel(operation)} blend`);
    input.addEventListener('input', () => {
      operation.blend = Number(input.value) / 100;
      value.textContent = `${input.value}%`;
      this.callbacks.onChange(cloneOperations(this.operations));
    });
    const blend = element('div', 'history__blend-row');
    blend.append(label, value, input);
    row.append(header, blend);
    return row;
  }

  private move(index: number, direction: number): void {
    const destination = index + direction;
    if (destination < 0 || destination >= this.operations.length) return;
    const [operation] = this.operations.splice(index, 1);
    this.operations.splice(destination, 0, operation);
    this.changed(true);
  }

  private changed(structural = false): void {
    if (this.selectedId && !this.operations.some((operation) => operation.id === this.selectedId)) this.selectedId = null;
    this.render();
    this.callbacks.onChange(cloneOperations(this.operations), structural);
  }
}
