// Pan/zoom viewport with before/after split, brush overlay, and face ROI selection.

import type { FaceBox } from '../engine/faceRestore';

const DISPLAY_MAX = 2048;
export type ViewportMode = 'pan' | 'brush' | 'face';

function required(id: string): HTMLElement {
  const element = document.getElementById(id);
  if (!element) throw new Error(`Missing required element #${id}`);
  return element;
}

function element<K extends keyof HTMLElementTagNameMap>(tag: K, className = '', text = ''): HTMLElementTagNameMap[K] {
  const node = document.createElement(tag);
  node.className = className;
  node.textContent = text;
  return node;
}

export class Viewport {
  private stage: HTMLElement;
  private transform: HTMLElement;
  private before: HTMLCanvasElement;
  private after: HTMLCanvasElement;
  private maskCanvas: HTMLCanvasElement;
  private divider: HTMLElement;
  private dividerHandle: HTMLElement;
  private empty: HTMLElement;
  private faceRoi: HTMLElement;

  private logicalWidth = 0;
  private logicalHeight = 0;
  private viewScale = 1;
  private translateX = 0;
  private translateY = 0;
  private split = 0.5;
  private mode: ViewportMode = 'pan';
  private spacePan = false;
  private dragging: 'pan' | 'face' | 'split' | null = null;
  private lastX = 0;
  private lastY = 0;
  private faceStart: { x: number; y: number } | null = null;
  private faceCallback: ((box: FaceBox) => void) | null = null;

  constructor() {
    this.stage = required('viewport-stage');
    this.transform = required('stage-transform');
    this.before = required('canvas-before') as HTMLCanvasElement;
    this.after = required('canvas-after') as HTMLCanvasElement;
    this.maskCanvas = required('mask-canvas') as HTMLCanvasElement;
    this.divider = required('stage-divider');
    this.dividerHandle = required('stage-divider-handle');
    this.empty = required('viewport-empty');
    this.faceRoi = required('face-roi');
    this.mountToolbar();
    this.bindEvents();
  }

  get hasImage(): boolean {
    return this.logicalWidth > 0 && this.logicalHeight > 0;
  }

  getLogicalSize(): { width: number; height: number } {
    return { width: this.logicalWidth, height: this.logicalHeight };
  }

  showEmpty(show: boolean): void {
    this.empty.hidden = show;
    this.stage.hidden = !show;
  }

  setInteractionMode(mode: ViewportMode): void {
    this.mode = mode;
    this.stage.dataset.interaction = mode;
    if (mode !== 'face') this.hideFaceRoi();
  }

  setSpacePan(value: boolean): void {
    this.spacePan = value;
    this.stage.classList.toggle('is-space-pan', value);
  }

  setFaceBoxCallback(callback: (box: FaceBox) => void): void {
    this.faceCallback = callback;
  }

  /** Convert a client point to logical image coordinates, or null outside. */
  clientToImage(clientX: number, clientY: number): { x: number; y: number } | null {
    const point = this.imagePoint(clientX, clientY);
    if (point.x < 0 || point.y < 0 || point.x > this.logicalWidth || point.y > this.logicalHeight) return null;
    return point;
  }

  setImages(
    width: number,
    height: number,
    beforeBitmap: ImageBitmap | null,
    afterBitmap: ImageBitmap | null,
  ): void {
    this.logicalWidth = width;
    this.logicalHeight = height;
    this.stage.hidden = false;
    this.empty.hidden = true;
    const previewScale = Math.min(1, DISPLAY_MAX / width, DISPLAY_MAX / height);
    const canvasWidth = Math.max(1, Math.round(width * previewScale));
    const canvasHeight = Math.max(1, Math.round(height * previewScale));
    this.transform.style.width = `${width}px`;
    this.transform.style.height = `${height}px`;
    for (const canvas of [this.before, this.after]) {
      canvas.width = canvasWidth;
      canvas.height = canvasHeight;
      canvas.style.width = `${width}px`;
      canvas.style.height = `${height}px`;
    }
    this.maskCanvas.style.width = `${width}px`;
    this.maskCanvas.style.height = `${height}px`;
    this.draw(this.before, beforeBitmap);
    this.draw(this.after, afterBitmap);
    this.setSplit(this.split);
    this.fit();
  }

  setAfter(bitmap: ImageBitmap | null): void {
    this.draw(this.after, bitmap);
  }

  setBefore(bitmap: ImageBitmap | null): void {
    this.draw(this.before, bitmap);
  }

  fit(): void {
    if (!this.hasImage) return;
    const rect = this.stage.getBoundingClientRect();
    const availableWidth = Math.max(1, rect.width - 48);
    const availableHeight = Math.max(1, rect.height - 48);
    this.viewScale = Math.min(availableWidth / this.logicalWidth, availableHeight / this.logicalHeight, 4);
    this.translateX = (rect.width - this.logicalWidth * this.viewScale) / 2;
    this.translateY = (rect.height - this.logicalHeight * this.viewScale) / 2;
    this.applyTransform();
  }

  zoomTo(level: number): void {
    if (!this.hasImage) return;
    const rect = this.stage.getBoundingClientRect();
    const centerImageX = (rect.width / 2 - this.translateX) / this.viewScale;
    const centerImageY = (rect.height / 2 - this.translateY) / this.viewScale;
    this.viewScale = Math.min(8, Math.max(0.05, level));
    this.translateX = rect.width / 2 - centerImageX * this.viewScale;
    this.translateY = rect.height / 2 - centerImageY * this.viewScale;
    this.applyTransform();
  }

  zoomBy(factor: number, clientX?: number, clientY?: number): void {
    if (!this.hasImage) return;
    const rect = this.stage.getBoundingClientRect();
    const originX = clientX === undefined ? rect.width / 2 : clientX - rect.left;
    const originY = clientY === undefined ? rect.height / 2 : clientY - rect.top;
    const previous = this.viewScale;
    this.viewScale = Math.min(8, Math.max(0.05, previous * factor));
    const ratio = this.viewScale / previous;
    this.translateX = originX - (originX - this.translateX) * ratio;
    this.translateY = originY - (originY - this.translateY) * ratio;
    this.applyTransform();
  }

  getSplit(): number {
    return this.split;
  }

  setSplit(value: number): void {
    this.split = Math.min(1, Math.max(0, value));
    const percent = this.split * 100;
    this.after.style.clipPath = `inset(0 ${100 - percent}% 0 0)`;
    this.divider.style.left = `${percent}%`;
  }

  private draw(canvas: HTMLCanvasElement, bitmap: ImageBitmap | null): void {
    const context = canvas.getContext('2d');
    if (!context) return;
    context.clearRect(0, 0, canvas.width, canvas.height);
    if (bitmap) context.drawImage(bitmap, 0, 0, canvas.width, canvas.height);
  }

  private applyTransform(): void {
    this.transform.style.transform = `translate(${this.translateX}px, ${this.translateY}px) scale(${this.viewScale})`;
    const inverse = 1 / this.viewScale;
    this.dividerHandle.style.transform = `translate(-50%, -50%) scale(${inverse})`;
    this.divider.style.width = `${2 * inverse}px`;
    this.divider.style.marginLeft = `${-inverse}px`;
  }

  private imagePoint(clientX: number, clientY: number): { x: number; y: number } {
    const rect = this.stage.getBoundingClientRect();
    return {
      x: (clientX - rect.left - this.translateX) / this.viewScale,
      y: (clientY - rect.top - this.translateY) / this.viewScale,
    };
  }

  private bindEvents(): void {
    this.stage.addEventListener(
      'wheel',
      (event: WheelEvent) => {
        if (!this.hasImage) return;
        event.preventDefault();
        this.zoomBy(event.deltaY < 0 ? 1.1 : 1 / 1.1, event.clientX, event.clientY);
      },
      { passive: false },
    );

    this.stage.addEventListener('pointerdown', (event: PointerEvent) => {
      if (!this.hasImage || (event.target as HTMLElement).closest('.viewport__toolbar')) return;
      if (this.mode === 'brush' && !this.spacePan) return;
      const point = this.imagePoint(event.clientX, event.clientY);
      if (this.mode === 'face' && !this.spacePan && event.button === 0) {
        event.preventDefault();
        this.dragging = 'face';
        this.faceStart = point;
        this.lastX = event.clientX;
        this.lastY = event.clientY;
        this.stage.setPointerCapture(event.pointerId);
        this.updateFaceRoi(point, point);
        return;
      }
      this.dragging = 'pan';
      this.lastX = event.clientX;
      this.lastY = event.clientY;
      this.stage.setPointerCapture(event.pointerId);
      event.preventDefault();
    });

    this.divider.addEventListener('pointerdown', (event: PointerEvent) => {
      if (!this.hasImage || event.button !== 0) return;
      event.preventDefault();
      event.stopPropagation();
      this.dragging = 'split';
      this.stage.setPointerCapture(event.pointerId);
    });

    this.stage.addEventListener('pointermove', (event: PointerEvent) => {
      if (!this.dragging) return;
      if (this.dragging === 'split') {
        const point = this.imagePoint(event.clientX, event.clientY);
        this.setSplit(point.x / this.logicalWidth);
        return;
      }
      if (this.dragging === 'face' && this.faceStart) {
        this.updateFaceRoi(this.faceStart, this.imagePoint(event.clientX, event.clientY));
        return;
      }
      this.translateX += event.clientX - this.lastX;
      this.translateY += event.clientY - this.lastY;
      this.lastX = event.clientX;
      this.lastY = event.clientY;
      this.applyTransform();
    });

    const end = (event: PointerEvent): void => {
      if (this.dragging === 'face' && this.faceStart) {
        const endPoint = this.imagePoint(event.clientX, event.clientY);
        this.finishFace(this.faceStart, endPoint);
      }
      if (this.dragging) {
        try {
          this.stage.releasePointerCapture(event.pointerId);
        } catch {
          // Pointer capture may already have been released.
        }
      }
      this.dragging = null;
      this.faceStart = null;
    };
    this.stage.addEventListener('pointerup', end);
    this.stage.addEventListener('pointercancel', end);
    window.addEventListener('resize', () => this.fit());
  }

  private updateFaceRoi(start: { x: number; y: number }, end: { x: number; y: number }): void {
    const x = Math.min(start.x, end.x);
    const y = Math.min(start.y, end.y);
    const width = Math.abs(end.x - start.x);
    const height = Math.abs(end.y - start.y);
    this.faceRoi.hidden = false;
    this.faceRoi.style.left = `${x}px`;
    this.faceRoi.style.top = `${y}px`;
    this.faceRoi.style.width = `${width}px`;
    this.faceRoi.style.height = `${height}px`;
  }

  private finishFace(start: { x: number; y: number }, end: { x: number; y: number }): void {
    const x = Math.max(0, Math.min(start.x, end.x));
    const y = Math.max(0, Math.min(start.y, end.y));
    const right = Math.min(this.logicalWidth, Math.max(start.x, end.x));
    const bottom = Math.min(this.logicalHeight, Math.max(start.y, end.y));
    const width = right - x;
    const height = bottom - y;
    this.hideFaceRoi();
    if (width < 4 || height < 4 || !this.faceCallback) return;
    this.faceCallback({
      id: `face-${Date.now()}-${Math.round(Math.random() * 1000)}`,
      x: x / this.logicalWidth,
      y: y / this.logicalHeight,
      width: width / this.logicalWidth,
      height: height / this.logicalHeight,
      enabled: true,
      strength: 0.75,
    });
  }

  private hideFaceRoi(): void {
    this.faceRoi.hidden = true;
  }

  private mountToolbar(): void {
    const toolbar = element('div', 'viewport__toolbar');
    const add = (label: string, title: string, action: () => void): void => {
      const control = element('button', 'btn btn--tiny', label);
      control.type = 'button';
      control.title = title;
      control.addEventListener('click', action);
      toolbar.append(control);
    };
    add('−', 'Zoom out', () => this.zoomBy(1 / 1.25));
    add('+', 'Zoom in', () => this.zoomBy(1.25));
    add('Fit', 'Fit to screen', () => this.fit());
    add('100%', 'Actual size', () => this.zoomTo(1));
    add('200%', '200% zoom', () => this.zoomTo(2));
    this.stage.append(toolbar);
  }
}
