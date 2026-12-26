// Canvas brush/eraser overlay for ROI inpainting and manual alpha touch-up.
// The mask is stored at source resolution; the display canvas is capped so a
// large source does not require another full-resolution canvas allocation.

import { emptyMask, type MaskData } from '../engine/inpaint';

export type BrushMode = 'add' | 'erase';

export interface BrushSettings {
  size: number;
  hardness: number;
  mode: BrushMode;
}

export interface MaskBrushOptions {
  canvas: HTMLCanvasElement;
  stage: HTMLElement;
  getPoint: (clientX: number, clientY: number) => { x: number; y: number } | null;
  getDisplaySize: () => { width: number; height: number };
  onChange: (mask: MaskData) => void;
}

const DISPLAY_MASK_MAX = 2048;

function clamp(value: number, min: number, max: number): number {
  return value < min ? min : value > max ? max : value;
}

export class MaskBrush {
  private canvas: HTMLCanvasElement;
  private stage: HTMLElement;
  private getPoint: MaskBrushOptions['getPoint'];
  private getDisplaySize: MaskBrushOptions['getDisplaySize'];
  private onChange: MaskBrushOptions['onChange'];
  private mask: MaskData = emptyMask();
  private settings: BrushSettings = { size: 36, hardness: 0.65, mode: 'add' };
  private active = false;
  private drawing = false;
  private last: { x: number; y: number } | null = null;
  private listeners = new AbortController();
  private displayWidth = 1;
  private displayHeight = 1;

  constructor(options: MaskBrushOptions) {
    this.canvas = options.canvas;
    this.stage = options.stage;
    this.getPoint = options.getPoint;
    this.getDisplaySize = options.getDisplaySize;
    this.onChange = options.onChange;
    this.canvas.style.pointerEvents = 'none';
    this.canvas.hidden = true;
    this.bind();
  }

  getMask(): MaskData {
    return { width: this.mask.width, height: this.mask.height, data: new Uint8Array(this.mask.data) };
  }

  getSettings(): BrushSettings {
    return { ...this.settings };
  }

  setImage(width: number, height: number): void {
    this.mask.data.fill(0);
    this.mask = emptyMask(width, height);
    this.displayWidth = Math.max(1, width);
    this.displayHeight = Math.max(1, height);
    this.resizeCanvas(width, height);
    this.setDisplaySize(this.displayWidth, this.displayHeight);
    this.redraw();
  }

  setMask(mask: MaskData): void {
    this.mask.data.fill(0);
    this.mask = { width: mask.width, height: mask.height, data: new Uint8Array(mask.data) };
    this.resizeCanvas(mask.width, mask.height);
    this.redraw();
  }

  setDisplaySize(width: number, height: number): void {
    this.displayWidth = Math.max(1, width);
    this.displayHeight = Math.max(1, height);
    this.canvas.style.width = `${this.displayWidth}px`;
    this.canvas.style.height = `${this.displayHeight}px`;
  }

  configure(settings: Partial<BrushSettings>): void {
    this.settings = {
      size: clamp(settings.size ?? this.settings.size, 4, 240),
      hardness: clamp(settings.hardness ?? this.settings.hardness, 0, 1),
      mode: settings.mode ?? this.settings.mode,
    };
  }

  setActive(active: boolean): void {
    this.active = active;
    this.canvas.hidden = !active;
    this.canvas.classList.toggle('is-active', active);
    if (!active) {
      this.drawing = false;
      this.last = null;
    }
  }

  adjustSize(delta: number): number {
    this.configure({ size: this.settings.size + delta });
    return this.settings.size;
  }

  clear(): void {
    this.mask.data.fill(0);
    this.redraw();
    this.commit();
  }

  invert(): void {
    for (let index = 0; index < this.mask.data.length; index++) {
      this.mask.data[index] = this.mask.data[index] === 0 ? 255 : 0;
    }
    this.redraw();
    this.commit();
  }

  dispose(): void {
    this.listeners.abort();
    this.mask.data.fill(0);
    this.canvas.width = 0;
    this.canvas.height = 0;
  }

  private resizeCanvas(width: number, height: number): void {
    const scale = Math.min(1, DISPLAY_MASK_MAX / Math.max(1, width), DISPLAY_MASK_MAX / Math.max(1, height));
    const canvasWidth = Math.max(1, Math.round(width * scale));
    const canvasHeight = Math.max(1, Math.round(height * scale));
    // Assigning dimensions releases the previous canvas backing store.
    this.canvas.width = canvasWidth;
    this.canvas.height = canvasHeight;
  }

  private bind(): void {
    const signal = this.listeners.signal;
    this.stage.addEventListener('pointerdown', (event) => this.pointerDown(event), { signal });
    this.stage.addEventListener('pointermove', (event) => this.pointerMove(event), { signal });
    this.stage.addEventListener('pointerup', (event) => this.pointerUp(event), { signal });
    this.stage.addEventListener('pointercancel', (event) => this.pointerUp(event), { signal });
  }

  private pointerDown(event: PointerEvent): void {
    if (!this.active || event.button !== 0) return;
    if ((event.target as HTMLElement).closest('.viewport__toolbar, .stage__divider')) return;
    const point = this.getPoint(event.clientX, event.clientY);
    if (!point) return;
    event.preventDefault();
    event.stopPropagation();
    this.drawing = true;
    this.last = point;
    this.stage.setPointerCapture(event.pointerId);
    this.stamp(point);
  }

  private pointerMove(event: PointerEvent): void {
    if (!this.active || !this.drawing) return;
    const point = this.getPoint(event.clientX, event.clientY);
    if (!point) return;
    event.preventDefault();
    event.stopPropagation();
    if (this.last) {
      const distance = Math.hypot(point.x - this.last.x, point.y - this.last.y);
      const steps = Math.max(1, Math.ceil(distance / Math.max(2, this.settings.size / 4)));
      for (let step = 1; step <= steps; step++) {
        this.stamp({
          x: this.last.x + ((point.x - this.last.x) * step) / steps,
          y: this.last.y + ((point.y - this.last.y) * step) / steps,
        });
      }
    } else this.stamp(point);
    this.last = point;
  }

  private pointerUp(event: PointerEvent): void {
    if (!this.drawing) return;
    event.preventDefault();
    event.stopPropagation();
    this.drawing = false;
    this.last = null;
    try {
      this.stage.releasePointerCapture(event.pointerId);
    } catch {
      // Pointer capture may already have been released.
    }
    this.commit();
  }

  private stamp(point: { x: number; y: number }): void {
    const display = this.getDisplaySize();
    if (display.width <= 0 || display.height <= 0) return;
    const maskX = (point.x / display.width) * this.mask.width;
    const maskY = (point.y / display.height) * this.mask.height;
    const radius = Math.max(1, (this.settings.size / 2) * (this.mask.width / display.width));
    const minX = Math.max(0, Math.floor(maskX - radius));
    const minY = Math.max(0, Math.floor(maskY - radius));
    const maxX = Math.min(this.mask.width - 1, Math.ceil(maskX + radius));
    const maxY = Math.min(this.mask.height - 1, Math.ceil(maskY + radius));
    if (maxX < minX || maxY < minY) return;
    const inner = radius * this.settings.hardness;
    for (let y = minY; y <= maxY; y++) {
      for (let x = minX; x <= maxX; x++) {
        const distance = Math.hypot(x + 0.5 - maskX, y + 0.5 - maskY);
        if (distance > radius) continue;
        let alpha = 255;
        if (distance > inner && radius > inner) {
          const t = (distance - inner) / (radius - inner);
          alpha = Math.round(255 * (1 - t * t * (3 - 2 * t)));
        }
        const index = y * this.mask.width + x;
        if (this.settings.mode === 'add') this.mask.data[index] = Math.max(this.mask.data[index], alpha);
        else this.mask.data[index] = Math.round(this.mask.data[index] * (1 - alpha / 255));
      }
    }
    this.drawRegion(minX, minY, maxX - minX + 1, maxY - minY + 1);
  }

  /** Draw a mask-space rectangle into the capped display canvas. */
  private drawRegion(x: number, y: number, width: number, height: number): void {
    const context = this.canvas.getContext('2d');
    if (!context || this.canvas.width < 1 || this.canvas.height < 1) return;
    const canvasX = Math.max(0, Math.floor((x / this.mask.width) * this.canvas.width));
    const canvasY = Math.max(0, Math.floor((y / this.mask.height) * this.canvas.height));
    const canvasRight = Math.min(this.canvas.width, Math.ceil(((x + width) / this.mask.width) * this.canvas.width));
    const canvasBottom = Math.min(this.canvas.height, Math.ceil(((y + height) / this.mask.height) * this.canvas.height));
    const canvasWidth = Math.max(0, canvasRight - canvasX);
    const canvasHeight = Math.max(0, canvasBottom - canvasY);
    if (canvasWidth === 0 || canvasHeight === 0) return;
    const image = context.createImageData(canvasWidth, canvasHeight);
    for (let row = 0; row < canvasHeight; row++) {
      const maskY = Math.min(this.mask.height - 1, Math.floor(((canvasY + row + 0.5) / this.canvas.height) * this.mask.height));
      for (let column = 0; column < canvasWidth; column++) {
        const maskX = Math.min(this.mask.width - 1, Math.floor(((canvasX + column + 0.5) / this.canvas.width) * this.mask.width));
        const alpha = this.mask.data[maskY * this.mask.width + maskX];
        const pixel = (row * canvasWidth + column) * 4;
        image.data[pixel] = 255;
        image.data[pixel + 1] = 90;
        image.data[pixel + 2] = 120;
        image.data[pixel + 3] = Math.round(alpha * 0.58);
      }
    }
    context.putImageData(image, canvasX, canvasY);
    image.data.fill(0);
  }

  private redraw(): void {
    const context = this.canvas.getContext('2d');
    if (!context) return;
    context.clearRect(0, 0, this.canvas.width, this.canvas.height);
    if (this.mask.data.some((value) => value !== 0)) this.drawRegion(0, 0, this.mask.width, this.mask.height);
  }

  private commit(): void {
    this.onChange(this.getMask());
  }
}
