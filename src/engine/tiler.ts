// Overlap-tile splitting and feathered stitching.
//
// Tile starts are aligned to the far edge so the final row/column does not
// become a one-pixel sliver. During stitching, a tile fades in over the area
// already written by its left/top neighbours. This is deterministic and works
// for both synchronous pixel passes and asynchronous ONNX inference.

export interface TileRect {
  x: number;
  y: number;
  w: number;
  h: number;
  index: number;
  col: number;
  row: number;
}

function starts(length: number, tile: number, overlap: number): number[] {
  if (length <= tile) return [0];
  const step = Math.max(1, tile - overlap);
  const result: number[] = [];
  for (let p = 0; p <= length - tile; p += step) result.push(p);
  const last = length - tile;
  if (result[result.length - 1] !== last) result.push(last);
  return result;
}

/** Split an image into overlapping rectangles covering the full image. */
export function splitTiles(width: number, height: number, tile: number, overlap: number): TileRect[] {
  const safeTile = Math.max(1, Math.floor(tile));
  const safeOverlap = Math.max(0, Math.min(safeTile - 1, Math.floor(overlap)));
  const xs = starts(width, safeTile, safeOverlap);
  const ys = starts(height, safeTile, safeOverlap);
  const tiles: TileRect[] = [];
  let index = 0;
  for (let row = 0; row < ys.length; row++) {
    for (let col = 0; col < xs.length; col++) {
      const x = xs[col];
      const y = ys[row];
      tiles.push({
        x,
        y,
        w: Math.min(safeTile, width - x),
        h: Math.min(safeTile, height - y),
        index: index++,
        col,
        row,
      });
    }
  }
  return tiles;
}

export interface StitchOptions {
  outW: number;
  outH: number;
  tile: number;
  overlap: number;
  /** Fill the supplied RGBA buffer for one output tile. */
  renderTile: (tile: TileRect, out: Uint8ClampedArray) => void | Promise<void>;
  onTile?: (done: number, total: number) => void | Promise<void>;
  cancel?: { cancelled: boolean };
}

function throwIfCancelled(cancel?: { cancelled: boolean }): void {
  if (cancel?.cancelled) throw new DOMException('Cancelled', 'AbortError');
}

/**
 * Render and composite tiles into `target` (RGBA, pre-zeroed).
 * Each pixel is written at least once; internal overlap bands are cross-faded.
 */
export async function stitchTiles(target: Uint8ClampedArray, opts: StitchOptions): Promise<void> {
  const { outW, outH, tile, overlap, renderTile, onTile, cancel } = opts;
  const safeTile = Math.max(1, Math.floor(tile));
  const safeOverlap = Math.max(0, Math.min(safeTile - 1, Math.floor(overlap)));
  const xs = starts(outW, safeTile, safeOverlap);
  const ys = starts(outH, safeTile, safeOverlap);
  const total = xs.length * ys.length;
  let done = 0;

  for (let row = 0; row < ys.length; row++) {
    for (let col = 0; col < xs.length; col++) {
      throwIfCancelled(cancel);
      const x = xs[col];
      const y = ys[row];
      const tw = Math.min(safeTile, outW - x);
      const th = Math.min(safeTile, outH - y);
      const rect: TileRect = { x, y, w: tw, h: th, index: done, col, row };
      const out = new Uint8ClampedArray(tw * th * 4);
      await renderTile(rect, out);
      throwIfCancelled(cancel);

      // The previous tile ends this far into the incoming tile. Using the
      // actual distance also handles the edge-aligned final tile correctly.
      const previous = col > 0 ? xs[col - 1] + Math.min(safeTile, outW - xs[col - 1]) : x;
      const previousY = row > 0 ? ys[row - 1] + Math.min(safeTile, outH - ys[row - 1]) : y;
      const leftFeather = col > 0 ? Math.max(0, previous - x) : 0;
      const topFeather = row > 0 ? Math.max(0, previousY - y) : 0;

      for (let ly = 0; ly < th; ly++) {
        const wy = topFeather > 0 && ly < topFeather ? ly / topFeather : 1;
        const dy = y + ly;
        for (let lx = 0; lx < tw; lx++) {
          const wx = leftFeather > 0 && lx < leftFeather ? lx / leftFeather : 1;
          const weight = wx * wy;
          if (weight <= 0) continue;
          const dx = x + lx;
          const ti = (ly * tw + lx) * 4;
          const di = (dy * outW + dx) * 4;
          if (weight >= 1) {
            target[di] = out[ti];
            target[di + 1] = out[ti + 1];
            target[di + 2] = out[ti + 2];
            target[di + 3] = out[ti + 3];
          } else {
            const oldWeight = 1 - weight;
            target[di] = target[di] * oldWeight + out[ti] * weight;
            target[di + 1] = target[di + 1] * oldWeight + out[ti + 1] * weight;
            target[di + 2] = target[di + 2] * oldWeight + out[ti + 2] * weight;
            target[di + 3] = target[di + 3] * oldWeight + out[ti + 3] * weight;
          }
        }
      }
      done += 1;
      await onTile?.(done, total);
    }
  }
}
