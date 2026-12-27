import type { Box } from "./types";

export const area = (b: Box) => Math.max(0, b.x2 - b.x1) * Math.max(0, b.y2 - b.y1);

export function intersection(a: Box, b: Box): number {
  const w = Math.min(a.x2, b.x2) - Math.max(a.x1, b.x1);
  const h = Math.min(a.y2, b.y2) - Math.max(a.y1, b.y1);
  return w > 0 && h > 0 ? w * h : 0;
}

export function iou(a: Box, b: Box): number {
  const i = intersection(a, b);
  if (i === 0) return 0;
  return i / (area(a) + area(b) - i);
}

/** intersection over the area of `item` (how much of item lies inside container) */
export function ioa(item: Box, container: Box): number {
  const a = area(item);
  return a > 0 ? intersection(item, container) / a : 0;
}

export function union(a: Box, b: Box): Box {
  return {
    x1: Math.min(a.x1, b.x1),
    y1: Math.min(a.y1, b.y1),
    x2: Math.max(a.x2, b.x2),
    y2: Math.max(a.y2, b.y2),
  };
}

export const cx = (b: Box) => (b.x1 + b.x2) / 2;
export const cy = (b: Box) => (b.y1 + b.y2) / 2;
export const width = (b: Box) => b.x2 - b.x1;
export const height = (b: Box) => b.y2 - b.y1;

export function contains(b: Box, x: number, y: number) {
  return x >= b.x1 && x <= b.x2 && y >= b.y1 && y <= b.y2;
}
