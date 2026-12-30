// Measures how much hair hangs out below a hairnet or chef hat.
//
// A second small model (MediaPipe's selfie multiclass segmenter) marks the hair
// pixels in a crop around one covered head. Hair that is joined to that head and
// lies clearly below the cover is added up. The result is given in units of the
// head's own width squared, so it does not depend on how close the camera is.

import type { Box, LooseHair } from "./types";

/** side of the segmenter's square input */
export const HAIR_SIZE = 256;
/** output channel of the segmenter that means "hair" */
export const HAIR_CLASS = 1;
/** heads narrower than this many pixels have too little detail to judge */
export const MIN_HEAD = 18;

const span = (b: Box) => Math.max(b.x2 - b.x1, 0.8 * (b.y2 - b.y1));

/** The square around a head box that is given to the segmenter, in picture pixels. */
export function hairCrop(head: Box): { x: number; y: number; side: number } {
  const side = 3.4 * span(head);
  return { x: (head.x1 + head.x2) / 2 - side / 2, y: head.y2 - 0.36 * side, side };
}

/** [1, 256, 256, C] scores → 1 where hair is the most likely class */
export function hairMask(scores: Float32Array): Uint8Array {
  const n = HAIR_SIZE * HAIR_SIZE;
  const ch = scores.length / n;
  const out = new Uint8Array(n);
  for (let i = 0; i < n; i++) {
    const o = i * ch;
    let best = 0;
    for (let c = 1; c < ch; c++) if (scores[o + c] > scores[o + best]) best = c;
    out[i] = best === HAIR_CLASS ? 1 : 0;
  }
  return out;
}

const distance = (b: Box, x: number, y: number) =>
  Math.hypot(Math.max(b.x1 - x, x - b.x2, 0), Math.max(b.y1 - y, y - b.y2, 0));

/**
 * @param mask   hair mask of the crop from hairCrop(head)
 * @param others the other heads in the picture: hair nearer to one of them is theirs
 */
export function measureLooseHair(mask: Uint8Array, head: Box, others: Box[], imgW: number, imgH: number): Omit<LooseHair, "tooMuch"> {
  const N = HAIR_SIZE;
  const { x, y, side } = hairCrop(head);
  const k = N / side;
  const toCrop = (b: Box): Box => ({ x1: (b.x1 - x) * k, y1: (b.y1 - y) * k, x2: (b.x2 - x) * k, y2: (b.y2 - y) * k });
  const me = toCrop(head);
  const pic = toCrop({ x1: 0, y1: 0, x2: imgW, y2: imgH }); // the rest of the crop is padding
  const near = others.map(toCrop).filter((b) => b.x2 > -N / 2 && b.x1 < 1.5 * N && b.y2 > -N / 2 && b.y1 < 1.5 * N);
  const w = span(me);

  // hair of this head: 1 = candidate, 2 = joined to the head
  const m = new Uint8Array(N * N);
  const stack: number[] = [];
  for (let i = 0; i < m.length; i++) {
    if (!mask[i]) continue;
    const px = (i % N) + 0.5;
    const py = Math.floor(i / N) + 0.5;
    if (px < pic.x1 || px > pic.x2 || py < pic.y1 || py > pic.y2) continue;
    const d = distance(me, px, py);
    if (near.some((b) => distance(b, px, py) < d)) continue;
    m[i] = 1;
    if (d < 0.25 * w) {
      m[i] = 2;
      stack.push(i);
    }
  }
  while (stack.length) {
    const i = stack.pop()!;
    const c = i % N;
    for (const j of [c > 0 ? i - 1 : -1, c < N - 1 ? i + 1 : -1, i - N, i + N]) {
      if (j >= 0 && j < m.length && m[j] === 1) {
        m[j] = 2;
        stack.push(j);
      }
    }
  }

  // Hair just under the rim is normal, so counting starts a little below it.
  const from = me.y2 + 0.15 * w;
  let n = 0;
  let x1 = N;
  let y1 = N;
  let x2 = 0;
  let y2 = 0;
  for (let i = 0; i < m.length; i++) {
    if (m[i] !== 2) continue;
    const c = i % N;
    const r = Math.floor(i / N);
    if (r + 0.5 > from) n++;
    if (r + 0.5 > me.y2) {
      x1 = Math.min(x1, c);
      y1 = Math.min(y1, r);
      x2 = Math.max(x2, c + 1);
      y2 = Math.max(y2, r + 1);
    }
  }
  const box = n ? { x1: x + x1 / k, y1: y + y1 / k, x2: x + x2 / k, y2: y + y2 / k } : { ...head };
  return { amount: n / (w * w), box };
}
