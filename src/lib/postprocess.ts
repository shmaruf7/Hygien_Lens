// Pre- and post-processing for Ultralytics YOLO ONNX models.
//
// Two output layouts are supported:
//   end2end  [1, N, 6]          rows of x1, y1, x2, y2, score, class
//            YOLO26 exports this by default: no NMS needed.
//   raw      [1, 4 + nc, A]     YOLOv8 / YOLO11 style: cx, cy, w, h, then a
//            score per class for each of A anchors (8400 at 640×640). NMS is run here.
// A transposed raw layout [1, A, 4 + nc] is also accepted.

import { ruleOf } from "./classes";
import { ioa, iou } from "./geometry";
import type { Detection, Letterbox, OutputFormat } from "./types";

/**
 * How a picture is fitted into the model input. With `rect` the input takes the
 * picture's own shape (sides rounded up to the model's stride of 32) instead of a
 * padded square, which saves about 40% of the work on a 16:9 camera.
 */
export function letterboxParams(srcW: number, srcH: number, size: number, rect = false): Letterbox {
  const scale = Math.min(size / srcW, size / srcH);
  const nw = Math.round(srcW * scale);
  const nh = Math.round(srcH * scale);
  const fit = (n: number) => (rect ? Math.max(32, Math.ceil(n / 32) * 32) : size);
  const inW = fit(nw);
  const inH = fit(nh);
  return {
    inW,
    inH,
    scale,
    padX: Math.floor((inW - nw) / 2),
    padY: Math.floor((inH - nh) / 2),
    srcW,
    srcH,
  };
}

/** RGBA bytes → normalised CHW float32, written into `out`. */
export function rgbaToCHW(rgba: Uint8ClampedArray, out: Float32Array) {
  const plane = rgba.length / 4;
  for (let i = 0, p = 0; p < plane; i += 4, p++) {
    out[p] = rgba[i] / 255;
    out[p + plane] = rgba[i + 1] / 255;
    out[p + 2 * plane] = rgba[i + 2] / 255;
  }
  return out;
}

export function resolveFormat(dims: readonly number[], nc: number, hint: OutputFormat): Exclude<OutputFormat, "auto"> {
  if (hint !== "auto") return hint;
  if (dims.length === 3 && dims[2] === 6 && dims[1] <= 1000) return "end2end";
  return "raw";
}

interface Candidate {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
  score: number;
  cls: number;
}

function toSource(c: Candidate, lb: Letterbox, labels: string[]): Detection {
  const clamp = (v: number, max: number) => Math.min(Math.max(v, 0), max);
  return {
    x1: clamp((c.x1 - lb.padX) / lb.scale, lb.srcW),
    y1: clamp((c.y1 - lb.padY) / lb.scale, lb.srcH),
    x2: clamp((c.x2 - lb.padX) / lb.scale, lb.srcW),
    y2: clamp((c.y2 - lb.padY) / lb.scale, lb.srcH),
    score: c.score,
    cls: c.cls,
    label: labels[c.cls] ?? `class_${c.cls}`,
  };
}

/** Class-aware greedy non-maximum suppression. */
export function nms<T extends Candidate>(cands: T[], iouThr: number, maxDet = 300): T[] {
  cands.sort((a, b) => b.score - a.score);
  const keep: T[] = [];
  const removed = new Uint8Array(cands.length);
  for (let i = 0; i < cands.length && keep.length < maxDet; i++) {
    if (removed[i]) continue;
    const a = cands[i];
    keep.push(a);
    for (let j = i + 1; j < cands.length; j++) {
      if (removed[j] || cands[j].cls !== a.cls) continue;
      if (iou(a, cands[j]) > iouThr) removed[j] = 1;
    }
  }
  return keep;
}

/**
 * The larger passes are there to find small things. On big, close-up items they
 * mostly add mistakes, so from those passes only boxes shorter than this share
 * of the picture's longest side are used (chosen on the validation set).
 */
export const SMALL_ITEM = 0.12;

/**
 * Joins the results of several passes over one image. Two boxes describe the
 * same thing when they are of one kind ("gloves" and "no_gloves" are both about
 * a hand) and overlap, or one lies mostly inside the other. The most confident wins.
 */
export function mergePasses(dets: Detection[], iouThr: number): Detection[] {
  const kind = (d: Detection) => ruleOf(d.label) ?? d.label;
  const keep: Detection[] = [];
  for (const d of [...dets].sort((a, b) => b.score - a.score)) {
    const same = keep.some((k) => {
      if (kind(k) !== kind(d)) return false;
      if (iou(k, d) > iouThr) return true;
      // people really do stand in front of each other, so only items use containment
      return d.label !== "person" && Math.max(ioa(k, d), ioa(d, k)) > 0.7;
    });
    if (!same) keep.push(d);
  }
  return keep;
}

export function decode(
  data: Float32Array,
  dims: readonly number[],
  labels: string[],
  lb: Letterbox,
  opts: { conf: number; iou: number; format: OutputFormat },
): Detection[] {
  const nc = labels.length;
  const format = resolveFormat(dims, nc, opts.format);
  const out: Candidate[] = [];

  if (format === "end2end") {
    const n = dims[1];
    const stride = dims[2];
    for (let i = 0; i < n; i++) {
      const o = i * stride;
      const score = data[o + 4];
      if (score < opts.conf) continue;
      out.push({ x1: data[o], y1: data[o + 1], x2: data[o + 2], y2: data[o + 3], score, cls: Math.round(data[o + 5]) });
    }
    return out.map((c) => toSource(c, lb, labels));
  }

  // raw: work out which axis holds the channels
  let channels: number;
  let anchors: number;
  let channelFirst: boolean;
  if (dims[1] === 4 + nc || (dims[1] < dims[2] && dims[2] !== 4 + nc)) {
    channels = dims[1];
    anchors = dims[2];
    channelFirst = true;
  } else {
    channels = dims[2];
    anchors = dims[1];
    channelFirst = false;
  }
  const numCls = Math.min(nc || channels - 4, channels - 4);
  const at = channelFirst ? (c: number, a: number) => data[c * anchors + a] : (c: number, a: number) => data[a * channels + c];

  for (let a = 0; a < anchors; a++) {
    let best = 0;
    let bestCls = -1;
    for (let c = 0; c < numCls; c++) {
      const s = at(4 + c, a);
      if (s > best) {
        best = s;
        bestCls = c;
      }
    }
    if (best < opts.conf) continue;
    const x = at(0, a);
    const y = at(1, a);
    const w = at(2, a);
    const h = at(3, a);
    out.push({ x1: x - w / 2, y1: y - h / 2, x2: x + w / 2, y2: y + h / 2, score: best, cls: bestCls });
  }
  return nms(out, opts.iou).map((c) => toSource(c, lb, labels));
}

/** IEEE half-precision → float32, for models exported with half=True. */
export function halfToFloat(src: Uint16Array): Float32Array {
  const out = new Float32Array(src.length);
  for (let i = 0; i < src.length; i++) {
    const h = src[i];
    const s = (h & 0x8000) >> 15;
    const e = (h & 0x7c00) >> 10;
    const f = h & 0x03ff;
    let v: number;
    if (e === 0) v = (f / 1024) * 2 ** -14;
    else if (e === 0x1f) v = f ? NaN : Infinity;
    else v = (1 + f / 1024) * 2 ** (e - 15);
    out[i] = s ? -v : v;
  }
  return out;
}
