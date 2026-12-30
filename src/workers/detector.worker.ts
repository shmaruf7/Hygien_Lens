/// <reference lib="webworker" />
// Runs the whole model pipeline off the main thread so the page stays smooth:
// letterbox → tensor → onnxruntime-web (WebGPU, else WASM) → decode/NMS.

import * as ort from "onnxruntime-web";
import { canonical, kindOf, ruleOf } from "../lib/classes";
import { resolveConflicts } from "../lib/compliance";
import { iou } from "../lib/geometry";
import { HAIR_SIZE, MIN_HEAD, hairCrop, hairMask, measureLooseHair } from "../lib/hair";
import { readOnnxMetadata } from "../lib/onnxMeta";
import { decode, halfToFloat, letterboxParams, mergePasses, SMALL_ITEM, resolveFormat, rgbaToCHW } from "../lib/postprocess";
import type { BackendPref, Box, Detection, LooseHair, OutputFormat } from "../lib/types";

export type WorkerIn =
  | {
      type: "load";
      basePath: string;
      /** optional: where to load the ONNX Runtime .wasm/.mjs from (e.g. a CDN). Defaults to this site's /ort/<version>/ */
      ortPath?: string;
      modelUrl?: string;
      wasmModelUrl?: string;
      buffer?: ArrayBuffer;
      fileName?: string;
      classes: string[];
      inputSize: number;
      format: OutputFormat;
      backend: BackendPref;
      hair?: { url: string; limit: number };
    }
  | {
      type: "detect";
      id: number;
      bitmap: ImageBitmap;
      conf: number;
      iou: number;
      sizes?: number[];
      /** measure loose hair: "all" heads (still image), or a few per frame and remember the rest (video) */
      hair?: "all" | "live";
    }
  | { type: "bench"; bitmap: ImageBitmap; runs: number };

export type WorkerOut =
  | { type: "progress"; loaded: number; total: number }
  | {
      type: "loaded";
      backend: "webgpu" | "wasm";
      labels: string[];
      rawLabels: string[];
      inputSize: number;
      /** any input size works, so still images can use a larger one */
      dynamic: boolean;
      format: string;
      outputDims: number[];
      loadMs: number;
      warmupMs: number;
      modelBytes: number;
      threads: number;
      isolated: boolean;
      fallbackReason?: string;
      fromMetadata: boolean;
    }
  | { type: "hair"; ready: boolean; message?: string }
  | { type: "missing"; url: string }
  | { type: "error"; message: string; during: "load" | "detect" | "bench" }
  | { type: "result"; id: number; detections: Detection[]; inferMs: number; totalMs: number; width: number; height: number; inW: number; inH: number }
  | { type: "bench"; runs: number; medianMs: number; p90Ms: number; meanMs: number };

const ctx = self as unknown as DedicatedWorkerGlobalScope;
const post = (m: WorkerOut, transfer: Transferable[] = []) => ctx.postMessage(m, transfer);

let session: ort.InferenceSession | null = null;
let labels: string[] = [];
let size = 640;
let dynamic = false;
let format: OutputFormat = "auto";
let outputDims: number[] = [];
let input: Float32Array | null = null;
let canvas: OffscreenCanvas | null = null;
let c2d: OffscreenCanvasRenderingContext2D | null = null;

let hairSession: ort.InferenceSession | null = null;
let hairLimit = 0.1;
let hairCtx: OffscreenCanvasRenderingContext2D | null = null;
/** video: the last measurement of each head, found again by position */
let remembered: { box: Box; loose: LooseHair; at: number }[] = [];
/** video: how old a measurement may get before the head is measured again, and before it is forgotten */
const REMEASURE_MS = 400;
const FORGET_MS = 5000;
/** video: rest between two measurements, so the picture stays smooth */
const REST_MS = 250;
let lastMeasured = 0;
/** still images: most heads measured in one picture, largest first */
const MAX_HEADS = 40;
/** weaker detections are not worth the time */
const MIN_COVER_SCORE = 0.2;

async function fetchWithProgress(url: string): Promise<ArrayBuffer | null> {
  const res = await fetch(url);
  if (res.status === 404) return null;
  if (!res.ok) throw new Error(`HTTP ${res.status} while downloading ${url}`);
  const total = Number(res.headers.get("content-length")) || 0;
  if (!res.body) return res.arrayBuffer();
  const reader = res.body.getReader();
  const chunks: Uint8Array[] = [];
  let loaded = 0;
  let last = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    loaded += value.length;
    const now = performance.now();
    if (now - last > 80) {
      post({ type: "progress", loaded, total });
      last = now;
    }
  }
  const out = new Uint8Array(loaded);
  let o = 0;
  for (const c of chunks) {
    out.set(c, o);
    o += c.length;
  }
  // A static host may answer an unknown path with an HTML page instead of 404.
  if (out.length < 1024 && /<html|<!doctype/i.test(new TextDecoder().decode(out.subarray(0, 200)))) return null;
  post({ type: "progress", loaded, total: loaded });
  return out.buffer;
}

function prepare(bitmap: ImageBitmap, want?: number) {
  // a fixed-size export only accepts its own square
  const lb = letterboxParams(bitmap.width, bitmap.height, dynamic && want ? want : size, dynamic);
  if (!canvas || canvas.width !== lb.inW || canvas.height !== lb.inH) {
    canvas = new OffscreenCanvas(lb.inW, lb.inH);
    c2d = canvas.getContext("2d", { willReadFrequently: true });
    input = new Float32Array(3 * lb.inW * lb.inH);
  }
  const g = c2d!;
  g.fillStyle = "rgb(114,114,114)";
  g.fillRect(0, 0, lb.inW, lb.inH);
  g.imageSmoothingQuality = "high"; // large photos are shrunk a lot; plain bilinear would alias
  g.drawImage(bitmap, lb.padX, lb.padY, Math.round(bitmap.width * lb.scale), Math.round(bitmap.height * lb.scale));
  const rgba = g.getImageData(0, 0, lb.inW, lb.inH).data;
  rgbaToCHW(rgba, input!);
  return lb;
}

async function run(w: number, h: number): Promise<{ data: Float32Array; dims: number[] }> {
  const feeds = { [session!.inputNames[0]]: new ort.Tensor("float32", input!, [1, 3, h, w]) };
  const results = await session!.run(feeds);
  const out = results[session!.outputNames[0]];
  const dims = out.dims.map(Number);
  const raw = await out.getData();
  const data = out.type === "float16" ? halfToFloat(raw as Uint16Array) : (raw as Float32Array);
  for (const k of Object.keys(results)) results[k].dispose?.();
  return { data, dims };
}

async function createSession(buf: ArrayBuffer, ep: "webgpu" | "wasm") {
  const s = await ort.InferenceSession.create(new Uint8Array(buf), {
    executionProviders: [ep],
    graphOptimizationLevel: "all",
  });
  return s;
}

async function loadHair(hair: { url: string; limit: number }) {
  hairLimit = hair.limit;
  if (hairSession) return;
  try {
    const res = await fetch(hair.url);
    if (!res.ok) throw new Error(`HTTP ${res.status} for ${hair.url}`);
    // Small enough for WebAssembly, and it leaves the graphics card to the detector.
    hairSession = await createSession(await res.arrayBuffer(), "wasm");
    post({ type: "hair", ready: true });
  } catch (e) {
    post({ type: "hair", ready: false, message: (e as Error).message });
  }
}

async function measure(bitmap: ImageBitmap, head: Box, others: Box[]): Promise<LooseHair> {
  hairCtx ??= new OffscreenCanvas(HAIR_SIZE, HAIR_SIZE).getContext("2d", { willReadFrequently: true })!;
  const g = hairCtx;
  const { x, y, side } = hairCrop(head);
  const k = HAIR_SIZE / side;
  g.fillStyle = "rgb(114,114,114)";
  g.fillRect(0, 0, HAIR_SIZE, HAIR_SIZE);
  g.imageSmoothingQuality = "high";
  // only the part inside the picture: some browsers mishandle a source rectangle that sticks out
  const x1 = Math.max(0, x);
  const y1 = Math.max(0, y);
  const x2 = Math.min(bitmap.width, x + side);
  const y2 = Math.min(bitmap.height, y + side);
  g.drawImage(bitmap, x1, y1, x2 - x1, y2 - y1, (x1 - x) * k, (y1 - y) * k, (x2 - x1) * k, (y2 - y1) * k);
  const rgba = g.getImageData(0, 0, HAIR_SIZE, HAIR_SIZE).data;
  const rgb = new Float32Array(HAIR_SIZE * HAIR_SIZE * 3);
  for (let i = 0, o = 0; i < rgba.length; i += 4) {
    rgb[o++] = rgba[i] / 255;
    rgb[o++] = rgba[i + 1] / 255;
    rgb[o++] = rgba[i + 2] / 255;
  }
  const s = hairSession!;
  const res = await s.run({ [s.inputNames[0]]: new ort.Tensor("float32", rgb, [1, HAIR_SIZE, HAIR_SIZE, 3]) });
  const out = res[s.outputNames[0]];
  const m = measureLooseHair(hairMask((await out.getData()) as Float32Array), head, others, bitmap.width, bitmap.height);
  out.dispose?.();
  return { ...m, tooMuch: m.amount > hairLimit };
}

/** Adds `loose` to the hairnets and chef hats in `dets`. */
async function addLooseHair(bitmap: ImageBitmap, dets: Detection[], mode: "all" | "live") {
  const heads = resolveConflicts(dets.filter((d) => ruleOf(d.label) === "hairnet" && d.score >= MIN_COVER_SCORE));
  const covers = heads
    .filter((d) => kindOf(d.label) === "ok" && Math.min(d.x2 - d.x1, d.y2 - d.y1) >= MIN_HEAD)
    .sort((a, b) => (b.x2 - b.x1) * (b.y2 - b.y1) - (a.x2 - a.x1) * (a.y2 - a.y1));
  const others = (d: Detection) => heads.filter((o) => o !== d);

  if (mode === "all") {
    for (const d of covers.slice(0, MAX_HEADS)) d.loose = await measure(bitmap, d, others(d));
    return;
  }

  // Video: one head at a time, the one that has waited longest. The others keep their last result.
  const now = performance.now();
  remembered = remembered.filter((r) => now - r.at < FORGET_MS);
  const free = new Set(remembered);
  const known = covers.map((d) => {
    let best: (typeof remembered)[number] | undefined;
    for (const r of free) if (iou(r.box, d) > (best ? iou(best.box, d) : 0.3)) best = r;
    if (best) {
      free.delete(best);
      const dx = (d.x1 + d.x2 - best.box.x1 - best.box.x2) / 2;
      const dy = d.y2 - best.box.y2;
      const b = best.loose.box;
      best.loose = { ...best.loose, box: { x1: b.x1 + dx, y1: b.y1 + dy, x2: b.x2 + dx, y2: b.y2 + dy } };
      best.box = { x1: d.x1, y1: d.y1, x2: d.x2, y2: d.y2 };
      d.loose = best.loose;
    }
    return { d, r: best };
  });
  const next = known.sort((a, b) => (a.r?.at ?? 0) - (b.r?.at ?? 0))[0];
  if (!next || now - lastMeasured < REST_MS || (next.r && now - next.r.at < REMEASURE_MS)) return;
  const fresh = await measure(bitmap, next.d, others(next.d));
  lastMeasured = performance.now();
  // Averaged with the last result, so one bad frame does not decide.
  if (next.r) fresh.amount = (fresh.amount + next.r.loose.amount) / 2;
  fresh.tooMuch = fresh.amount > hairLimit;
  next.d.loose = fresh;
  remembered = remembered.filter((r) => r !== next.r);
  remembered.push({ box: { x1: next.d.x1, y1: next.d.y1, x2: next.d.x2, y2: next.d.y2 }, loose: fresh, at: now });
}

async function load(msg: Extract<WorkerIn, { type: "load" }>) {
  const t0 = performance.now();
  ort.env.wasm.wasmPaths = msg.ortPath || `${ctx.location.origin}${msg.basePath}/ort/${process.env.NEXT_PUBLIC_ORT_VERSION}/`;
  const isolated = Boolean(ctx.crossOriginIsolated);
  const threads = isolated ? Math.min(4, Math.max(1, (navigator.hardwareConcurrency || 2) - 1)) : 1;
  ort.env.wasm.numThreads = threads;
  ort.env.logLevel = "error";

  if (session) {
    await session.release().catch(() => undefined);
    session = null;
  }

  let buf: ArrayBuffer | null = msg.buffer ?? null;
  if (!buf && msg.modelUrl) {
    buf = await fetchWithProgress(msg.modelUrl);
    if (!buf) {
      post({ type: "missing", url: msg.modelUrl });
      return;
    }
  }
  if (!buf) throw new Error("No model to load");

  const meta = readOnnxMetadata(buf);
  const rawLabels = meta.names?.length ? meta.names : msg.classes;
  labels = rawLabels.map(canonical);
  dynamic = meta.dynamic === true;
  size = (dynamic ? msg.inputSize || meta.imgsz : meta.imgsz || msg.inputSize) || 640;
  format = msg.format === "auto" && meta.end2end === true ? "end2end" : msg.format;

  let backend: "webgpu" | "wasm" = "wasm";
  let fallbackReason: string | undefined;
  const hasGPU = "gpu" in navigator && !!(navigator as Navigator & { gpu?: unknown }).gpu;

  if (msg.backend !== "wasm") {
    if (!hasGPU) fallbackReason = "WebGPU is not available in this browser";
    else {
      try {
        session = await createSession(buf, "webgpu");
        backend = "webgpu";
      } catch (e) {
        fallbackReason = `WebGPU failed: ${(e as Error).message}`.slice(0, 200);
        session = null;
      }
    }
  }

  // warm-up (also catches models that load on WebGPU but cannot run there)
  const warm = async () => {
    input = new Float32Array(3 * size * size).fill(114 / 255);
    canvas = null;
    const w0 = performance.now();
    const r = await run(size, size);
    outputDims = r.dims;
    return performance.now() - w0;
  };

  let warmupMs = 0;
  if (session) {
    try {
      warmupMs = await warm();
    } catch (e) {
      fallbackReason = `WebGPU run failed: ${(e as Error).message}`.slice(0, 200);
      await session.release().catch(() => undefined);
      session = null;
      backend = "wasm";
    }
  }

  if (!session) {
    let wasmBuf = buf;
    if (msg.wasmModelUrl && !msg.buffer) {
      const alt = await fetchWithProgress(msg.wasmModelUrl);
      if (alt) wasmBuf = alt;
    }
    session = await createSession(wasmBuf, "wasm");
    backend = "wasm";
    warmupMs = await warm();
  }

  post({
    type: "loaded",
    backend,
    labels,
    rawLabels,
    inputSize: size,
    dynamic,
    format: resolveFormat(outputDims, labels.length, format),
    outputDims,
    loadMs: performance.now() - t0,
    warmupMs,
    modelBytes: buf.byteLength,
    threads: backend === "wasm" ? threads : 0,
    isolated,
    fallbackReason: msg.backend === "wasm" ? undefined : fallbackReason,
    fromMetadata: Boolean(meta.names?.length),
  });

  // A model without hairnet or hat classes has no covered heads to measure.
  if (msg.hair && labels.some((l) => ruleOf(l) === "hairnet" && kindOf(l) === "ok")) await loadHair(msg.hair);
}

// Messages are handled strictly one at a time: a session must never run twice at once.
let queue: Promise<void> = Promise.resolve();
ctx.onmessage = (e: MessageEvent<WorkerIn>) => {
  queue = queue.then(() => handle(e.data));
};

async function handle(msg: WorkerIn) {
  try {
    if (msg.type === "load") {
      await load(msg);
    } else if (msg.type === "detect") {
      if (!session) {
        msg.bitmap.close();
        return;
      }
      const t0 = performance.now();
      const { width, height } = msg.bitmap;
      const sizes = dynamic && msg.sizes?.length ? msg.sizes : [size];
      const passes: Detection[] = [];
      let inferMs = 0;
      let inW = 0;
      let inH = 0;
      for (const s of sizes) {
        const lb = prepare(msg.bitmap, s);
        const t = performance.now();
        const { data, dims } = await run(lb.inW, lb.inH);
        inferMs += performance.now() - t;
        const found = decode(data, dims, labels, lb, { conf: msg.conf, iou: msg.iou, format });
        const limit = s === sizes[0] ? Infinity : SMALL_ITEM * Math.max(width, height);
        passes.push(...found.filter((d) => d.label === "person" || Math.max(d.x2 - d.x1, d.y2 - d.y1) < limit));
        inW = Math.max(inW, lb.inW);
        inH = Math.max(inH, lb.inH);
      }
      const detections = sizes.length > 1 ? mergePasses(passes, msg.iou) : passes;
      if (msg.hair !== "live") remembered = [];
      if (hairSession && msg.hair) {
        const t = performance.now();
        // a failed measurement must not cost the user the detections themselves
        await addLooseHair(msg.bitmap, detections, msg.hair).catch((e) => console.warn("[loose hair]", e));
        inferMs += performance.now() - t;
      }
      msg.bitmap.close();
      post({ type: "result", id: msg.id, detections, inferMs, totalMs: performance.now() - t0, width, height, inW, inH });
    } else if (msg.type === "bench") {
      if (!session) return;
      const lb = prepare(msg.bitmap);
      msg.bitmap.close();
      const times: number[] = [];
      for (let i = 0; i < msg.runs; i++) {
        const t0 = performance.now();
        await run(lb.inW, lb.inH);
        times.push(performance.now() - t0);
      }
      times.sort((a, b) => a - b);
      post({
        type: "bench",
        runs: msg.runs,
        medianMs: times[Math.floor(times.length / 2)],
        p90Ms: times[Math.min(times.length - 1, Math.floor(times.length * 0.9))],
        meanMs: times.reduce((a, b) => a + b, 0) / times.length,
      });
    }
  } catch (err) {
    if ("bitmap" in msg) msg.bitmap.close?.();
    post({ type: "error", message: (err as Error)?.message ?? String(err), during: msg.type });
  }
}
