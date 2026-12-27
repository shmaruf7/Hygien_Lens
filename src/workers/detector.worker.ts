/// <reference lib="webworker" />
// Runs the whole model pipeline off the main thread so the page stays smooth:
// letterbox → tensor → onnxruntime-web (WebGPU, else WASM) → decode/NMS.

import * as ort from "onnxruntime-web";
import { canonical } from "../lib/classes";
import { readOnnxMetadata } from "../lib/onnxMeta";
import { decode, halfToFloat, letterboxParams, mergePasses, SMALL_ITEM, resolveFormat, rgbaToCHW } from "../lib/postprocess";
import type { BackendPref, Detection, OutputFormat } from "../lib/types";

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
    }
  | { type: "detect"; id: number; bitmap: ImageBitmap; conf: number; iou: number; sizes?: number[] }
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
      msg.bitmap.close();
      const detections = sizes.length > 1 ? mergePasses(passes, msg.iou) : passes;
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
