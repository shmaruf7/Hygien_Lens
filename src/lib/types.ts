export interface Box {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
}

/** A detection in source-image pixel coordinates. */
export interface Detection extends Box {
  score: number;
  cls: number;
  /** canonical class name, e.g. "no_gloves" */
  label: string;
  /** hairnet and chef hat only: hair hanging out of it. Missing when it was not measured. */
  loose?: LooseHair;
}

export interface LooseHair {
  /** area of the hair below the cover, in head widths squared */
  amount: number;
  /** more than the limit in model.json */
  tooMuch: boolean;
  /** where that hair is, in picture pixels */
  box: Box;
}

export interface Letterbox {
  /** model input width and height in pixels */
  inW: number;
  inH: number;
  scale: number;
  padX: number;
  padY: number;
  srcW: number;
  srcH: number;
}

export type OutputFormat = "auto" | "end2end" | "raw";
export type BackendPref = "auto" | "webgpu" | "wasm";

export interface ModelConfig {
  name: string;
  arch: string;
  url: string;
  wasmUrl?: string;
  format: OutputFormat;
  /** longest input side for webcam and video */
  inputSize: number;
  /**
   * Longest input sides for single images. The image is analysed once per size and the results are
   * merged: slower, but small heads and hands keep their detail. Needs a dynamic-size export.
   */
  stillSizes?: number[];
  precision?: string;
  classes: string[];
  personClass?: string | null;
  defaults: { confidence: number; iou: number; rules: string[] };
  smoothing: { window: number; minHits: number };
  /** second model that measures hair hanging out of a hairnet or chef hat. Leave out to switch the check off. */
  hair?: { url: string; /** amount that counts as too much, in head widths squared */ limit: number };
}

export interface Metrics {
  /** overall test-set mAP@50, 0–1 */
  map50?: number;
  map50_95?: number;
  precision?: number;
  recall?: number;
  /** median browser latency you measured with the detector's Benchmark button */
  browserLatencyMs?: number;
  /** "webgpu" or "wasm", as reported by the Benchmark button */
  browserLatencyBackend?: string;
  browserLatencyDevice?: string;
  modelSizeMB?: number;
  testSet?: string;
  /**
   * What the numbers were measured on. Only "held-out-kitchen" supports the claim
   * that the model never saw the kitchen; a public dataset's own test split does not.
   */
  testType?: "held-out-kitchen" | "public-test" | "validation";
  perClass?: Record<string, { precision?: number; recall?: number; map50?: number }>;
}
