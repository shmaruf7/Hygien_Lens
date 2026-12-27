// Server-only: read at build time so the static landing page shows real numbers.
import { existsSync, readFileSync, statSync } from "node:fs";
import { join } from "node:path";
import type { Metrics, ModelConfig } from "./types";

const modelsDir = join(process.cwd(), "public", "models");

function readJSON<T>(file: string): T | null {
  const p = join(modelsDir, file);
  if (!existsSync(p)) return null;
  try {
    return JSON.parse(readFileSync(p, "utf8")) as T;
  } catch {
    return null;
  }
}

export function getModelConfig(): ModelConfig | null {
  return readJSON<ModelConfig>("model.json");
}

export function getMetrics(): Metrics | null {
  return readJSON<Metrics>("metrics.json");
}

/** Size of the deployed ONNX file in MB, measured from disk, or null. */
export function getModelSizeMB(cfg: ModelConfig | null): number | null {
  const url = cfg?.wasmUrl || cfg?.url;
  if (!url || url.startsWith("http")) return null;
  const p = join(process.cwd(), "public", url.replace(/^\//, ""));
  if (!existsSync(p)) return null;
  return statSync(p).size / 1e6;
}
