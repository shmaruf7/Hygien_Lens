import type { NextConfig } from "next";
import { readFileSync } from "node:fs";
import { join } from "node:path";

// Set BASE_PATH only if you host under a sub-path (e.g. GitHub Pages project
// sites: BASE_PATH=/hygienelens). Vercel needs nothing here.
const basePath = process.env.BASE_PATH || "";

// scripts/copy-ort.mjs puts the ONNX Runtime files in /ort/<version>/.
const ortVersion: string = JSON.parse(
  readFileSync(join(process.cwd(), "node_modules", "onnxruntime-web", "package.json"), "utf8"),
).version;

const nextConfig: NextConfig = {
  // Fully static site: `next build` writes plain HTML/JS/CSS to ./out.
  // Nothing runs on a server, so free hosting never sleeps or bills.
  output: "export",
  trailingSlash: true,
  basePath,
  images: { unoptimized: true },
  env: { NEXT_PUBLIC_BASE_PATH: basePath, NEXT_PUBLIC_ORT_VERSION: ortVersion },
};

export default nextConfig;
