// Copies the onnxruntime-web WebAssembly runtime into /public/ort so the
// detector can load it from your own domain (no third-party CDN, works
// offline, and is allowed under the detector's cross-origin isolation headers).
import { cpSync, existsSync, mkdirSync, readFileSync, rmSync } from "node:fs";
import { dirname, join } from "node:path";
import { createRequire } from "node:module";

const require = createRequire(import.meta.url);
// The package only exports some paths, so resolve an exported file and walk up to dist/.
const src = dirname(require.resolve("onnxruntime-web/ort-wasm-simd-threaded.jsep.wasm"));
// The folder name holds the version. These files are cached for a year, so an
// upgrade must change their address or returning visitors would keep the old ones.
const { version } = JSON.parse(readFileSync(join(src, "..", "package.json"), "utf8"));
const root = join(process.cwd(), "public", "ort");
const dest = join(root, version);

// The default onnxruntime-web build (JSEP) serves both the WebGPU and the WASM
// execution providers from this single pair of files.
const files = ["ort-wasm-simd-threaded.jsep.wasm", "ort-wasm-simd-threaded.jsep.mjs"];

rmSync(root, { recursive: true, force: true }); // generated folder, see .gitignore
mkdirSync(dest, { recursive: true });
for (const f of files) {
  const from = join(src, f);
  if (!existsSync(from)) {
    console.error(`[copy-ort] missing ${from}. Is onnxruntime-web installed?`);
    process.exit(1);
  }
  cpSync(from, join(dest, f));
}
console.log(`[copy-ort] copied ${files.length} files to public/ort/${version}`);
