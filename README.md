# HygieneLens

**Real-time kitchen hygiene compliance detection that runs entirely in the browser.**

HygieneLens detects hairnets, chef hats, gloves and masks on kitchen staff from a webcam, an image or a video file. A small fine-tuned YOLO model runs on the visitor's own device with [ONNX Runtime Web](https://onnxruntime.ai/docs/tutorials/web/), using WebGPU when it is available and WebAssembly when it is not. Nothing is uploaded, and there is no server to pay for or to fall asleep.

> Research prototype for a computer-vision thesis on food-hygiene compliance monitoring. Not a certified safety system.

**Live demo:** `https://<your-project>.vercel.app`

---

## Tech stack

| Part | Choice | Why |
| --- | --- | --- |
| Framework | Next.js 16 (App Router) with `output: "export"` | Builds to plain static files, so it is free to host on Vercel, GitHub Pages, Netlify or Cloudflare Pages |
| Inference | `onnxruntime-web` 1.31 in a **Web Worker** | Keeps the page smooth. WebGPU first, then WASM (multi-threaded when cross-origin isolated) |
| Model | Ultralytics YOLO26n → ONNX | Smallest current YOLO. Its NMS-free output needs no post-processing. YOLOv8/11 raw outputs also work, because NMS is built in |
| Pre-processing | `OffscreenCanvas` letterbox → CHW float32 | Does the same job as OpenCV.js without the ~8 MB download |
| Fonts | `@fontsource` (self-hosted) | No third-party requests, and compatible with the detector's isolation headers |
| Training | Scripts and a Colab notebook in `training/` | Free GPU |

## Run it locally

```bash
npm install
npm run dev          # http://localhost:3000
npm run build        # static site in ./out
npx serve out        # preview the production build
```

Node 20 or newer. `npm run dev` and `npm run build` first copy the ONNX Runtime `.wasm` files into `public/ort/` (`scripts/copy-ort.mjs`).

`npm test` runs the checks for the verdict rules, smoothing, model output and CSV export.

To try another model, click **Load .onnx** in the Model panel, or drop any Ultralytics-exported `.onnx` file onto the camera area.

## Deploy to Vercel (free)

1. Push this folder to a new GitHub repository.
2. Go to [vercel.com/new](https://vercel.com/new), import the repository and click **Deploy**. Vercel detects Next.js by itself, and there is nothing to configure.
3. Every `git push` redeploys.

`vercel.json` adds the `Cross-Origin-Opener-Policy` / `Cross-Origin-Embedder-Policy` headers that make the detector page *cross-origin isolated*. That unlocks multi-threaded WASM on devices without WebGPU. The landing page doesn't get these headers, so you can still embed videos there.

<details>
<summary>Other free hosts</summary>

* **GitHub Pages:** build with `BASE_PATH=/<repo-name> npm run build` and publish `out/`. GitHub Pages can't set headers, so WASM runs single-threaded. WebGPU is unaffected.
* **Netlify / Cloudflare Pages:** build command `npm run build`, output folder `out`. Copy the headers from `vercel.json` into a `_headers` file in `public/`.
* **Large-file limits:** if a host rejects the ~30 MB ONNX Runtime `.wasm` file, set `NEXT_PUBLIC_ORT_WASM_PATH=https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/` to load it from a CDN instead.
</details>

## The model, and how to improve it

`public/models/hygienelens.onnx` is a YOLO26n fine-tuned on the public [Kitchen Hygiene Gear](https://zenodo.org/records/16329852) dataset (CC BY 4.0) and 1,350 photos from Open Images (CC BY 2.0). A hairnet or any chef hat counts as hair covered; baseball caps and other hats do not. `MODEL_CARD.md` has its measured results and limits. It was trained for only 24 short epochs without a GPU, so there is room to improve.

`public/models/hair.onnx` is a second, ready-made model: MediaPipe's *selfie multiclass* segmenter (Google, Apache 2.0), converted to ONNX without changes. It finds hair, and `src/lib/hair.ts` measures how much of it hangs out of each hairnet or chef hat.

1. Open `training/train_hygienelens.ipynb` in Google Colab with a T4 GPU, and upload the files it lists. No API key is needed.
2. Best for a thesis: label 150–300 frames from a real kitchen, with permission, and set `OWN_TEST` to them. They become the only test set.
3. Run all cells, then unzip the result into `public/models/` and rebuild.
4. Open the detector, click **Benchmark**, then **copy for metrics.json**, and add those lines to `public/models/metrics.json`.

The landing page reads `metrics.json` and the model's file size **at build time**, and words its claims by what was really tested (`testType`). Without them it shows `—`, so no invented numbers are ever displayed.

**About the dataset's own split.** Most of its test pictures have a near-copy in its training set, so scores on it are too high. `prepare_data.py` keeps related pictures together in one split. Expect lower, but fairer, numbers than papers that use the original split.

## Personalise

Edit **`site.config.ts`**: your name, GitHub, portfolio and LinkedIn links, the dataset list and licences, and an optional demo video (`public/demo.mp4`).

## How a frame becomes a verdict

```
camera/image ─► Web Worker: resize to 640 px (images: 640 and 1280 px) ─► ONNX Runtime (WebGPU | WASM)
             ─► decode (end-to-end [1,300,6] or raw [1,4+nc,N] + NMS)
             ─► each covered head: hair model ─► loose hair in head widths
main thread  ─► confidence filter ─► group items into people ─► track people (IoU)
             ─► temporal smoothing ─► alert, per-class counts, session log, CSV
```

* **Class names** are read from the ONNX file's metadata (Ultralytics stores them there), and `model.json` is the fallback. Names are normalised, so `glove`, `Gloves` and `with_gloves` all count as `gloves`, and `incorrect_mask` counts as `no_mask` (`src/lib/classes.ts`).
* **Single images** are analysed twice, at 640 and 1280 px (`stillSizes` in `model.json`), because small heads and hands vanish when a wide photo is shrunk. Video uses 640 px only, to stay fast.
* **Loose hair** is a rule of its own, marked in pink. The hair joined to a covered head and lying clearly below the hairnet or hat is added up, in head widths squared. Above `hair.limit` in `model.json` (0.1) it is "Too much hair showing". Raise the limit to flag only longer hair, lower it to be stricter, or remove `hair` to switch the check off. In video one head is measured at a time, a few per second, and the results are remembered.
* **People.** If the model has a `person` class, each item belongs to the person box that contains it. Otherwise heads are found by clustering hairnet and mask boxes, a body region is projected under each head, and gloves join the head whose region contains them (`src/lib/compliance.ts`).
* **Smoothing.** A violation is raised only when it appears in at least `minHits` of the last `window` frames (default 7 of 12), and cleared when it falls below half of that. Alerts do not flicker, and each violation is logged once. Single images skip smoothing.
* **Unknown is neither a pass nor a violation.** If someone's hands are out of frame, the gloves rule is "unknown" for that person. A person counts as compliant only when every selected rule was seen to be met.

## Project structure

```
src/app/page.tsx                 landing page (static; reads metrics at build time)
src/app/detector/page.tsx        detector route
src/components/detector/         detector UI: canvas drawing, camera/video/image, side panel
src/workers/detector.worker.ts   ONNX Runtime session, pre/post-processing, benchmark
src/lib/postprocess.ts           letterbox, YOLO output decoding, NMS
src/lib/compliance.ts            person grouping, tracking, smoothing, events
src/lib/hair.ts                  how much hair hangs out of a hairnet or hat
src/lib/classes.ts               canonical classes, aliases, rules
public/models/                   model.json (+ your .onnx and metrics.json)
training/prepare_data.py         groups related pictures, then splits them fairly
training/split.json              the exact split behind the published numbers
training/train.py                training with partly labelled pictures
training/evaluate.py             measures the exported ONNX file
training/train_hygienelens.ipynb Colab notebook that runs all of the above
tests/                           automated checks (npm test)
site.config.ts                   your name, links, datasets
vercel.json                      isolation and caching headers
MODEL_CARD.md                    what the model is, how it was measured, its limits
```

## Troubleshooting

* **"No model deployed".** `public/models/hygienelens.onnx` is missing. Train first, or use **Load .onnx**.
* **Camera doesn't start.** Browsers only allow cameras on HTTPS or `localhost`. Check the permission icon in the address bar.
* **WebGPU falls back to WASM.** The panel shows the reason. INT8 models often fail on WebGPU, so use the FP32 file for WebGPU and set the INT8 file as `wasmUrl`.
* **Classes look wrong.** The Model panel shows whether names came from ONNX metadata or `model.json`. If you exported with another tool, make sure `classes` in `model.json` matches the training order.

## Licence

AGPL-3.0, the same as Ultralytics, whose training code and model weights this project builds on. The hair model in `public/models/hair.onnx` is by Google (MediaPipe) under Apache 2.0. Dataset licences are listed on the site and in `site.config.ts`.
"# Hygien_Lens" 
