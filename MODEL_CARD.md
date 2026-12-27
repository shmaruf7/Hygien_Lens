# Model card: HygieneLens detector

## Model details

| | |
| --- | --- |
| Architecture | YOLO26n (Ultralytics), fine-tuned from the COCO weights |
| Input | any size, RGB. The website uses 640 px (longest side) for video, and 640 px plus 1280 px for single images |
| Output | raw boxes `[1, 11, N]`; the website runs NMS |
| Classes | gloves, hairnet, mask, no_gloves, no_hairnet, no_mask, person |
| Hair rule | Only a hairnet (or a similar disposable cover) is `hairnet`. Chef caps, other hats and bare heads are `no_hairnet` |
| Format | ONNX FP32, 9.8 MB |
| Runtime | onnxruntime-web 1.31 (WebGPU, WASM fallback) |
| Training | 9 epochs at 416 px, 7 at 576 px with people and collages added, then 4 at 576 px with corrected hairnet labels and photos of hats and hairnets; AdamW, batch 16, on a 4-core CPU. The published weights are 80% the last round and 20% the round before, a mix that `train.py` does not make |
| Version / date | v0.3 / 2026-12-25 |
| Author | MD. Atif Hassan Saumik, trained with Claude |
| Licence | AGPL-3.0 |

## Intended use

* A research prototype and demonstration of in-browser compliance detection for a thesis.
* It assists a human supervisor, who checks every alert.

**Out of scope:** automated disciplinary action, certified food-safety auditing, identifying individuals.

## Training data

[Kitchen Hygiene Gear](https://zenodo.org/records/16329852) by Leen Al Ashrafi and Raghad Badawood (2025), CC BY 4.0: 31,371 pictures merged from several Roboflow projects. Many are not kitchens: they show streets, hospitals, offices and building sites.

What was changed:

* **New split.** By our check (file name, video, near-identical picture), 2,645 of the 3,028 pictures in the original test set are related to a training picture. Related pictures were grouped, and each group went to one split only: 9,000 train, 651 validation, 1,519 test. `training/split.json` lists them.
* **Classes.** `glove→gloves`, `no_glove→no_gloves`, `incorrect_mask→no_mask`.
* **Partly labelled pictures.** Most pictures are labelled for one or two items only. Training ignores the class loss for item types a picture has no labels for.
* **People.** The dataset has no people labels. A COCO model (yolo26s) added them, so they are not checked by hand and `person` is not scored below.
* **Collages.** 1,100 collages of four fully labelled training pictures teach the model small heads and hands. To make room, 1,000 mask-only pictures were left out, so 8,000 single pictures were used. The last round used half of the pictures without head labels.
* **Hairnet labels.** The dataset labels some chef caps, other hats and bare heads as hairnets. About 2,860 of the hairnet boxes were looked at, and the clear mistakes were changed to `no_hairnet` or removed, in the test pictures too (`training/hairnet_fixes.json`). Of related copies only one was looked at, so some mistakes remain. Cloth surgical caps were left as they were.
* **Ordinary photos.** [Open Images V7](https://storage.googleapis.com/openimages/web/index.html) (photos listed as CC BY 2.0, original labels CC BY 4.0) adds 1,350 photos of cooks, people in hats and people in hairnets. Head boxes come from a pose model and our own v0.2 model; the hairnets among them were picked by eye, and heads that could not be judged are blurred. `training/open_images_heads.json` lists every photo ID and box.
* **Mixed scenes.** 900 collages and 1,100 photos with swapped heads put hairnets, hats and bare heads into the same scenes. Without them the model judged by the scene and called hairnets in ordinary photos `no_hairnet`.
* **Shape.** The dataset stretched every picture to a square. Training pictures were reshaped to 1:1, 4:3 or 16:9 at random, and validation and test pictures to 4:3.

## Evaluation

Measured on the exported ONNX file with `training/evaluate.py`, on 1,519 test pictures that were not used for training or for choosing settings. Precision and recall are at confidence 0.25, the website's default. Input size 640 px, as for video. Each class is scored only on pictures that have labels for its item type.

| Class | Precision | Recall | mAP@50 |
| --- | --- | --- | --- |
| hairnet | 0.87 | 0.94 | 0.93 |
| gloves | 0.72 | 0.61 | 0.67 |
| mask | 0.63 | 0.78 | 0.68 |
| no_hairnet | 0.81 | 0.81 | 0.80 |
| no_gloves | 0.69 | 0.63 | 0.64 |
| no_mask | 0.55 | 0.62 | 0.52 |
| **all** | 0.71 | 0.73 | **0.70** |

mAP@50-95 over all classes: 0.33. Version 0.2 scores 0.71 mAP@50 on the same pictures with the corrected labels, so the overall score is nearly unchanged, slightly lower for masks.

**The hairnet rule in ordinary photos.** Measured with the single-image double pass at confidence 0.25 on heads in Open Images photos that were not used for training. Every head was sorted by eye.

| Head | Count | Marked correctly in v0.2 | Marked correctly in v0.3 |
| --- | --- | --- | --- |
| Chef cap or other hat (should be `no_hairnet`) | 210 | 34 | 194 (3 called hairnet, 13 not found) |
| Bare head (should be `no_hairnet`) | 173 | 140 | 160 |
| Hairnet (should be `hairnet`) | 73 | 72 | 66 (6 called no hairnet, 1 not found) |

These heads were partly found with v0.2, which favours it, above all for hairnets. The final mix of weights was chosen after looking at this table, so expect slightly lower results on new photos. Most of the hairnets are in hospital photos, not kitchens.

**Single images** get a second pass at 1280 px that only adds small items. On the 1,519 test pictures, which are mostly close-ups, that lowers mAP@50 to 0.67. It helps in wide shots: on three wide kitchen photos with 43 hand-marked heads and hands, v0.2 gets 31 right, 6 wrong and misses 6, and v0.3 gets 37 right, 0 wrong and misses 6. Those three photos were also used to choose settings, so they are an example, not a test.

**This is not a test in an unseen kitchen.** The test pictures come from the same public collection, so a new kitchen may score lower. Because the split differs, these numbers can't be compared with papers that use the original one.

Browser latency has not been measured on a typical laptop yet. Use the detector's **Benchmark** button.

## Limitations and risks

* Bare hands are the weakest item: about 4 in 10 are missed at the default confidence, and about 3 in 10 `no_gloves` boxes are wrong.
* Gloves are small and often hidden. Results drop with high camera angles, low resolution and motion blur.
* Overlapping staff can be merged or given each other's items.
* About 1 in 10 real hairnets in ordinary photos is marked `no_hairnet`, and a few caps are still marked `hairnet` or missed. Shaved heads are sometimes missed.
* The labels contain mistakes and gaps, in the test set too.
* Public data may under-represent some uniforms, glove colours, skin tones and lighting. Results per group have not been measured.
* Workplace video involves staff privacy. Get consent, process on-device (this app never uploads frames), and don't keep footage.
