# Model card: HygieneLens detector

## Model details

| | |
| --- | --- |
| Architecture | YOLO26n (Ultralytics), fine-tuned from the COCO weights |
| Input | any size, RGB. The website uses 640 px (longest side) for video, and 640 px plus 1280 px for single images |
| Output | raw boxes `[1, 12, N]`; the website runs NMS |
| Classes | gloves, hairnet, mask, no_gloves, no_hairnet, no_mask, person, chef_hat |
| Hair rule | `hairnet` (or a similar disposable cover) and `chef_hat` (toque, skull cap, paper cap) both count as hair covered. Baseball caps, other hats and bare heads are `no_hairnet` |
| Loose hair | A second model measures hair hanging out of a hairnet or hat, see below |
| Format | ONNX FP32, 9.9 MB (plus 16.4 MB for the hair model) |
| Runtime | onnxruntime-web 1.31 (WebGPU, WASM fallback) |
| Training | 9 epochs at 416 px, 7 at 576 px with people and collages added, 4 at 576 px with corrected hairnet labels and photos of hats and hairnets, then 4 at 576 px with chef hats as their own class; AdamW, batch 16, on a 4-core CPU. The published weights are 90% the last round and 10% v0.3, with the scores of `chef_hat` and `hairnet` raised slightly (0.6 and 0.3 before the sigmoid). Both were chosen on the validation set, and `train.py` does not do this step |
| Version / date | v0.4 / 2026-12-30 |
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
* **Collages.** 1,100 collages of four fully labelled training pictures teach the model small heads and hands (1,000 in the last round). To make room, 1,000 mask-only pictures were left out, so 8,000 single pictures were used. The last round used half of the pictures without head labels.
* **Hairnet labels.** The dataset labels some chef caps, other hats and bare heads as hairnets. About 2,860 of the hairnet boxes were looked at, and the clear mistakes were changed to `chef_hat` or `no_hairnet`, or removed, in the test pictures too (`training/hairnet_fixes.json`). Of related copies only one was looked at, so some mistakes remain. Cloth surgical caps were left as they were.
* **Ordinary photos.** [Open Images V7](https://storage.googleapis.com/openimages/web/index.html) (photos listed as CC BY 2.0, original labels CC BY 4.0) adds 1,350 photos (379 of the marked heads wear a chef hat) of cooks, people in hats and people in hairnets. Head boxes come from a pose model and our own v0.2 model; the hairnets and chef hats among them were picked by eye, and heads that could not be judged are blurred. `training/open_images_heads.json` lists every photo ID and box.
* **Mixed scenes.** 900 collages and 1,300 photos with swapped heads put hairnets, chef hats, other hats and bare heads into the same scenes. Without them the model judged by the scene and called hairnets in ordinary photos `no_hairnet`.
* **Shape.** The dataset stretched every picture to a square. Training pictures were reshaped to 1:1, 4:3 or 16:9 at random, and validation and test pictures to 4:3.

## Evaluation

Measured on the exported ONNX file with `training/evaluate.py`, on 1,519 test pictures that were not used for training or for choosing settings. Precision and recall are at confidence 0.25, the website's default. Input size 640 px, as for video. Each class is scored only on pictures that have labels for its item type.

| Class | Precision | Recall | mAP@50 |
| --- | --- | --- | --- |
| hairnet | 0.86 | 0.94 | 0.92 |
| gloves | 0.70 | 0.61 | 0.66 |
| mask | 0.64 | 0.78 | 0.67 |
| no_hairnet | 0.80 | 0.79 | 0.79 |
| no_gloves | 0.69 | 0.58 | 0.61 |
| no_mask | 0.54 | 0.60 | 0.50 |
| **all** | 0.71 | 0.72 | **0.69** |

mAP@50-95 over all classes: 0.32. Version 0.3 also scores 0.69 mAP@50 on the same pictures with the same labels. `chef_hat` has no row because the test pictures hold only 3 of them. It is measured below instead.

**The hair rule in ordinary photos.** Measured with the single-image double pass at confidence 0.25 on heads in Open Images photos that were not used for training. Every head was sorted by eye, and 80 unclear ones were left out.

| Head | Count | Marked correctly in v0.3 | Marked correctly in v0.4 |
| --- | --- | --- | --- |
| Chef hat (should be covered) | 144 | 0 (v0.3 followed another rule) | 116 (25 called not covered, 3 not found) |
| Hairnet (should be covered) | 73 | 64 | 65 (7 called not covered, 1 not found) |
| Bare head (should be `no_hairnet`) | 173 | 159 | 159 (6 called covered, 8 not found) |
| Baseball cap or other hat (should be `no_hairnet`) | 32 | 30 | 27 (2 called covered, 3 not found) |

The chef hats missed most often are dark or low skull caps. These heads were looked at during development, so expect slightly lower results on new photos. Most of the hairnets are in hospital photos, not kitchens.

**Loose hair.** The hair model is MediaPipe's [selfie multiclass segmenter](https://huggingface.co/litert-community/MediaPipe-ImageSegmenter-Selfie-Multiclass) (Google, Apache 2.0), converted to ONNX without changes. Hair that is joined to a covered head and lies clearly below the cover is added up, in head widths squared, and more than 0.1 is marked. The limit was set by looking at 968 covered heads found in 476 photos, most of them training photos. At 0.1 it marks 7 of them: 6 look right and 1 is a neighbour's hair. At least two heads with chin-length hair stay just under it. There is no labelled test for this marking, and public photos show few cooks with long loose hair, so check it on your own pictures.

**Single images** get a second pass at 1280 px that only adds small items. On the 1,519 test pictures, which are mostly close-ups, that lowers mAP@50 to 0.66. It helps in wide shots. On three wide kitchen photos with 43 hand-marked heads and hands, v0.4 gets 36 right, 2 wrong and misses 5 (v0.3 under the same rule: 32 right, 6 wrong, 5 missed). Those three photos were also used to choose settings, so they are an example, not a test.

**This is not a test in an unseen kitchen.** The test pictures come from the same public collection, so a new kitchen may score lower. Because the split differs, these numbers can't be compared with papers that use the original one.

Browser latency has not been measured on a typical laptop yet. Use the detector's **Benchmark** button.

## Limitations and risks

* Bare hands are the weakest item: about 4 in 10 are missed at the default confidence, and about 3 in 10 `no_gloves` boxes are wrong.
* Gloves are small and often hidden. Results drop with high camera angles, low resolution and motion blur.
* Overlapping staff can be merged or given each other's items.
* About 1 in 6 chef hats and 1 in 10 real hairnets in ordinary photos are marked `no_hairnet`. Dark skull caps are the hardest. A few baseball caps are taken for chef hats. Shaved heads are sometimes missed.
* Loose hair that is tied back, behind the shoulders, in shadow or on a very small head can be missed, and a neighbour's hair is sometimes counted.
* The makers of the hair model describe it for selfies and video calls and list surveillance as out of scope. Do not use it to monitor identifiable people without their consent.
* The labels contain mistakes and gaps, in the test set too.
* Public data may under-represent some uniforms, glove colours, skin tones and lighting. Results per group have not been measured.
* Workplace video involves staff privacy. Get consent, process on-device (this app never uploads frames), and don't keep footage.
