"""Measure the exported ONNX file, the same file the website runs.

Many public pictures are labelled for one rule only (say, masks). Each rule is
therefore scored only on pictures that have labels for that rule. Otherwise a
correct "no_gloves" box on an unlabelled hand would count as a mistake.

The confidence threshold is chosen on the validation set, then precision and
recall are reported on the test set at that threshold (or at --conf).

With several --sizes each picture is analysed once per size and the results are
merged, as the website does for still images.

"person" is not scored: its training labels came from another model, not from people.

Usage: python evaluate.py --model hygienelens.onnx --data clean --sizes 640 960 --out metrics.json
"""
import argparse, json
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image
from ultralytics.utils.metrics import ap_per_class

NAMES = ["gloves", "hairnet", "mask", "no_gloves", "no_hairnet", "no_mask", "person", "chef_hat"]
RULE = np.array([0, 1, 2, 0, 1, 2, 3, 1])
PERSON = 6
MIN_BOXES = 30  # classes with fewer test boxes are left out: their score would mean nothing
MIN_SCORE = 0.001
NMS_IOU = 0.45  # "iou" in model.json
SMALL_ITEM = 0.12  # as in src/lib/postprocess.ts: extra passes only add small items
IOUS = np.linspace(0.5, 0.95, 10)


def letterbox(im, size, rect=False):
    s = min(size / im.width, size / im.height)
    w, h = round(im.width * s), round(im.height * s)
    W, H = (max(32, -(-w // 32) * 32), max(32, -(-h // 32) * 32)) if rect else (size, size)
    px, py = (W - w) // 2, (H - h) // 2
    canvas = Image.new("RGB", (W, H), (114, 114, 114))
    canvas.paste(im.resize((w, h), Image.BILINEAR), (px, py))
    return np.asarray(canvas, np.float32).transpose(2, 0, 1)[None] / 255, s, px, py


def iou(a, b):
    lt, rb = np.maximum(a[:, None, :2], b[None, :, :2]), np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(rb - lt, 0, None).prod(2)
    area = lambda x: (x[:, 2:] - x[:, :2]).prod(1)
    return inter / (area(a)[:, None] + area(b)[None] - inter + 1e-9)


def decode(out):
    """Same two output layouts, and the same NMS, as src/lib/postprocess.ts. Returns x1 y1 x2 y2 score class."""
    out = out.astype(np.float64)
    if out.shape[-1] == 6 and out.shape[0] <= 1000:  # end-to-end export: no NMS needed
        return out[out[:, 4] > MIN_SCORE]
    out = out.T  # raw export: cx cy w h, then one score per class
    cls = out[:, 4:].argmax(1)
    score = out[np.arange(len(out)), 4 + cls]
    k = score > MIN_SCORE
    xy, wh, cls, score = out[k, :2], out[k, 2:4], cls[k], score[k]
    p = np.column_stack([xy - wh / 2, xy + wh / 2, score, cls])
    p = p[np.argsort(-p[:, 4])][:3000]
    keep = []
    while len(p) and len(keep) < 300:
        keep.append(p[0])
        p = p[1:][(iou(p[:1, :4], p[1:, :4])[0] <= NMS_IOU) | (p[1:, 5] != p[0, 5])]
    return np.array(keep).reshape(-1, 6)


def merge(p):
    """Same rule as mergePasses in src/lib/postprocess.ts."""
    p = p[np.argsort(-p[:, 4])]
    kind, keep = RULE[p[:, 5].astype(int)], []
    left = np.ones(len(p), bool)
    area = np.maximum((p[:, 2:4] - p[:, :2]).prod(1), 1e-9)
    for i in range(len(p)):
        if not left[i]:
            continue
        keep.append(i)
        inter = np.clip(np.minimum(p[i, 2:4], p[:, 2:4]) - np.maximum(p[i, :2], p[:, :2]), 0, None).prod(1)
        same = (inter / (area[i] + area - inter) > NMS_IOU) | (inter / np.minimum(area[i], area) > 0.7)
        left &= ~(same & (kind == kind[i]))
    return p[keep]


def match(pred, gt):
    """Greedy, best score first, for each IoU threshold. pred rows: x1 y1 x2 y2 score class."""
    ok = np.zeros((len(pred), len(IOUS)), bool)
    if not len(pred) or not len(gt):
        return ok
    m = iou(pred[:, :4], gt[:, 1:]) * (pred[:, 5:6] == gt[None, :, 0])
    for t, thr in enumerate(IOUS):
        free = np.ones(len(gt), bool)
        for i in np.argsort(-pred[:, 4]):
            row = m[i] * free
            j = row.argmax()
            if row[j] >= thr:
                ok[i, t], free[j] = True, False
    return ok


def collect(sess, folder, sizes):
    name, shape = sess.get_inputs()[0].name, sess.get_inputs()[0].shape
    rect = not isinstance(shape[2], int)
    tp, conf, pc, tc, images = [], [], [], [], 0
    for p in sorted((Path(folder) / "images").iterdir()):
        im = Image.open(p).convert("RGB")
        passes = []
        for size in sizes:
            x, s, px, py = letterbox(im, size, rect)
            q = decode(sess.run(None, {name: x})[0][0])
            q[:, [0, 2]] = np.clip((q[:, [0, 2]] - px) / s, 0, im.width)
            q[:, [1, 3]] = np.clip((q[:, [1, 3]] - py) / s, 0, im.height)
            limit = np.inf if size == sizes[0] else SMALL_ITEM * max(im.size)
            passes.append(q[(q[:, 5] != PERSON) & ((q[:, 2:4] - q[:, :2]).max(1) < limit)])
        pred = np.concatenate(passes)
        if len(sizes) > 1:
            pred = merge(pred)
        lab = (p.parent.parent / "labels" / (p.stem + ".txt")).read_text().split()
        g = np.array(lab, float).reshape(-1, 5)
        g = g[g[:, 0] != PERSON]
        gt = np.column_stack([g[:, 0], (g[:, 1] - g[:, 3] / 2) * im.width, (g[:, 2] - g[:, 4] / 2) * im.height, (g[:, 1] + g[:, 3] / 2) * im.width, (g[:, 2] + g[:, 4] / 2) * im.height])
        pred = pred[np.isin(RULE[pred[:, 5].astype(int)], RULE[gt[:, 0].astype(int)])]
        tp.append(match(pred, gt)); conf.append(pred[:, 4]); pc.append(pred[:, 5]); tc.append(gt[:, 0]); images += 1
    return np.concatenate(tp), np.concatenate(conf), np.concatenate(pc), np.concatenate(tc), images


def pr_at(tp, conf, pc, tc, thr):
    out = []
    for c in range(len(NAMES)):
        k = (pc == c) & (conf >= thr)
        hits = tp[k, 0].sum()
        out.append((hits / max(k.sum(), 1), hits / max((tc == c).sum(), 1)))
    return np.array(out)


def scored(tc):
    """Classes with enough labels for a score to mean something."""
    return [c for c in range(len(NAMES)) if (tc == c).sum() >= MIN_BOXES]


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--model", required=True)
    a.add_argument("--data", required=True)
    a.add_argument("--out")
    a.add_argument("--sizes", type=int, nargs="+", default=[640], help="input sizes (ignored by a fixed-size export)")
    a.add_argument("--conf", type=float, help="report precision and recall at this confidence instead of the best one on the validation set")
    a.add_argument("--val-only", action="store_true", help="for comparing settings without touching the test set")
    a.add_argument("--threads", type=int, default=0)
    a = a.parse_args()
    so = ort.SessionOptions()
    so.intra_op_num_threads = a.threads
    sess = ort.InferenceSession(a.model, so, providers=["CPUExecutionProvider"])
    fixed = sess.get_inputs()[0].shape[2]
    sizes = [fixed] if isinstance(fixed, int) else a.sizes

    val = collect(sess, Path(a.data) / "val", sizes)[:4]
    grid = np.arange(0.1, 0.8, 0.05)
    f1 = [np.mean([2 * p * r / (p + r + 1e-9) for p, r in pr_at(*val, t)[scored(val[3])]]) for t in grid]
    thr = a.conf or round(float(grid[int(np.argmax(f1))]), 2)

    if a.val_only:
        res = ap_per_class(*val, names=dict(enumerate(NAMES)))
        ap = res[5][np.isin(res[6], scored(val[3]))]
        print(a.model, sizes, f"val mAP50 {ap[:, 0].mean():.3f}, mean F1 {max(f1):.3f} at {thr}", dict(zip([NAMES[c] for c in scored(val[3])], ap[:, 0].round(3).tolist())))
        return

    *test, images = collect(sess, Path(a.data) / "test", sizes)
    res = ap_per_class(*test, names=dict(enumerate(NAMES)))
    keep = scored(test[3])
    ap, classes = res[5][np.isin(res[6], keep)], keep
    pr = pr_at(*test, thr)
    info = json.loads((Path(a.data) / "info.json").read_text())
    kind = {"held-out-kitchen": "images from a kitchen never used in training", "public-test": "public images, kept apart from the training pictures and their copies"}[info["testType"]]
    metrics = {
        "map50": round(float(ap[:, 0].mean()), 4),
        "map50_95": round(float(ap.mean()), 4),
        "precision": round(float(pr[keep, 0].mean()), 4),
        "recall": round(float(pr[keep, 1].mean()), 4),
        "confidence": thr,
        "inputSizes": sizes,
        "testType": info["testType"],
        "testSet": f"{images:,} {kind}. Precision and recall at confidence {thr:.2f}.",
        "modelSizeMB": round(Path(a.model).stat().st_size / 1e6, 1),
        "perClass": {NAMES[c]: {"precision": round(float(pr[c, 0]), 4), "recall": round(float(pr[c, 1]), 4), "map50": round(float(ap[i, 0]), 4), "map50_95": round(float(ap[i].mean()), 4)} for i, c in enumerate(classes)},
    }
    print(json.dumps(metrics, indent=2))
    if a.out:
        Path(a.out).write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    main()
