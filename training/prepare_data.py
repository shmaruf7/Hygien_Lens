"""Turn the public "Kitchen Hygiene Gear" dataset into a fair train/val/test split.

Dataset: https://zenodo.org/records/16329852 (CC BY 4.0, Al Ashrafi & Badawood)

Why not use the splits it ships with? It is a merge of several projects and holds
many augmented copies and video frames of the same picture. Most of its test
images have a near-copy in its training set, so scores on them are inflated.
Here every group of related pictures goes to exactly one split:

* same original file name (Roboflow adds ".rf.<hash>" to each copy),
* frames of the same video,
* near-identical pictures (perceptual hash, mirrored copies included).

Usage:
  python prepare_data.py --src "kitchen hygiene gear" --out clean
  python prepare_data.py --src ... --out clean --own-train my_kitchen_a --own-test my_kitchen_b

It also adds two things the dataset lacks:

* collages of four fully labelled pictures, so training sees many small heads and hands,
* "person" boxes, found by a COCO model (yolo26s). Skip them with --no-persons.

A hairnet or any chef hat (toque, skull cap, paper cap) counts as hair covered; other
hats and bare heads are "no_hairnet". The dataset has no chef hats and labels some hats
and bare heads as hairnets, so two files next to this script correct that:

* hairnet_fixes.json: labels that were checked by eye and changed ("chef", "cap") or removed ("junk"),
* open_images_heads.json: 1,350 Open Images photos of cooks, people in hats and people
  in hairnets, with head boxes. The photos (CC BY 2.0) are downloaded. Skip them with --no-hats.

In some of those photos heads are also swapped between pictures. Without that, the
model learns "ordinary photo = no hairnet" from the scene instead of the head.

The own folders are YOLO exports (data.yaml plus train/valid/test). With --own-test,
that kitchen becomes the ONLY test set.
"""
import argparse, collections, json, random, re, shutil, urllib.request
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPException
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import yaml
from PIL import Image, ImageDraw, ImageFilter

NAMES = ["gloves", "hairnet", "mask", "no_gloves", "no_hairnet", "no_mask", "person", "chef_hat"]
RULE = [0, 1, 2, 0, 1, 2, 3, 1]
PERSON = 6
CHEF_HAT = 7
HEADS = (1, 4, CHEF_HAT)
FIXED = {"cap": 4, "chef": CHEF_HAT}
ALIASES = {
    "glove": 0, "gloves": 0, "with_glove": 0, "with_gloves": 0,
    "hairnet": 1, "hair_net": 1, "with_hairnet": 1,
    "mask": 2, "face_mask": 2, "with_mask": 2,
    "no_glove": 3, "no_gloves": 3, "without_glove": 3, "without_gloves": 3, "bare_hand": 3, "bare_hands": 3,
    "no_hairnet": 4, "no_hair_net": 4, "without_hairnet": 4,
    "chef_hat": 7, "chefs_hat": 7, "chef_cap": 7, "toque": 7,
    "no_mask": 5, "without_mask": 5, "incorrect_mask": 5, "mask_weared_incorrect": 5, "improper_mask": 5,
}
EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
SIDE = 640
MAX_HASH_DISTANCE = 3
BIG_GROUP = 300  # very large groups always go to training
HERE = Path(__file__).parent
OPEN_IMAGES = "https://open-images-dataset.s3.amazonaws.com/{}/{}.jpg"


def class_map(root):
    names = yaml.safe_load((Path(root) / "data.yaml").read_text())["names"]
    names = [names[i] for i in sorted(names)] if isinstance(names, dict) else names
    key = lambda n: re.sub(r"[\s\-/]+", "_", str(n).strip().lower())
    return {i: ALIASES[key(n)] for i, n in enumerate(names) if key(n) in ALIASES}


def read(job):
    path, cmap, fixes = job
    with Image.open(path) as im:
        im.draft("L", (64, 64))
        g = np.asarray(im.convert("L").resize((9, 8), Image.BILINEAR)).astype(int)
    boxes = []
    label = path.parent.parent / "labels" / (path.stem + ".txt")
    for n, line in enumerate(label.read_text().splitlines() if label.exists() else []):
        v = [float(x) for x in line.split()]
        if len(v) < 5 or int(v[0]) not in cmap or fixes.get(str(n)) == "junk":
            continue
        c = v[1:]
        if len(c) > 4:  # polygon -> box
            xs, ys = c[0::2], c[1::2]
            c = [(min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2, max(xs) - min(xs), max(ys) - min(ys)]
        if c[2] > 0.004 and c[3] > 0.004:
            boxes.append((FIXED.get(fixes.get(str(n)), cmap[int(v[0])]), *c))
    return path, (g[:, 1:] > g[:, :-1]).ravel(), boxes


def load(root, fixes={}):
    cmap = class_map(root)
    paths = sorted(p for p in Path(root).glob("*/images/*") if p.suffix.lower() in EXT)
    with Pool() as pool:
        return [d for d in pool.map(read, [(p, cmap, fixes.get(p.relative_to(root).as_posix(), {})) for p in paths], chunksize=100) if d[2]]


def source_key(path):
    s = re.sub(r"\.rf\..*", "", path.stem)
    s = re.sub(r"(_(jpg|png|jpeg|JPG))+$", "", s)
    for pat in (r"^(.*?)[_-]?mp4[-_](?:frame-)?\d+", r"^(Frame_\d+)_", r"^(video_BC\d*)_", r"^(WIN_\d+)", r"^(Crazy_Busy_Walk[^\d]*)", r"^(youtube-)\d+"):
        m = re.match(pat, s)
        if m:
            return "video:" + m[1]
    return "image:" + s


def group(data):
    parent = list(range(len(data)))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    first = {}
    for i, d in enumerate(data):
        k = source_key(d[0])
        parent[find(i)] = find(first.setdefault(k, i))
    bits = np.array([d[1] for d in data], np.uint8)
    mirrored = 1 - bits.reshape(-1, 8, 8)[:, :, ::-1].reshape(-1, 64)
    a, b = (np.packbits(x, 1).view(">u8")[:, 0] for x in (bits, mirrored))
    for i in range(len(data)):
        if not 6 < bits[i].sum() < 58:
            continue  # nearly flat picture: the hash says nothing
        for other in (a, b):
            for j in np.nonzero(np.bitwise_count(other ^ a[i]) <= MAX_HASH_DISTANCE)[0]:
                parent[find(i)] = find(j)
    groups = collections.defaultdict(list)
    for i in range(len(data)):
        groups[find(i)].append(i)
    return list(groups.values())


def rules(d):
    return frozenset(RULE[b[0]] for b in d[2])


def split(data, max_mask_only=2200):
    by_rules = collections.defaultdict(list)
    for g in group(data):
        by_rules[frozenset().union(*(rules(data[i]) for i in g))].append(g)

    def pick(g, cap):  # prefer the pictures with the most kinds of labels
        g = g[:]
        random.shuffle(g)
        return sorted(g, key=lambda i: -len(rules(data[i])))[:cap]

    out = {"train": [], "val": [], "test": []}
    for kinds, groups in sorted(by_rules.items(), key=lambda x: sorted(x[0])):
        random.shuffle(groups)
        small = [g for g in groups if len(g) <= BIG_GROUP]
        for j, g in enumerate(small):
            if j < 0.12 * len(small):
                out["test"] += pick(g, 3)
            elif j < 0.18 * len(small):
                out["val"] += pick(g, 2)
            else:
                out["train"] += pick(g, 1 if len(kinds) == 1 else 5)
        for g in groups:
            if len(g) > BIG_GROUP:
                out["train"] += pick(g, 350)
    # pictures that only show masks are by far the most common: keep fewer
    masks = [i for i in out["train"] if rules(data[i]) == {2}]
    random.shuffle(masks)
    drop = set(masks[max_mask_only:])
    out["train"] = [i for i in out["train"] if i not in drop]
    return {s: [data[i] for i in v] for s, v in out.items()}


def write(job):
    (path, _, boxes), dst, name, ratio = job
    with Image.open(path) as im:
        im = im.convert("RGB")
        if ratio:
            im = im.resize((SIDE, round(SIDE / ratio)), Image.BILINEAR)
        im.save(dst / "images" / f"{name}.jpg", quality=92)
    (dst / "labels" / f"{name}.txt").write_text("\n".join(f"{b[0]} " + " ".join(f"{v:.6f}" for v in b[1:]) for b in boxes))


def collage(job):
    items, dst, name = job
    w, h = SIDE // 2, SIDE * 3 // 8
    canvas, lines = Image.new("RGB", (2 * w, 2 * h)), []
    for k, (path, _, boxes) in enumerate(items):
        col, row = k % 2, k // 2
        with Image.open(path) as im:
            canvas.paste(im.convert("RGB").resize((w, h), Image.BILINEAR), (col * w, row * h))
        lines += [f"{c} {(x + col) / 2:.6f} {(y + row) / 2:.6f} {bw / 2:.6f} {bh / 2:.6f}" for c, x, y, bw, bh in boxes]
    canvas.save(dst / "images" / f"{name}.jpg", quality=92)
    (dst / "labels" / f"{name}.txt").write_text("\n".join(lines))


def hat_photo(job):
    """Download one Open Images photo. Heads that nobody marked are blurred."""
    out, key, d = job
    raw = out / "open_images" / f"{key}.jpg"
    for _ in range(3):
        try:
            raw.write_bytes(urllib.request.urlopen(OPEN_IMAGES.format(d["from"], key), timeout=30).read())
            break
        except (OSError, HTTPException):
            continue
    else:
        return 0  # a few photos disappear over time
    im = Image.open(raw).convert("RGB")
    im.thumbnail((SIDE, SIDE), Image.BILINEAR)
    src, size = im.copy(), im.size * 2
    for b in d["blur"]:
        x1, y1, x2, y2 = (int(v * n) for v, n in zip(b, size))
        if x2 - x1 > 2 and y2 - y1 > 2:
            im.paste(src.crop((x1, y1, x2, y2)).filter(ImageFilter.GaussianBlur(max((x2 - x1) / 5, 2))), (x1, y1))
    for c, x, y, w, h in d["boxes"]:
        if c != PERSON:  # a marked head next to a blurred one stays sharp
            box = tuple(int(v * n) for v, n in zip((x - w / 2, y - h / 2, x + w / 2, y + h / 2), size))
            im.paste(src.crop(box), box[:2])
    dst = out / d["split"]
    im.save(dst / "images" / f"hats_{key}.jpg", quality=92)
    (dst / "labels" / f"hats_{key}.txt").write_text("\n".join(" ".join(map(str, b)) for b in d["boxes"]))
    return 1


def read_labels(path):
    return [(int(v[0]), *map(float, v[1:])) for v in map(str.split, path.read_text().splitlines())]


def cut_head(folder, name, box):
    with Image.open(folder / "images" / f"{name}.jpg") as im:
        (w, h), (_, x, y, bw, bh) = im.size, box
        return im.convert("RGB").crop((int((x - bw / 2) * w), int((y - bh / 2) * h), int((x + bw / 2) * w), int((y + bh / 2) * h)))


def swap_heads(job):
    """Paste hairnets and hats from other pictures onto the heads of one photo."""
    folder, name, source, seed, pools = job
    rnd = random.Random(seed)
    im = Image.open(folder / "images" / f"{source}.jpg").convert("RGB")
    (w, h), out = im.size, []
    for box in read_labels(folder / "labels" / f"{source}.txt"):
        c, x, y, bw, bh = box
        if c not in HEADS or bw * w <= 14 or rnd.random() >= 0.8:
            out.append(box)
            continue
        new = rnd.choices(HEADS, (0.4, 0.2, 0.4))[0]
        head = cut_head(folder, *rnd.choice(pools[new]))
        tw = max(int(bw * w * rnd.uniform(1, 1.15)), 8)
        th = max(int(tw * head.height / head.width), 6)
        head = head.resize((tw, th), Image.BILINEAR)
        if rnd.random() < 0.5:
            head = head.transpose(Image.FLIP_LEFT_RIGHT)
        x0, y1 = int(x * w - tw / 2), int((y + bh / 2) * h)
        y0 = y1 - th
        light = (np.asarray(im.crop((x0, y0, x0 + tw, y1))).mean() + 40) / (np.asarray(head).mean() + 40)
        light = min(max(light, 0.75), 1.25)
        head = head.point(lambda v: min(int(v * light), 255))
        mask = Image.new("L", (tw, th), 0)
        ImageDraw.Draw(mask).rounded_rectangle((tw * 0.05, th * 0.04, tw * 0.95, th * 0.98), radius=int(min(tw, th) * 0.42), fill=255)
        im.paste(head, (x0, y0), mask.filter(ImageFilter.GaussianBlur(max(tw * 0.03, 0.8))))
        l, r, t, b = max(x0, 0), min(x0 + tw, w), max(y0, 0), min(y1, h)
        out.append((new, (l + r) / 2 / w, (t + b) / 2 / h, (r - l) / w, (b - t) / h))
    im.save(folder / "images" / f"{name}.jpg", quality=92)
    (folder / "labels" / f"{name}.txt").write_text("\n".join(" ".join(map(str, b)) for b in out))


def mix_heads(out, collages, swaps):
    """Collages and swapped heads that put hairnets, hats and bare heads into the same scenes."""
    folder = out / "train"
    labels = {p.stem: read_labels(p) for p in sorted((folder / "labels").glob("*.txt"))}
    has = lambda k, c: any(b[0] == c for b in labels[k])
    data = [k for k in labels if k.startswith("public") and has(k, 1)]
    photos = [k for k in labels if k.startswith("hats")]
    worn, chefs = [k for k in photos if has(k, 1)], [k for k in photos if has(k, CHEF_HAT)]
    hats = [k for k in photos if not has(k, 1) and not has(k, CHEF_HAT)]
    if not (data and len(worn) > 1 and chefs and hats):
        raise SystemExit("Too few hairnet pictures or hat photos. Check the download, or use --no-hats.")
    usable = lambda b, c: b[0] == c and b[3] > 0.03 and 0.5 < b[3] / b[4] < 3
    worn_heads = [(k, b) for k in worn for b in labels[k] if usable(b, 1)]
    data_heads = [(k, b) for k in data for b in labels[k] if usable(b, 1) and b[3] > 0.05]
    nets = worn_heads * 6 + random.sample(data_heads, min(len(data_heads), 4 * len(worn_heads)))
    pools = {1: nets, 4: [(k, b) for k in hats for b in labels[k] if usable(b, 4)], CHEF_HAT: [(k, b) for k in chefs for b in labels[k] if usable(b, CHEF_HAT)]}
    base = [k for k in chefs + hats if has(k, 4) or has(k, CHEF_HAT)]
    jobs = []
    for n in range(collages):
        items = random.sample([random.choice(data), random.choice(worn), random.choice(chefs), random.choice(hats)], 4)
        jobs.append(([(folder / "images" / f"{k}.jpg", None, [b for b in labels[k] if b[0] in (*HEADS, PERSON)]) for k in items], folder, f"mix_{n:05d}"))
    with Pool() as pool:
        pool.map(collage, jobs, chunksize=20)
        pool.map(swap_heads, [(folder, f"swap_{n:05d}", base[n % len(base)], n, pools) for n in range(swaps)], chunksize=30)
    return worn, chefs


def add_persons(out):
    from ultralytics import YOLO

    model = YOLO("yolo26s.pt")
    for s in ("train", "val", "test"):
        for r in model.predict(str(out / s / "images"), imgsz=640, conf=0.4, classes=[0], stream=True, verbose=False):
            label = out / s / "labels" / (Path(r.path).stem + ".txt")
            if label.name.startswith("hats"):
                continue  # already has them
            people = [f"{PERSON} " + " ".join(f"{v:.6f}" for v in b) for b in r.boxes.xywhn.tolist()]
            label.write_text("\n".join([x for x in label.read_text().splitlines() if x] + people))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--split", default=str(Path(__file__).with_name("split.json")), help="published split; delete the file to make a new one")
    ap.add_argument("--own-train")
    ap.add_argument("--own-test")
    ap.add_argument("--collages", type=int, default=1000)
    ap.add_argument("--head-collages", type=int, default=900)
    ap.add_argument("--head-swaps", type=int, default=1300)
    ap.add_argument("--no-persons", action="store_true")
    ap.add_argument("--no-hats", action="store_true")
    a = ap.parse_args()
    random.seed(0)
    out, src = Path(a.out), Path(a.src)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty. Choose a new folder.")

    data = load(src, json.loads((HERE / "hairnet_fixes.json").read_text()))
    if Path(a.split).exists():
        by_name = {d[0].relative_to(src).as_posix(): d for d in data}
        sets = {s: [by_name[n] for n in v] for s, v in json.loads(Path(a.split).read_text())["split"].items()}
    else:
        sets = split(data)

    jobs = []
    # The dataset stretched every picture to a square. Undo that with a plausible
    # camera shape, so faces and hands look the way a webcam shows them.
    for s, items in sets.items():
        if s == "test" and a.own_test:
            continue
        for n, d in enumerate(items):
            jobs.append((d, out / s, f"public_{n:05d}", random.choice([1, 4 / 3, 16 / 9]) if s == "train" else 4 / 3))
    for folder, s in ((a.own_train, "train"), (a.own_test, "test")):
        for n, d in enumerate(load(folder) if folder else []):
            jobs.append((d, out / s, f"own_{n:05d}", None))
    for s in ("train", "val", "test"):
        (out / s / "images").mkdir(parents=True)
        (out / s / "labels").mkdir()
    with Pool() as pool:
        pool.map(write, jobs, chunksize=50)
        full = [d for d in sets["train"] if rules(d) == {0, 1, 2}]
        pool.map(collage, [(random.sample(full, 4), out / "train", f"collage_{n:05d}") for n in range(a.collages)], chunksize=20)
    if not a.no_persons:
        add_persons(out)
    worn = chefs = []
    if not a.no_hats:
        (out / "open_images").mkdir()
        with ThreadPoolExecutor(16) as pool:
            hats = json.loads((HERE / "open_images_heads.json").read_text())
            print("hat photos:", sum(pool.map(hat_photo, [(out, k, d) for k, d in hats.items()])), "of", len(hats))
        worn, chefs = mix_heads(out, a.head_collages, a.head_swaps)

    # real hairnets in ordinary photos are rare, so training sees each of them five times, and chef hats three times
    files = sorted(p.name for p in (out / "train" / "images").iterdir()) + [f"{k}.jpg" for k in worn] * 4 + [f"{k}.jpg" for k in chefs] * 2
    (out / "train.txt").write_text("\n".join(f"./train/images/{f}" for f in files))
    (out / "data.yaml").write_text(yaml.safe_dump({"path": str(out.resolve()), "train": "train.txt", "val": "val/images", "test": "test/images", "names": dict(enumerate(NAMES))}, sort_keys=False))
    (out / "info.json").write_text(json.dumps({"testType": "held-out-kitchen" if a.own_test else "public-test"}))
    for s in ("train", "val", "test"):
        mine = [j for j in jobs if j[1].name == s]
        boxes = collections.Counter(NAMES[b[0]] for j in mine for b in j[0][2])
        print(f"{s}: {len(mine)} images, {dict(sorted(boxes.items()))}")


if __name__ == "__main__":
    main()
