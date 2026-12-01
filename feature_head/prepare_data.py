"""Grouped splits + standardized copies for the frozen-backbone feature-head experiment.

Images: baseline_data/real (label 0) and baseline_data/face_swapped (label 1, Kaggle swaps).
Every result on these images is EXPLORATORY (all of them have been evaluated before).

Grouping (a group never crosses splits or folds): identity ids of each swap name
<background>_<donor> (both ids), real/<id>.png for those ids, and near-duplicates
(16x16 average hash, <= 20/256 bits) - same rules as finetune/prepare_splits.py.

Folds: 5 grouped folds. The single large linked group goes to fold 1; the other groups are
assigned (md5 order) to the fold with the fewest images of their class.
Development split: val = folds 0 and 2, train = folds 1, 3, 4.

--extra-real DIR (repeatable) adds real photos found under DIR (e.g. verified FFHQ backgrounds),
named by their FFHQ index. They are deduplicated against the existing real faces by FFHQ index
and by file checksum, and linked to swaps through the same identity-number rule. Groups that
contain both classes are assigned to the fold that keeps both classes most balanced.

Standardization (identical for both classes): RGB -> longest side 512 (Lanczos) -> pad to a
square if needed -> JPEG quality 75 (PIL defaults). Original file properties (format, JPEG
quantization, size) are recorded for the metadata shortcut check.

Run from the repo root:  python feature_head/prepare_data.py
"""
import argparse
import collections
import csv
import hashlib
import io
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from finetune.prepare_splits import IMAGE_EXTS, UnionFind, average_hash, list_images, md5  # noqa: E402

STD_SIZE, STD_QUALITY = 512, 75
VAL_FOLDS = (0, 2)


def to_square(img, size=STD_SIZE):
    img = img.convert("RGB")
    w, h = img.size
    s = size / max(w, h)
    img = img.resize((round(w * s), round(h * s)), Image.LANCZOS)
    if img.size != (size, size):
        canvas = Image.new("RGB", (size, size), (0, 0, 0))
        canvas.paste(img, ((size - img.size[0]) // 2, (size - img.size[1]) // 2))
        img = canvas
    return img


def encode(img, fmt="JPEG", quality=STD_QUALITY):
    buf = io.BytesIO()
    img.save(buf, format=fmt, quality=quality)
    return buf.getvalue()


def standardize(path, pre=None):
    """Standardized JPEG bytes. `pre=(fmt, quality)` first re-encodes the 512 px image that way
    (used by the re-encoding shortcut check)."""
    with Image.open(path) as im:
        img = to_square(im)
    if pre is not None:
        img = Image.open(io.BytesIO(encode(img, *pre))).convert("RGB")
    return encode(img)


def luma_table_mean(img):
    q = getattr(img, "quantization", None)
    return float(np.mean(list(q[0]))) if q else float("nan")


def quality_for_table_mean(target):
    """PIL JPEG quality whose luma quantization table mean is closest to `target`."""
    probe = Image.new("RGB", (64, 64), (128, 128, 128))
    means = {q: luma_table_mean(Image.open(io.BytesIO(encode(probe, "JPEG", q)))) for q in range(30, 101)}
    return min(means, key=lambda q: abs(means[q] - target))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="baseline_data")
    ap.add_argument("--out", default="feature_head_data")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--hash-threshold", type=int, default=20)
    ap.add_argument("--extra-real", action="append", default=[], help="folder of extra real photos (FFHQ-named)")
    args = ap.parse_args()

    data, out = ROOT / args.data, ROOT / args.out
    if (out / "images.csv").exists():
        sys.exit(f"{out / 'images.csv'} already exists; delete feature_head_data/ to rebuild.")

    reals, swaps = list_images(data / "real"), list_images(data / "face_swapped")
    keys = [f"real/{p.name}" for p in reals] + [f"face_swapped/{p.name}" for p in swaps]
    paths = dict(zip(keys, reals + swaps))
    dedup = collections.Counter()
    if args.extra_real:
        seen_ids = {int(p.stem) for p in reals if p.stem.isdigit()}
        seen_md5 = {hashlib.md5(p.read_bytes()).hexdigest() for p in reals}
        extra = sorted(q for d in args.extra_real for q in (ROOT / d).rglob("*")
                       if q.is_file() and not q.name.startswith(".") and q.suffix.lower() in IMAGE_EXTS)
        for q in extra:
            if not q.stem.isdigit():
                dedup["skipped: name is not an FFHQ index"] += 1
                continue
            digest = hashlib.md5(q.read_bytes()).hexdigest()
            if int(q.stem) in seen_ids:
                dedup["skipped: FFHQ index already present"] += 1
            elif digest in seen_md5:
                dedup["skipped: identical file already present"] += 1
            else:
                k = f"real/{int(q.stem):05d}.png"
                keys.insert(sum(x.startswith("real/") for x in keys), k)
                paths[k] = q
                seen_ids.add(int(q.stem))
                seen_md5.add(digest)
                dedup["added"] += 1
    real_keys = [k for k in keys if k.startswith("real/")]

    uf = UnionFind()
    for k in keys:
        uf.find(k)
    for k in real_keys:
        stem = Path(k).stem
        if stem.isdigit():
            uf.union(k, f"id:{int(stem)}")
    for p in swaps:
        for t in p.stem.split("_"):
            uf.union(f"face_swapped/{p.name}", f"id:{int(t)}")
    hashes = np.array([average_hash(paths[k]) for k in keys])
    dist = (hashes[:, None, :] != hashes[None, :, :]).sum(-1)
    for i, j in np.argwhere(np.triu(dist <= args.hash_threshold, 1)):
        uf.union(keys[i], keys[j])
    groups = collections.defaultdict(list)
    for k in keys:
        groups[uf.find(k)].append(k)
    groups = sorted((sorted(m) for m in groups.values()), key=lambda m: m[0])

    # ---- grouped folds ----
    fold_of, group_of = {}, {}
    counts = np.zeros((args.folds, 2), int)          # images per fold per class
    big = max(groups, key=len)
    ordered = [big] + sorted((g for g in groups if g is not big), key=lambda m: md5(m[0]))
    for gi, members in enumerate(ordered):
        labels = [int(m.startswith("face_swapped/")) for m in members]
        if members is big:
            f = 1
        elif len(set(labels)) == 1:
            f = int(np.argmin(counts[:, labels[0]]))
        else:   # mixed group: keep both classes balanced across folds
            add = np.bincount(labels, minlength=2)
            totals = np.maximum(counts.sum(0) + add, 1)
            f = int(np.argmin(((counts + add) / totals).max(1)))
        for m, y in zip(members, labels):
            fold_of[m], group_of[m] = f, (gi, len(members))
            counts[f, y] += 1
    assert all(len({fold_of[m] for m in g}) == 1 for g in groups)

    # ---- standardize ----
    (out / "std" / "real").mkdir(parents=True, exist_ok=True)
    (out / "std" / "face_swapped").mkdir(parents=True, exist_ok=True)
    rows, tables = [], collections.Counter()
    for k in keys:
        p = paths[k]
        with Image.open(p) as im:
            fmt, (w, h), tmean = im.format, im.size, luma_table_mean(im)
        if fmt == "JPEG":
            tables[round(tmean)] += 1 if k.startswith("face_swapped/") else 0
        std_rel = f"std/{k.split('/')[0]}/{Path(k).stem}.jpg"
        if (out / std_rel).exists():
            sys.exit(f"filename collision: {std_rel}")
        (out / std_rel).write_bytes(standardize(p))
        rows.append(dict(image=k, label=int(k.startswith("face_swapped/")), fold=fold_of[k],
                         split="val" if fold_of[k] in VAL_FOLDS else "train",
                         group_id=group_of[k][0], group_size=group_of[k][1], std_path=std_rel,
                         source_path=str(p.resolve().relative_to(ROOT)),
                         orig_format=fmt, orig_width=w, orig_height=h,
                         orig_jpeg_table_mean="" if np.isnan(tmean) else round(tmean, 3),
                         orig_bytes=p.stat().st_size, std_bytes=(out / std_rel).stat().st_size))
    with open(out / "images.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    # swap compression levels -> matching PIL qualities (for the re-encoding check)
    levels = {f"jpeg_table_mean_{m}": quality_for_table_mean(m) for m, c in tables.items() if c}
    summary = dict(
        settings=vars(args) | dict(std_size=STD_SIZE, std_quality=STD_QUALITY, val_folds=VAL_FOLDS),
        extra_real=dict(dedup), groups=len(groups), largest_group=len(big),
        group_size_histogram=dict(sorted(collections.Counter(len(m) for m in groups).items())),
        mixed_class_groups=sum(len({m.split('/')[0] for m in g}) == 2 for g in groups),
        swaps_with_background_in_same_fold=sum(
            1 for k in keys if k.startswith("face_swapped/")
            and f"real/{int(Path(k).stem.split('_')[0]):05d}.png" in fold_of
            and fold_of[f"real/{int(Path(k).stem.split('_')[0]):05d}.png"] == fold_of[k]),
        swaps_with_background_present=sum(
            1 for k in keys if k.startswith("face_swapped/")
            and f"real/{int(Path(k).stem.split('_')[0]):05d}.png" in fold_of),
        images_per_fold={f: dict(real=int(counts[f, 0]), swapped=int(counts[f, 1])) for f in range(args.folds)},
        split_counts={s: dict(collections.Counter("real" if r["label"] == 0 else "swapped"
                                                  for r in rows if r["split"] == s)) for s in ("train", "val")},
        swap_jpeg_levels_to_pil_quality=levels,
        original_formats={c: dict(collections.Counter(r["orig_format"] for r in rows if r["label"] == y))
                          for c, y in (("real", 0), ("swapped", 1))},
    )
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
