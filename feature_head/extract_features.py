"""Extract frozen Face X-Ray features for every standardized image (and its variants).

Preprocessing = evaluate_baseline.py: largest dlib face on the RGB image, 2x box clamped to
the image, resize to 317, window [60:316, 30:286], ToTensor.

Features per image view (543 values):
  * each of the 4 HRNet branch outputs (18/36/72/144 channels): global average + global max
  * X-ray map: mean, mean of the brightest 1%, max
The original model's fake score (its own Linear(1,2) on the map mean) is stored too, from the
same forward pass, so both models are compared on identical inputs.

Views (all views of an image keep that image's split/fold):
  orig            standardized image                                   (all images)
  flip            horizontal flip of the window                        (train only)
  jpeg_a, jpeg_b  standardized image re-encoded at JPEG U(60, 90)      (train only)
  scale_a/scale_b downscaled to U(256, 480) px and back to 512          (train only)
  masked          orig with the (1.2x enlarged) face box filled grey    (all; shortcut check)
  pre_q75/pre_q92/pre_webp  REAL images only: original -> 512 -> re-encoded like the
                  swaps' original compression -> standardized          (shortcut check)

The backbone is frozen and kept in eval mode (checked before every batch).

--mode robust (writes features_robust.npz; all views above are kept unchanged) adds, built as
original -> 512 px -> [blur] -> [compression] -> standard JPEG q75 -> usual crop:
  aug_0..aug_5     all images: blur p=0.3 (sigma U(0.3,1.2)), then JPEG p=0.4 / WebP p=0.4 /
                   none p=0.2 at quality U(50,95) - same probabilities and ranges for both classes
  randval_0/1      all images: same random recipe, separate seeds (used for model selection)
  cond_*           all images, fixed: jpeg92, jpeg50, webp80, webp50, blur0.8, blur1.5
  cond_faceblur1.0 real images only: Gaussian blur (sigma 1.0) inside a feathered face ellipse
Every view keeps its image's split, fold and group.

Run from the repo root:  python feature_head/extract_features.py [--mode robust]
"""
import argparse
import csv
import io
import json
import random
import sys
import time
from pathlib import Path

import cv2
import dlib
import numpy as np
import torch
from PIL import Image, ImageFilter
from torchvision.transforms import ToTensor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from feature_head.prepare_data import encode, standardize, to_square  # noqa: E402
from finetune.prepare_splits import crop_box, largest_face  # noqa: E402
from finetune.train_finetune import WINDOW, load_model, pick_device  # noqa: E402

FEATURE_NAMES = ([f"b{b}_{stat}_{c}" for b, ch in enumerate((18, 36, 72, 144)) for stat in ("avg", "max")
                  for c in range(ch)] + ["xray_mean", "xray_top1pct_mean", "xray_max"])


def decode(jpeg_bytes):
    return np.array(Image.open(io.BytesIO(jpeg_bytes)).convert("RGB"))


N_TRAIN_AUG, N_RANDVAL = 6, 2
EVAL_CONDITIONS = {"cond_jpeg92": (None, ("JPEG", 92)), "cond_jpeg50": (None, ("JPEG", 50)),
                   "cond_webp80": (None, ("WEBP", 80)), "cond_webp50": (None, ("WEBP", 50)),
                   "cond_blur0.8": (0.8, None), "cond_blur1.5": (1.5, None)}


def random_transform(rng):
    """Same recipe for both classes: blur p=0.3, then JPEG 0.4 / WebP 0.4 / none 0.2."""
    sigma = rng.uniform(0.3, 1.2) if rng.random() < 0.3 else None
    u = rng.random()
    comp = ("JPEG", rng.randint(50, 95)) if u < 0.4 else ("WEBP", rng.randint(50, 95)) if u < 0.8 else None
    return sigma, comp


def blur_face_only(img, sigma, detector):
    rgb = np.array(img)
    face = largest_face(detector, rgb)
    if face is None:
        return img
    mask = np.zeros(rgb.shape[:2], np.float32)
    center = ((face.left() + face.right()) // 2, (face.top() + face.bottom()) // 2)
    cv2.ellipse(mask, center, (int(0.6 * face.width()), int(0.75 * face.height())), 0, 0, 360, 1.0, -1)
    mask = cv2.GaussianBlur(mask, (0, 0), 0.08 * face.width())[..., None]   # feathered edge
    blurred = np.array(img.filter(ImageFilter.GaussianBlur(sigma)), np.float32)
    return Image.fromarray(np.clip(mask * blurred + (1 - mask) * rgb, 0, 255).astype(np.uint8))


def transformed(path, sigma=None, comp=None, face_sigma=None, detector=None):
    """original -> 512 px -> [blur] -> [face-only blur] -> [compression] -> standard JPEG q75."""
    with Image.open(path) as im:
        img = to_square(im)
    if sigma:
        img = img.filter(ImageFilter.GaussianBlur(sigma))
    if face_sigma:
        img = blur_face_only(img, face_sigma, detector)
    if comp:
        img = Image.open(io.BytesIO(encode(img, *comp))).convert("RGB")
    return decode(encode(img))


def describe(sigma, comp):
    return ";".join(x for x in (f"blur{sigma:.2f}" if sigma else "", f"{comp[0]}{comp[1]}" if comp else "") if x) or "none"


def robust_views(r, path, seed, detector):
    views, descs = {}, {}
    # aug_* exist for every image so nested CV can train on any fold; the development head
    # only uses rows from the train split.
    rng = random.Random(f"robust-train:{seed}:{r['image']}")
    for i in range(N_TRAIN_AUG):
        sigma, comp = random_transform(rng)
        views[f"aug_{i}"], descs[f"aug_{i}"] = transformed(path, sigma, comp), describe(sigma, comp)
    rng = random.Random(f"robust-randval:{seed}:{r['image']}")
    for i in range(N_RANDVAL):
        sigma, comp = random_transform(rng)
        views[f"randval_{i}"], descs[f"randval_{i}"] = transformed(path, sigma, comp), describe(sigma, comp)
    for name, (sigma, comp) in EVAL_CONDITIONS.items():
        views[name], descs[name] = transformed(path, sigma, comp), describe(sigma, comp)
    if r["label"] == "0":
        views["cond_faceblur1.0"] = transformed(path, face_sigma=1.0, detector=detector)
        descs["cond_faceblur1.0"] = "faceblur1.00"
    return views, descs


def window_and_box(detector, rgb):
    face = largest_face(detector, rgb)
    if face is None:
        return None, None
    h, w = rgb.shape[:2]
    x, y, s = crop_box(w, h, face)
    win = cv2.resize(rgb[y:y + s, x:x + s], (317, 317))[WINDOW].copy()
    k = 317 / s       # face box in window coordinates, enlarged 1.2x
    cx, cy = ((face.left() + face.right()) / 2 - x) * k - 30, ((face.top() + face.bottom()) / 2 - y) * k - 60
    hw, hh = 0.6 * face.width() * k, 0.6 * face.height() * k
    box = [int(max(0, cx - hw)), int(max(0, cy - hh)), int(min(256, cx + hw)), int(min(256, cy + hh))]
    return win, box


def check_frozen_eval(model):
    bad = [n for n, m in model.named_modules() if m.training]
    if bad:
        raise RuntimeError(f"modules in training mode: {bad[:5]}")
    if any(p.requires_grad for p in model.parameters()):
        raise RuntimeError("backbone parameters are not frozen")


@torch.no_grad()
def features(model, batch, device):
    """Mirror HRDetectNet.forward and keep the branch features."""
    check_frozen_eval(model)
    x = torch.stack([ToTensor()(w) for w in batch]).to(device)
    ys = model.HRNet_layer(x)
    y = torch.cat((ys[0], model.upsampling_2t(ys[1]), model.upsampling_4t(ys[2]), model.upsampling_8t(ys[3])), 1)
    xray = model.sigmoid(model.upsampling_4t(model.one_channel_conv(y)))
    score = model.cls_layer(xray).softmax(1)[:, 1]
    pooled = [t for b in ys for t in (b.mean((2, 3)), b.amax((2, 3)))]
    flat = xray.flatten(1)
    k = max(1, flat.shape[1] // 100)
    stats = torch.stack([flat.mean(1), flat.topk(k, 1).values.mean(1), flat.amax(1)], 1)
    return torch.cat(pooled + [stats], 1).cpu().numpy(), score.cpu().numpy(), xray


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="feature_head_data")
    ap.add_argument("--baseline", default="baseline_data")
    ap.add_argument("--checkpoint", default="checkpoints/best_model.pth.tar")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--mode", default="standard", choices=["standard", "robust"])
    ap.add_argument("--out", default="", help="default: features.npz (standard) / features_robust.npz (robust)")
    args = ap.parse_args()

    data = ROOT / args.data
    out = data / (args.out or ("features_robust.npz" if args.mode == "robust" else "features.npz"))
    if out.exists():
        sys.exit(f"{out} already exists; delete it to re-extract.")
    rows = list(csv.DictReader(open(data / "images.csv")))
    levels = json.loads((data / "summary.json").read_text())["swap_jpeg_levels_to_pil_quality"]
    pre_variants = {f"pre_q{q}": ("JPEG", q) for q in sorted(set(levels.values()))} | {"pre_webp": ("WEBP", 80)}

    device = pick_device()
    model, _ = load_model(ROOT / args.checkpoint, device)
    model.eval()
    model.requires_grad_(False)
    check_frozen_eval(model)
    # the mirrored forward must reproduce the model's own output
    probe = [np.random.default_rng(i).integers(0, 256, (256, 256, 3), dtype=np.uint8) for i in range(2)]
    _, mine, my_map = features(model, probe, device)
    with torch.no_grad():
        ref_map, ref_logits = model(torch.stack([ToTensor()(p) for p in probe]).to(device))
    assert torch.allclose(ref_map, my_map, atol=1e-5)
    assert np.allclose(ref_logits.softmax(1)[:, 1].cpu().numpy(), mine, atol=1e-5)
    print(f"device {device}; mirrored forward matches model output; backbone frozen + eval")

    detector = dlib.get_frontal_face_detector()
    meta, wins = [], []
    t0 = time.time()
    for n, r in enumerate(rows):
        rng = random.Random(f"{args.seed}:{r['image']}")
        source = ROOT / r["source_path"] if r.get("source_path") else ROOT / args.baseline / r["image"]
        std = decode((data / r["std_path"]).read_bytes())
        views = {"orig": std}
        if r["split"] == "train":
            for tag in ("a", "b"):
                views[f"jpeg_{tag}"] = decode(encode(Image.fromarray(std), "JPEG", rng.randint(60, 90)))
                s = rng.randint(256, 480)
                small = Image.fromarray(std).resize((s, s), Image.BILINEAR)
                views[f"scale_{tag}"] = np.array(small.resize((512, 512), Image.BILINEAR))
        if r["label"] == "0":
            for name, pre in pre_variants.items():
                views[name] = decode(standardize(source, pre=pre))
        descs = {}
        if args.mode == "robust":
            extra, descs = robust_views(r, source, args.seed, detector)
            views.update(extra)
        orig_win = None
        for name, img in views.items():
            win, box = window_and_box(detector, img)
            status = "ok" if win is not None else "no_face_detected"
            if name == "orig":
                orig_win, orig_box = win, box
            meta.append(dict(image=r["image"], label=int(r["label"]), split=r["split"], fold=int(r["fold"]),
                             group_id=int(r["group_id"]), view=name, transform=descs.get(name, ""), status=status,
                             sharpness=float(cv2.Laplacian(cv2.cvtColor(win, cv2.COLOR_RGB2GRAY), cv2.CV_64F).var())
                             if win is not None else float("nan")))
            wins.append(win)
        if orig_win is not None:
            if r["split"] == "train":
                meta.append(dict(meta[-len(views)] | dict(view="flip")))
                wins.append(orig_win[:, ::-1].copy())
            masked = orig_win.copy()
            x0, y0, x1, y1 = orig_box
            masked[y0:y1, x0:x1] = 128
            meta.append(dict(meta[-len(views) - (r["split"] == "train")] | dict(view="masked")))
            wins.append(masked)
        if (n + 1) % 100 == 0:
            print(f"  prepared {n + 1}/{len(rows)} images ({time.time() - t0:.0f}s)", flush=True)

    ok = [i for i, w in enumerate(wins) if w is not None]
    feats = np.full((len(wins), len(FEATURE_NAMES)), np.nan, np.float32)
    scores = np.full(len(wins), np.nan, np.float32)
    for i in range(0, len(ok), args.batch):
        idx = ok[i:i + args.batch]
        f, s, _ = features(model, [wins[j] for j in idx], device)
        feats[idx], scores[idx] = f, s
    print(f"extracted {len(ok)} views ({len(wins) - len(ok)} without a detected face) in {time.time() - t0:.0f}s")

    cols = {k: np.array([m[k] for m in meta]) for k in meta[0]}
    np.savez_compressed(out, features=feats, original_score=scores, feature_names=np.array(FEATURE_NAMES),
                        checkpoint=args.checkpoint, **cols)
    by_view = {}
    for m in meta:
        by_view.setdefault(m["view"], [0, 0])[m["status"] == "ok"] += 1
    print("views (no_face, ok):", by_view)


if __name__ == "__main__":
    main()
