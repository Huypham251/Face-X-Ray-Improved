"""Generate face swaps with InsightFace inswapper_128 (run in the `facexray-swap` conda env).

Models come from the official InsightFace GitHub releases (pretrained models: non-commercial
research only). Their byte sizes are checked against the release listing and SHA-256 is recorded.

Predefined face selection: the largest detected face (buffalo_l detector) in the target photo
receives the identity of the largest detected face in the donor photo; paste_back=True writes
the swapped face back into the full target photo, saved losslessly as PNG.

Padding (pilot v2): FFHQ faces nearly fill the 1024x1024 frame and buffalo_l misses many of them,
so target, donor and every output re-check are run on a copy with a PAD-pixel black border.
The swap is done on the padded target and the result is cropped back to the original size.
`pad_spill_frac` records how much of the pasted change fell into the border (lost by cropping).

Validity rules (an invalid swap is excluded, never replaced):
  no face in target or donor | unreadable/wrong-size output | face region essentially unchanged
  (mean abs difference <= 2/255 inside the target face box) | output face not aligned with the
  target face (5-point landmark error > 10% of the face-box width, or no face found in output).
Recorded but NOT used for exclusion (difficult swaps are kept): identity transfer, i.e. ArcFace
cosine similarity of the output to the donor vs. to the target. (The swapper itself uses these
embeddings, so this is only a sanity check.)

Usage (repo root):
  <facexray-swap python> independent_test/make_swaps.py --selection selection_pilot.csv --out swaps_pilot.csv --sheet pilot_sheet.png
  <facexray-swap python> independent_test/make_swaps.py --selection selection.csv --out swaps.csv
"""
import argparse
import csv
import hashlib
import subprocess
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "independent_test" / "data"
PAD = 256


def padded(img):
    return cv2.copyMakeBorder(img, PAD, PAD, PAD, PAD, cv2.BORDER_CONSTANT, value=(0, 0, 0))
MODELS = {
    "inswapper_128.onnx": ("https://github.com/deepinsight/insightface/releases/download/model-zoo/inswapper_128.onnx", 554253681),
    "buffalo_l.zip": ("https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip", 288621354),
}


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch_models():
    mdir = OUT / "models"
    mdir.mkdir(parents=True, exist_ok=True)
    info = {}
    for name, (url, size) in MODELS.items():
        p = mdir / name
        if not p.exists() or p.stat().st_size != size:
            subprocess.run(["curl", "-sSL", "--max-time", "1800", "-o", str(p), url], check=True)
        if p.stat().st_size != size:
            sys.exit(f"{name}: size {p.stat().st_size} != official release size {size}")
        info[name] = dict(url=url, bytes=size, sha256=sha256(p))
    pack = mdir / "insightface" / "models" / "buffalo_l"
    if not pack.exists():
        pack.mkdir(parents=True)
        with zipfile.ZipFile(mdir / "buffalo_l.zip") as z:
            for m in z.namelist():
                if m.endswith(".onnx"):
                    (pack / Path(m).name).write_bytes(z.read(m))
    return info


def largest(faces):
    return max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1])) if faces else None


def cos(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selection", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sheet", default="", help="contact sheet (target | donor | swap) for visual review")
    args = ap.parse_args()
    out_csv = OUT / args.out
    if out_csv.exists():
        sys.exit(f"{out_csv} exists; delete it to regenerate.")

    import insightface
    import onnxruntime
    from insightface.app import FaceAnalysis
    info = fetch_models()
    app = FaceAnalysis(name="buffalo_l", root=str(OUT / "models" / "insightface"), providers=["CPUExecutionProvider"])
    app.prepare(ctx_id=-1, det_size=(640, 640))
    swapper = insightface.model_zoo.get_model(str(OUT / "models" / "inswapper_128.onnx"), providers=["CPUExecutionProvider"])
    tool = (f"insightface {insightface.__version__} inswapper_128.onnx sha256={info['inswapper_128.onnx']['sha256'][:16]} "
            f"+ buffalo_l sha256={info['buffalo_l.zip']['sha256'][:16]}; onnxruntime {onnxruntime.__version__} CPU; "
            f"largest face, {PAD}px black border for detection+swap then cropped back, paste_back=True, PNG")

    sel = list(csv.DictReader(open(OUT / args.selection)))
    pairs = {}
    for r in sel:
        if r["pair_id"] != "":
            pairs.setdefault(int(r["pair_id"]), {})[r["role"]] = r
    (OUT / "swaps").mkdir(exist_ok=True)
    rows, tiles = [], []
    for k in sorted(pairs):
        t, d = pairs[k]["target_real"], pairs[k]["donor"]
        timg, dimg = cv2.imread(str(ROOT / t["file"])), cv2.imread(str(ROOT / d["file"]))
        tpad, dpad = padded(timg), padded(dimg)
        tf, df = largest(app.get(tpad)), largest(app.get(dpad))     # coordinates are in padded frame
        row = dict(pair_id=k, target_ffhq=t["ffhq_index"], donor_ffhq=d["ffhq_index"], file="", valid=False,
                   invalid_reason="", target_det_score="", donor_det_score="", face_change="",
                   landmark_error_frac="", pad_spill_frac="", cos_out_donor="", cos_out_target="",
                   cos_target_donor="", tool=tool)
        if tf is None or df is None:
            row["invalid_reason"] = "no_face_in_" + ("target" if tf is None else "donor")
            rows.append(row)
            continue
        row.update(target_det_score=round(float(tf.det_score), 3), donor_det_score=round(float(df.det_score), 3))
        out_pad = swapper.get(tpad, tf, df, paste_back=True)
        changed = np.abs(out_pad.astype(int) - tpad.astype(int)).max(2) > 2
        inner = np.zeros(changed.shape, bool)
        inner[PAD:-PAD, PAD:-PAD] = True
        row["pad_spill_frac"] = round(float((changed & ~inner).sum() / max(changed.sum(), 1)), 4)
        out = out_pad[PAD:-PAD, PAD:-PAD]
        name = f"swaps/swap_{k:03d}_{t['ffhq_index']}_{d['ffhq_index']}.png"
        cv2.imwrite(str(OUT / name), out)
        back = cv2.imread(str(OUT / name))
        x0, y0, x1, y1 = [int(v) - PAD for v in tf.bbox]   # face box in original coordinates
        x0, y0 = max(0, x0), max(0, y0)
        x1, y1 = min(timg.shape[1], x1), min(timg.shape[0], y1)
        reasons = []
        if back is None or back.shape != timg.shape:
            reasons.append("unreadable_or_wrong_size")
        else:
            change = float(np.abs(back[y0:y1, x0:x1].astype(int) - timg[y0:y1, x0:x1].astype(int)).mean())
            of = largest(app.get(padded(back)))   # same padded frame as tf -> landmarks comparable
            row["face_change"] = round(change, 2)
            if change <= 2:
                reasons.append("face_unchanged")
            if of is None:
                reasons.append("no_face_in_output")
            else:
                err = float(np.linalg.norm(of.kps - tf.kps, axis=1).mean() / (x1 - x0))
                row.update(landmark_error_frac=round(err, 4), cos_out_donor=round(cos(of.normed_embedding, df.normed_embedding), 3),
                           cos_out_target=round(cos(of.normed_embedding, tf.normed_embedding), 3),
                           cos_target_donor=round(cos(tf.normed_embedding, df.normed_embedding), 3))
                if err > 0.10:
                    reasons.append("output_face_misaligned")
        row.update(file=str((OUT / name).relative_to(ROOT)), valid=not reasons, invalid_reason=";".join(reasons))
        rows.append(row)
        if args.sheet:
            tiles.append(np.hstack([cv2.resize(x, (256, 256)) for x in (timg, dimg, back)]))
        print(f"pair {k}: valid={row['valid']} {row['invalid_reason']} change={row['face_change']} "
              f"lm_err={row['landmark_error_frac']} cos(out,donor)={row['cos_out_donor']} cos(out,target)={row['cos_out_target']}",
              flush=True)

    with open(out_csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    if args.sheet and tiles:
        cv2.imwrite(str(OUT / args.sheet), np.vstack(tiles))
    ok = [r for r in rows if r["valid"]]
    transfer = sum(1 for r in ok if r["cos_out_donor"] != "" and r["cos_out_donor"] > r["cos_out_target"])
    print(f"valid {len(ok)}/{len(rows)}; identity moved towards donor in {transfer}/{len(ok)}; saved {out_csv}")


if __name__ == "__main__":
    main()
