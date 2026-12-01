"""Evaluate the original Face X-Ray classifier and the saved v2 feature head on the finalized
independent test set (unused FFHQ identities + swaps made with InsightFace inswapper_128).

Everything is fixed: original frozen backbone checkpoint, checkpoints/feature_head/swap_classifier/head.pt
(renamed from logreg_v2; same file, md5 5e226c24489812375f952ef9447955ac),
the v2 preprocessing (original -> 512 px -> standard JPEG q75 -> largest dlib face -> 2x box ->
317 -> window [60:316, 30:286]) and the 0.5 cutoff. Nothing is trained or tuned on this set.

Reported separately, at 0.5:
  matched   : target photos (real) vs their swaps - detection, false-positive rate, balanced
              accuracy, ROC AUC (+bootstrap CI), confusion matrix, skipped images, and the share
              of pairs where the swap scores above its own target photo
  unrelated : additional real photos - false-positive rate and skipped images
Compression checks (both classes, built before standardization): JPEG q92, JPEG q50, WebP q80, WebP q50.
Primary set = no exclusion and no identity-overlap flag; sensitivity set also keeps flagged items.

Run (facexray env, repo root):  python independent_test/evaluate.py
"""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import dlib
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from feature_head.evaluate import ci, load_head  # noqa: E402
from feature_head.extract_features import check_frozen_eval, features, transformed, window_and_box  # noqa: E402
from feature_head.train_head import predict  # noqa: E402
from finetune.train_finetune import load_model, pick_device, rates, roc_auc  # noqa: E402

DATA = ROOT / "independent_test" / "data"
CONDITIONS = {"unchanged": None, "jpeg92": ("JPEG", 92), "jpeg50": ("JPEG", 50),
              "webp80": ("WEBP", 80), "webp50": ("WEBP", 50)}
CUTOFF = 0.5


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--head", default="checkpoints/feature_head/swap_classifier/head.pt")
    ap.add_argument("--checkpoint", default="checkpoints/best_model.pth.tar")
    ap.add_argument("--out", default="results/independent_test_v2head.json")
    args = ap.parse_args()
    out = ROOT / args.out
    if out.exists() or out.with_suffix(".csv").exists():
        sys.exit(f"{out} (or .csv) exists; pass another --out.")

    # ---- the finalized set must be unchanged since finalize ----
    records = list(csv.DictReader(open(DATA / "records.csv")))
    manifest = json.loads((DATA / "manifest.json").read_text())
    bad = [f for f, m in manifest.items() if hashlib.md5((ROOT / f).read_bytes()).hexdigest() != m]
    if bad:
        sys.exit(f"files changed since finalize: {bad[:5]}")

    device = pick_device()
    model, _ = load_model(ROOT / args.checkpoint, device)
    model.eval()
    model.requires_grad_(False)
    check_frozen_eval(model)
    head, hmeta = load_head(ROOT / args.head)
    detector = dlib.get_frontal_face_detector()

    rows = []
    for r in records:
        if r["exclusion"]:
            continue
        for cond, comp in CONDITIONS.items():
            win, _ = window_and_box(detector, transformed(ROOT / r["file"], comp=comp))
            rows.append(dict(file=r["file"], role=r["role"], label=int(r["label"]), pair_id=r["pair_id"],
                             condition=cond, primary=r["included_primary"] == "True",
                             status="ok" if win is not None else "no_face_detected", _win=win))
    ok = [x for x in rows if x["status"] == "ok"]
    for i in range(0, len(ok), 32):
        batch = ok[i:i + 32]
        f, s, _ = features(model, [x["_win"] for x in batch], device)
        for x, fv, sv in zip(batch, f, s):
            x["score_original"] = float(sv)
            x["score_v2_head"] = float(predict(head, fv[None].astype(np.float64))[0])
    for x in rows:
        x.pop("_win")

    def summarize(subset_rows, cond):
        rs = [x for x in subset_rows if x["condition"] == cond]
        matched = [x for x in rs if x["role"] in ("target_real", "swap")]
        unrel = [x for x in rs if x["role"] == "unrelated_real"]
        res = dict(matched_total=dict(real=sum(x["label"] == 0 for x in matched), swaps=sum(x["label"] == 1 for x in matched)),
                   matched_skipped=dict(real=sum(x["label"] == 0 and x["status"] != "ok" for x in matched),
                                        swaps=sum(x["label"] == 1 and x["status"] != "ok" for x in matched)),
                   unrelated_total=len(unrel), unrelated_skipped=sum(x["status"] != "ok" for x in unrel))
        for m in ("original", "v2_head"):
            mk = [x for x in matched if x["status"] == "ok"]
            s, y = np.array([x[f"score_{m}"] for x in mk]), np.array([x["label"] for x in mk])
            sc = {(x["pair_id"], x["label"]): x[f"score_{m}"] for x in mk}
            pairs = [(sc[(p, 1)], sc[(p, 0)]) for p, lab in sc if lab == 1 and (p, 0) in sc]
            ur = np.array([x[f"score_{m}"] for x in unrel if x["status"] == "ok"])
            res[m] = dict(
                matched=dict(roc_auc=roc_auc(s, y), roc_auc_ci95=ci(s, y, roc_auc), at_0_5=rates(s, y, CUTOFF),
                             bal_acc_ci95=ci(s, y, lambda a, b: rates(a, b, CUTOFF)["balanced_accuracy"]),
                             n_pairs_both_scored=len(pairs),
                             swap_scored_above_own_target=float(np.mean([a > b for a, b in pairs])) if pairs else None),
                unrelated=dict(n_scored=int(len(ur)), false_positives=int((ur > CUTOFF).sum()),
                               false_positive_rate=float((ur > CUTOFF).mean()) if len(ur) else None,
                               median_score=float(np.median(ur)) if len(ur) else None))
        return res

    result = dict(exploratory=False, cutoff=CUTOFF, head=args.head, head_cutoff_stored=hmeta.get("cutoff"),
                  backbone=args.checkpoint, description="evaluation on unused FFHQ identities with a documented swap "
                  "tool (InsightFace inswapper_128); fixed models, preprocessing and 0.5 cutoff; nothing tuned on this set",
                  primary={c: summarize([x for x in rows if x["primary"]], c) for c in CONDITIONS},
                  sensitivity_including_flagged={c: summarize(rows, c) for c in CONDITIONS})
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, default=float))
    with open(out.with_suffix(".csv"), "w", newline="") as fh:
        fields = ["file", "role", "label", "pair_id", "condition", "primary", "status", "score_original", "score_v2_head"]
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows({k: x.get(k, "") for k in fields} for x in rows)
    print(f"saved {out} and {out.with_suffix('.csv')}")


if __name__ == "__main__":
    main()
