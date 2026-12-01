"""Robustness comparison: original model vs previous head vs robust head (frozen backbone).

All numbers are EXPLORATORY: every image has been evaluated before.

Conditions (applied to BOTH classes; built from the original file -> 512 px -> transform ->
standard JPEG q75): unchanged (orig), JPEG q92, JPEG q50, WebP q80, WebP q50, blur 0.8, blur 1.5.
Face-only blur (sigma 1.0, real faces only) measures sensitivity to LOCAL blur on real faces; it
does not show that blur is the only cue the head uses.

1. Validation split: each model at 0.5 and at its own validation-chosen cutoff
   (previous head: stored cutoff from unchanged validation; robust head: stored cutoff from
   unchanged + random-transform validation; original: chosen on unchanged validation).
2. Grouped 5-fold nested cross-validation. For every outer fold, the L2 strength AND the cutoff
   of each head recipe are chosen only from inner grouped CV on the outer training folds
   (previous recipe: unchanged views; robust recipe: unchanged + randval views). The original
   model's cutoff is chosen on the outer training folds. All views of an image share its fold.

Run from the repo root:
  python feature_head/evaluate_robustness.py --run-name logreg_robust --previous-run logreg
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from feature_head.evaluate import ci, load_head  # noqa: E402
from feature_head.train_head import (L2_GRID, RANDVAL_VIEWS, ROBUST_VIEWS, TRAIN_VIEWS, fit_logreg,  # noqa: E402
                                     load_features, predict, rows, sample_weights)
from finetune.train_finetune import choose_cutoff, rates, roc_auc  # noqa: E402

CONDITIONS = ["orig", "cond_jpeg92", "cond_jpeg50", "cond_webp80", "cond_webp50", "cond_blur0.8", "cond_blur1.5"]
FACEBLUR = "cond_faceblur1.0"
RECIPES = {"previous_head": dict(views=TRAIN_VIEWS, select=("orig",)),
           "robust_head": dict(views=ROBUST_VIEWS, select=("orig",) + RANDVAL_VIEWS)}


def X(F, idx):
    return F["features"][idx].astype(np.float64)


def metrics(s, y, cutoff):
    return dict(n_real=int((y == 0).sum()), n_swapped=int((y == 1).sum()), roc_auc=roc_auc(s, y),
                roc_auc_ci95=ci(s, y, roc_auc), at_0_5=rates(s, y, 0.5), at_cutoff=rates(s, y, cutoff))


def pred_rates(pred, y):
    tp, fn = int((pred & (y == 1)).sum()), int((~pred & (y == 1)).sum())
    fp, tn = int((pred & (y == 0)).sum()), int((~pred & (y == 0)).sum())
    tpr, fpr = tp / max(tp + fn, 1), fp / max(fp + tn, 1)
    return dict(detection_rate=tpr, false_positive_rate=fpr, balanced_accuracy=(tpr + 1 - fpr) / 2,
                tn=tn, fp=fp, fn=fn, tp=tp)


def nested_recipe(F, recipe, outer_folds, inner_folds):
    """Inner grouped CV over `inner_folds`: choose L2 by mean AUC over the selection views,
    then the cutoff on the pooled inner out-of-fold scores; refit on all inner folds."""
    pooled = {l2: {v: ([], []) for v in recipe["select"]} for l2 in L2_GRID}
    for j in inner_folds:
        tr = rows(F, None, recipe["views"], [f for f in inner_folds if f != j])
        heads = {l2: fit_logreg(X(F, tr), F["label"][tr], sample_weights(F, tr), l2) for l2 in L2_GRID}
        for v in recipe["select"]:
            te = rows(F, None, (v,), [j])
            for l2, h in heads.items():
                pooled[l2][v][0].append(predict(h, X(F, te)))
                pooled[l2][v][1].append(F["label"][te])

    def crit(l2):
        return np.mean([roc_auc(np.concatenate(s), np.concatenate(y)) for s, y in pooled[l2].values()])
    l2 = max(L2_GRID, key=lambda l: (crit(l), l))
    s_all = np.concatenate([np.concatenate(s) for s, _ in pooled[l2].values()])
    y_all = np.concatenate([np.concatenate(y) for _, y in pooled[l2].values()])
    tr = rows(F, None, recipe["views"], inner_folds)
    return fit_logreg(X(F, tr), F["label"][tr], sample_weights(F, tr), l2), l2, choose_cutoff(s_all, y_all)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-name", required=True, help="robust head run")
    ap.add_argument("--previous-run", default="logreg", help="'' = no previous head (e.g. a new dataset version)")
    ap.add_argument("--data", default="feature_head_data")
    ap.add_argument("--features", default="features_robust.npz")
    ap.add_argument("--ckpt-dir", default="checkpoints/feature_head")
    ap.add_argument("--out", default="results/feature_head_robust.json")
    args = ap.parse_args()

    out = ROOT / args.out
    if out.exists() or out.with_suffix(".csv").exists():
        sys.exit(f"{out} (or its .csv) already exists; pass another --out.")
    F = load_features(ROOT / args.data, args.features)
    new_head, new_meta = load_head(ROOT / args.ckpt_dir / args.run_name / "head.pt")
    prev_head, prev_meta = (load_head(ROOT / args.ckpt_dir / args.previous_run / "head.pt")
                            if args.previous_run else (None, None))
    res = dict(exploratory=True, data=args.data, run=args.run_name, run_views=new_meta["views"],
               run_select_on=new_meta.get("select_on", "unchanged"), previous_run=args.previous_run or None,
               features=args.features, run_head_l2=new_meta["l2"],
               previous_head_l2=prev_meta["l2"] if prev_meta else None,
               note="validation/nested-CV model names: 'robust_head' = the --run-name head (validation) / "
                    "the robust recipe (nested CV); 'previous_head' = the --previous-run head (validation) / "
                    "the plain logistic recipe orig+flip+jpeg+scale, unchanged-view selection (nested CV)")

    # parity: unchanged views must equal the features the previous head was evaluated on
    if (ROOT / args.data / "features.npz").exists():
        old = load_features(ROOT / args.data, "features.npz")
        key = lambda G, i: (G["image"][i], G["view"][i])
        old_ix = {key(old, i): i for i in range(len(old["image"])) if old["status"][i] == "ok"}
        shared = [(i, old_ix[key(F, i)]) for i in range(len(F["image"])) if F["status"][i] == "ok" and key(F, i) in old_ix]
        res["parity_with_previous_features"] = dict(
            n_rows=len(shared), max_abs_feature_diff=float(max(np.abs(F["features"][a] - old["features"][b]).max() for a, b in shared)),
            max_abs_original_score_diff=float(max(abs(F["original_score"][a] - old["original_score"][b]) for a, b in shared)))

    va_orig = rows(F, "val", ("orig",))
    orig_cut = choose_cutoff(F["original_score"][va_orig].astype(np.float64), F["label"][va_orig])
    score = {"original": lambda idx: F["original_score"][idx].astype(np.float64),
             "robust_head": lambda idx: predict(new_head, X(F, idx))}
    cutoff = {"original": orig_cut, "robust_head": new_meta["cutoff"]}
    if prev_head is not None:
        score["previous_head"] = lambda idx: predict(prev_head, X(F, idx))
        cutoff["previous_head"] = prev_meta["cutoff"]
    res["validation_cutoffs"] = cutoff

    # ---------------- 1. validation ----------------
    per_image = []
    val = {}
    for c in CONDITIONS:
        all_c = np.where((F["split"] == "val") & (F["view"] == c))[0]
        idx = all_c[F["status"][all_c] == "ok"]
        y = F["label"][idx]
        val[c] = dict(skipped=int(len(all_c) - len(idx)))
        for m in score:
            s = score[m](idx)
            val[c][m] = metrics(s, y, cutoff[m])
            per_image += [dict(part="validation", condition=c, model=m, image=F["image"][i], label=int(F["label"][i]),
                               fold=int(F["fold"][i]), score=float(v)) for i, v in zip(idx, s)]
    res["validation"] = val

    def faceblur_block(idx_pairs, scorer, cut):
        a, b = np.array([p[0] for p in idx_pairs]), np.array([p[1] for p in idx_pairs])
        sa, sb = scorer(a), scorer(b)
        return dict(n_real=int(len(a)), mean_score_unchanged=float(sa.mean()), mean_score_faceblur=float(sb.mean()),
                    fpr_unchanged_at_0_5=float((sa > 0.5).mean()), fpr_faceblur_at_0_5=float((sb > 0.5).mean()),
                    fpr_unchanged_at_cutoff=float((sa > cut).mean()), fpr_faceblur_at_cutoff=float((sb > cut).mean()))

    def pairs_for(images):
        out = []
        for n in images:
            i0 = np.where((F["image"] == n) & (F["view"] == "orig") & (F["status"] == "ok"))[0]
            i1 = np.where((F["image"] == n) & (F["view"] == FACEBLUR) & (F["status"] == "ok"))[0]
            if len(i0) and len(i1):
                out.append((i0[0], i1[0]))
        return out
    val_real = sorted({F["image"][i] for i in va_orig if F["label"][i] == 0})
    res["validation_faceblur_real"] = {m: faceblur_block(pairs_for(val_real), score[m], cutoff[m]) for m in score}

    # ---------------- 2. nested grouped CV ----------------
    folds = sorted(set(F["fold"].tolist()))
    oof = {m: {c: ([], [], []) for c in CONDITIONS + [FACEBLUR]} for m in ["original", *RECIPES]}
    chosen = {}
    for k in folds:
        inner = [f for f in folds if f != k]
        models = {}
        for name, recipe in RECIPES.items():
            h, l2, cut = nested_recipe(F, recipe, [k], inner)
            models[name] = (lambda idx, h=h: predict(h, X(F, idx)), cut)
            chosen.setdefault(name, {})[int(k)] = dict(l2=l2, cutoff=cut)
        tr_orig = rows(F, None, ("orig",), inner)
        ocut = choose_cutoff(F["original_score"][tr_orig].astype(np.float64), F["label"][tr_orig])
        models["original"] = (lambda idx: F["original_score"][idx].astype(np.float64), ocut)
        chosen.setdefault("original", {})[int(k)] = dict(cutoff=ocut)
        for c in CONDITIONS + [FACEBLUR]:
            te = rows(F, None, (c,), [k])
            for m, (fn, cut) in models.items():
                s = fn(te)
                oof[m][c][0].append(s)
                oof[m][c][1].append(F["label"][te])
                oof[m][c][2].append(s > cut)
                per_image += [dict(part="nested_cv", condition=c, model=m, image=F["image"][i], label=int(F["label"][i]),
                                   fold=int(F["fold"][i]), score=float(v)) for i, v in zip(te, s)]
        print(f"outer fold {k} done", flush=True)
    cv = {}
    for c in CONDITIONS:
        all_c = np.where(F["view"] == c)[0]
        cv[c] = dict(skipped=int((F["status"][all_c] != "ok").sum()))
        for m in oof:
            s, y, p = (np.concatenate(x) for x in oof[m][c])
            cv[c][m] = dict(n_real=int((y == 0).sum()), n_swapped=int((y == 1).sum()), roc_auc=roc_auc(s, y),
                            roc_auc_ci95=ci(s, y, roc_auc), at_0_5=rates(s, y, 0.5),
                            at_train_fold_cutoff=pred_rates(p, y))
    fb = {}
    for m in oof:
        s1, _, p1 = (np.concatenate(x) for x in oof[m][FACEBLUR])
        s0, y0, p0 = (np.concatenate(x) for x in oof[m]["orig"])
        real0 = y0 == 0
        fb[m] = dict(n_real_faceblur=int(len(s1)), n_real_unchanged=int(real0.sum()),
                     mean_score_unchanged=float(s0[real0].mean()), mean_score_faceblur=float(s1.mean()),
                     fpr_unchanged_at_0_5=float((s0[real0] > 0.5).mean()), fpr_faceblur_at_0_5=float((s1 > 0.5).mean()),
                     fpr_unchanged_at_cutoff=float(p0[real0].mean()), fpr_faceblur_at_cutoff=float(p1.mean()))
    res["nested_cv"] = dict(per_condition=cv, faceblur_real=fb, chosen_per_fold=chosen)

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2, default=float))
    with open(out.with_suffix(".csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(per_image[0]))
        w.writeheader()
        w.writerows(per_image)
    print(f"saved {out} and {out.with_suffix('.csv')}")


if __name__ == "__main__":
    main()
