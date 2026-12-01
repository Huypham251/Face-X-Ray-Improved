"""Compare the feature head with the original Face X-Ray classifier + run shortcut checks.

All numbers are EXPLORATORY: every image here has been evaluated before.

1. Validation comparison (orig view, same images, same preprocessing for both models):
   detection rate, real false-positive rate, balanced accuracy, ROC AUC (+bootstrap CI),
   confusion matrices, skipped images; at 0.5 and at the validation-chosen cutoff.
2. Grouped 5-fold nested cross-validation (out-of-fold scores for every image):
   inner grouped CV picks the L2 strength and the cutoff; the original model's cutoff is
   chosen on the outer training folds. Gives a held-out estimate for all 508 images.
3. Shortcut checks:
   a. metadata probes (logistic regression on file properties) - before and after standardizing
   b. face-masked head (same recipe, face box greyed out)
   c. re-encoding: validation real faces re-encoded like the swaps' original compression
   d. matched pairs: swap vs its own background photo (out-of-fold scores)

Run from the repo root:  python feature_head/evaluate.py --run-name logreg
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from feature_head.train_head import (TRAIN_VIEWS, fit_logreg, load_features, predict, rows,  # noqa: E402
                                     sample_weights, select_and_fit)
from finetune.train_finetune import choose_cutoff, rates, roc_auc  # noqa: E402


def ci(scores, labels, fn, n=2000, seed=0):
    s, y = np.asarray(scores), np.asarray(labels, bool)
    pos, neg = np.where(y)[0], np.where(~y)[0]
    rng = np.random.default_rng(seed)
    v = [fn(s[i], y[i]) for i in (np.r_[rng.choice(neg, len(neg)), rng.choice(pos, len(pos))] for _ in range(n))]
    return [round(float(np.percentile(v, 2.5)), 4), round(float(np.percentile(v, 97.5)), 4)]


def block(scores, labels, cutoff):
    return dict(roc_auc=roc_auc(scores, labels), roc_auc_ci95=ci(scores, labels, roc_auc),
                at_0_5=rates(scores, labels, 0.5),
                at_0_5_bal_acc_ci95=ci(scores, labels, lambda s, y: rates(s, y, 0.5)["balanced_accuracy"]),
                at_cutoff=rates(scores, labels, cutoff),
                at_cutoff_bal_acc_ci95=ci(scores, labels, lambda s, y: rates(s, y, cutoff)["balanced_accuracy"]))


def load_head(path):
    h = torch.load(path, weights_only=False)
    return (h["weight"].numpy(), h["bias"], h["mean"].numpy(), h["std"].numpy()), h


def metadata_probe(X_tr, y_tr, X_va, y_va):
    w = np.where(y_tr == 1, 0.5 / (y_tr == 1).sum(), 0.5 / (y_tr == 0).sum())
    head = fit_logreg(X_tr, y_tr, w, l2=1e-3)
    return roc_auc(predict(head, X_va), y_va)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--masked-run", default="", help="run trained with --views masked (shortcut check b)")
    ap.add_argument("--data", default="feature_head_data")
    ap.add_argument("--ckpt-dir", default="checkpoints/feature_head")
    ap.add_argument("--out", default="", help="default: results/feature_head_<run>.json")
    args = ap.parse_args()

    out = ROOT / (args.out or f"results/feature_head_{args.run_name}.json")
    if out.exists() or out.with_suffix(".csv").exists():
        sys.exit(f"{out} (or its .csv) already exists; pass another --out.")
    F = load_features(ROOT / args.data)
    head, hmeta = load_head(ROOT / args.ckpt_dir / args.run_name / "head.pt")
    res = dict(run=args.run_name, exploratory=True, backbone=str(F["checkpoint"]))

    # ---------------- 1. validation comparison ----------------
    va_all = np.where((F["split"] == "val") & (F["view"] == "orig"))[0]
    va = va_all[F["status"][va_all] == "ok"]
    y = F["label"][va]
    s_head, s_orig = predict(head, F["features"][va].astype(np.float64)), F["original_score"][va].astype(np.float64)
    res["validation"] = dict(
        n_real=int((F["label"][va_all] == 0).sum()), n_swapped=int((F["label"][va_all] == 1).sum()),
        skipped_real=int(((F["label"][va_all] == 0) & (F["status"][va_all] != "ok")).sum()),
        skipped_swapped=int(((F["label"][va_all] == 1) & (F["status"][va_all] != "ok")).sum()),
        original=block(s_orig, y, choose_cutoff(s_orig, y)),
        feature_head=block(s_head, y, hmeta["cutoff"]),
        note="both cutoffs and the head's L2 were chosen on these validation images (optimistic)")

    # ---------------- 2. nested grouped cross-validation ----------------
    folds = sorted(set(F["fold"].tolist()))
    oof = {}
    for k in folds:
        inner = [f for f in folds if f != k]
        inner_scores, inner_orig = {}, {}
        for j in inner:   # inner grouped CV over the other folds -> pick L2
            tr_j = rows(F, None, TRAIN_VIEWS, [f for f in inner if f != j])
            va_j = rows(F, None, ("orig",), [j])
            for l2 in (1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0):
                h = fit_logreg(F["features"][tr_j].astype(np.float64), F["label"][tr_j], sample_weights(F, tr_j), l2)
                inner_scores.setdefault(l2, []).append((predict(h, F["features"][va_j].astype(np.float64)), F["label"][va_j]))
        l2 = max(inner_scores, key=lambda l: (roc_auc(np.concatenate([s for s, _ in inner_scores[l]]),
                                                      np.concatenate([t for _, t in inner_scores[l]])), l))
        inner_s = np.concatenate([s for s, _ in inner_scores[l2]])
        inner_y = np.concatenate([t for _, t in inner_scores[l2]])
        tr_k = rows(F, None, TRAIN_VIEWS, inner)
        h = fit_logreg(F["features"][tr_k].astype(np.float64), F["label"][tr_k], sample_weights(F, tr_k), l2)
        te = rows(F, None, ("orig",), [k])
        orig_tr = rows(F, None, ("orig",), inner)
        oof[k] = dict(idx=te, head=predict(h, F["features"][te].astype(np.float64)), l2=l2,
                      head_cut=choose_cutoff(inner_s, inner_y),
                      orig_cut=choose_cutoff(F["original_score"][orig_tr].astype(np.float64), F["label"][orig_tr]))
    idx = np.concatenate([oof[k]["idx"] for k in folds])
    y_o = F["label"][idx]
    h_o = np.concatenate([oof[k]["head"] for k in folds])
    o_o = F["original_score"][idx].astype(np.float64)
    pred_h = np.concatenate([oof[k]["head"] > oof[k]["head_cut"] for k in folds])
    pred_o = np.concatenate([F["original_score"][oof[k]["idx"]] > oof[k]["orig_cut"] for k in folds])

    def cut_rates(pred, yy):
        tp, fn = int((pred & (yy == 1)).sum()), int((~pred & (yy == 1)).sum())
        fp, tn = int((pred & (yy == 0)).sum()), int((~pred & (yy == 0)).sum())
        tpr, fpr = tp / (tp + fn), fp / (fp + tn)
        return dict(detection_rate=tpr, false_positive_rate=fpr, balanced_accuracy=(tpr + 1 - fpr) / 2,
                    tn=tn, fp=fp, fn=fn, tp=tp)
    res["nested_cv"] = dict(
        n_images=int(len(idx)), chosen_l2_per_fold={int(k): oof[k]["l2"] for k in folds},
        original=dict(roc_auc=roc_auc(o_o, y_o), roc_auc_ci95=ci(o_o, y_o, roc_auc),
                      at_0_5=rates(o_o, y_o, 0.5), at_train_fold_cutoff=cut_rates(pred_o, y_o)),
        feature_head=dict(roc_auc=roc_auc(h_o, y_o), roc_auc_ci95=ci(h_o, y_o, roc_auc),
                          at_0_5=rates(h_o, y_o, 0.5), at_train_fold_cutoff=cut_rates(pred_h, y_o)))

    # ---------------- 3a. metadata probes ----------------
    info = {r["image"]: r for r in csv.DictReader(open(ROOT / args.data / "images.csv"))}
    sharp = {F["image"][i]: F["sharpness"][i] for i in np.where((F["view"] == "orig") & (F["status"] == "ok"))[0]}

    def meta_matrix(names, post):
        X = []
        for n in names:
            r = info[n]
            if post:
                X.append([np.log(float(r["std_bytes"])), np.log1p(sharp.get(n, np.nan))])
            else:
                X.append([r["orig_format"] == "JPEG", r["orig_format"] == "WEBP", r["orig_format"] == "PNG",
                          float(r["orig_jpeg_table_mean"] or 0), np.log(float(r["orig_bytes"])), float(r["orig_width"])])
        return np.array(X, dtype=np.float64)
    tr_names = [n for n in info if info[n]["split"] == "train" and n in sharp]
    va_names = [n for n in info if info[n]["split"] == "val" and n in sharp]
    ytr = np.array([int(info[n]["label"]) for n in tr_names]); yva = np.array([int(info[n]["label"]) for n in va_names])
    post_va = meta_matrix(va_names, True)
    res["shortcut_metadata"] = dict(
        original_files_probe_val_auc=metadata_probe(meta_matrix(tr_names, False), ytr, meta_matrix(va_names, False), yva),
        standardized_probe_val_auc=metadata_probe(meta_matrix(tr_names, True), ytr, post_va, yva),
        standardized_file_size_alone_val_auc=roc_auc(post_va[:, 0], yva),
        face_window_sharpness_alone_val_auc=roc_auc(post_va[:, 1], yva),
        note="AUC 0.5 = no information; values far from 0.5 in either direction mean the property separates the classes")

    # ---------------- 3b. face-masked head ----------------
    if args.masked_run:
        mhead, mmeta = load_head(ROOT / args.ckpt_dir / args.masked_run / "head.pt")
        assert mmeta["views"] == "masked"
        mva = rows(F, "val", ("masked",))
        ms = predict(mhead, F["features"][mva].astype(np.float64))
        res["shortcut_face_masked"] = dict(val_auc=roc_auc(ms, F["label"][mva]),
                                           val_auc_ci95=ci(ms, F["label"][mva], roc_auc), n=int(len(mva)))

    # ---------------- 3c. re-encoding check (validation real faces) ----------------
    reenc = {}
    real_va = sorted({F["image"][i] for i in va if F["label"][i] == 0})
    for v in sorted({str(x) for x in F["view"] if str(x).startswith("pre_")}):
        a, b = [], []
        for n in real_va:
            i0 = np.where((F["image"] == n) & (F["view"] == "orig") & (F["status"] == "ok"))[0]
            i1 = np.where((F["image"] == n) & (F["view"] == v) & (F["status"] == "ok"))[0]
            if len(i0) and len(i1):
                a.append(i0[0]); b.append(i1[0])
        a, b = np.array(a), np.array(b)
        out_v = {}
        for name, fn, cut in (("feature_head", lambda ii: predict(head, F["features"][ii].astype(np.float64)), hmeta["cutoff"]),
                              ("original", lambda ii: F["original_score"][ii].astype(np.float64),
                               res["validation"]["original"]["at_cutoff"]["cutoff"])):
            sa, sb = fn(a), fn(b)
            out_v[name] = dict(n=int(len(a)), mean_score_standard=float(sa.mean()), mean_score_reencoded=float(sb.mean()),
                               mean_change=float((sb - sa).mean()),
                               fpr_standard_at_cutoff=float((sa > cut).mean()), fpr_reencoded_at_cutoff=float((sb > cut).mean()),
                               fpr_standard_at_0_5=float((sa > 0.5).mean()), fpr_reencoded_at_0_5=float((sb > 0.5).mean()))
        reenc[v] = out_v
    res["shortcut_reencoding_val_real"] = reenc

    # ---------------- 3d. matched pairs (out-of-fold) ----------------
    oof_score = {F["image"][i]: (s, o) for i, s, o in zip(idx, h_o, o_o)}
    pairs = []
    for n in oof_score:
        if n.startswith("face_swapped/"):
            bg = f"real/{int(Path(n).stem.split('_')[0]):05d}.png"
            if bg in oof_score:
                pairs.append((oof_score[n], oof_score[bg]))
    if pairs:
        res["matched_pairs_oof"] = dict(
            n_pairs=len(pairs),
            feature_head_swap_scored_higher=float(np.mean([s[0] > r[0] for s, r in pairs])),
            original_swap_scored_higher=float(np.mean([s[1] > r[1] for s, r in pairs])),
            note="share of (swap, its own background photo) pairs where the swap gets the higher fake score")

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2, default=float))
    with open(out.with_suffix(".csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["image", "label", "fold", "split", "oof_feature_head", "oof_original",
                    "val_feature_head", "val_original"])
        vals = {F["image"][i]: (sh, so) for i, sh, so in zip(va, s_head, s_orig)}
        for i, sh, so in zip(idx, h_o, o_o):
            n = F["image"][i]
            w.writerow([n, F["label"][i], F["fold"][i], F["split"][i], sh, so, *vals.get(n, ("", ""))])
    print(json.dumps(res, indent=2, default=float))


if __name__ == "__main__":
    main()
