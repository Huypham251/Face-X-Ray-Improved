"""Train a logistic-regression head on frozen Face X-Ray features (real vs Kaggle swap).

* Training rows: train-split images, views orig/flip/jpeg_a/jpeg_b/scale_a/scale_b
  (all views of one image share that image's weight; classes weigh the same in total).
* Features are z-scored with training statistics.
* Model: Linear(n_features, 1) + sigmoid, L2 penalty on the weights, full-batch L-BFGS
  (float64, CPU - the head is tiny; MPS is used for feature extraction).
* The L2 strength is chosen by validation ROC AUC (orig view only); the cutoff is chosen on
  validation by maximum balanced accuracy. Results on these images are EXPLORATORY.

`--views masked` trains the same head on face-masked windows (shortcut check).
`--views robust --features features_robust.npz --select-on unchanged+augmented` adds the
aug_0..aug_5 views (random blur / JPEG / WebP, same recipe for both classes), picks the L2
strength by the mean of validation AUC on unchanged (orig) and randomly transformed
(randval_*) views, and picks the cutoff on those pooled validation views.

Run from the repo root:  python feature_head/train_head.py --run-name logreg
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from finetune.train_finetune import choose_cutoff, rates, roc_auc  # noqa: E402

TRAIN_VIEWS = ("orig", "flip", "jpeg_a", "jpeg_b", "scale_a", "scale_b")
L2_GRID = (1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0)
ROBUST_VIEWS = TRAIN_VIEWS + tuple(f"aug_{i}" for i in range(6))
RANDVAL_VIEWS = ("randval_0", "randval_1")
VIEW_SETS = {"augmented": TRAIN_VIEWS, "orig": ("orig",), "masked": ("masked",), "robust": ROBUST_VIEWS}


def load_features(data_dir, name="features.npz"):
    z = np.load(Path(data_dir) / name)
    return {k: z[k] for k in z.files}


def rows(F, split=None, views=("orig",), folds=None):
    m = (F["status"] == "ok") & np.isin(F["view"], views)
    if split is not None:
        m &= F["split"] == split
    if folds is not None:
        m &= np.isin(F["fold"], list(folds))
    return np.where(m)[0]


def sample_weights(F, idx):
    """Each image weighs 1 (split over its views); both classes weigh the same in total."""
    imgs, inv, counts = np.unique(F["image"][idx], return_inverse=True, return_counts=True)
    w = 1.0 / counts[inv]
    y = F["label"][idx]
    for c in (0, 1):
        w[y == c] *= 0.5 / w[y == c].sum()
    return w


def fit_logreg(X, y, w, l2, max_iter=500):
    """Weighted L2 logistic regression; returns (weights, bias, mean, std)."""
    mean, std = X.mean(0), X.std(0)
    std[std < 1e-8] = 1.0
    Xt = torch.tensor((X - mean) / std, dtype=torch.float64)
    yt, wt = torch.tensor(y, dtype=torch.float64), torch.tensor(w, dtype=torch.float64)
    W = torch.zeros(X.shape[1], dtype=torch.float64, requires_grad=True)
    b = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([W, b], lr=1, max_iter=max_iter, line_search_fn="strong_wolfe",
                            tolerance_grad=1e-9, tolerance_change=1e-12)

    def closure():
        opt.zero_grad()
        loss = (wt * torch.nn.functional.binary_cross_entropy_with_logits(Xt @ W + b, yt, reduction="none")).sum() \
            + 0.5 * l2 * (W ** 2).sum()   # data term is a weighted mean (weights sum to 1)
        loss.backward()
        return loss

    opt.step(closure)
    return W.detach().numpy(), float(b.item()), mean, std


def predict(head, X):
    W, b, mean, std = head
    return 1.0 / (1.0 + np.exp(-(((X - mean) / std) @ W + b)))


def select_and_fit(F, train_idx, val_idx, grid=L2_GRID, val_aug_idx=None):
    """Pick L2 by validation AUC (ties -> stronger penalty), return head, l2, val scores, table.
    With `val_aug_idx`, the criterion is the mean of the AUCs on val_idx and val_aug_idx, and the
    returned scores are for val_idx followed by val_aug_idx (for pooled cutoff selection)."""
    Xtr, ytr, wtr = F["features"][train_idx].astype(np.float64), F["label"][train_idx], sample_weights(F, train_idx)
    sel = [val_idx] if val_aug_idx is None else [val_idx, val_aug_idx]
    table, best = [], None
    for l2 in grid:
        head = fit_logreg(Xtr, ytr, wtr, l2)
        scores = [predict(head, F["features"][i].astype(np.float64)) for i in sel]
        aucs = [roc_auc(s, F["label"][i]) for s, i in zip(scores, sel)]
        crit = float(np.mean(aucs))
        table.append(dict(l2=l2, val_auc=crit, val_auc_parts=aucs))
        if best is None or (crit, l2) > (best[0], best[1]):
            best = (crit, l2, head, np.concatenate(scores))
    return best[2], best[1], best[3], table


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--data", default="feature_head_data")
    ap.add_argument("--out-dir", default="checkpoints/feature_head")
    ap.add_argument("--views", default="augmented", choices=sorted(VIEW_SETS),
                    help="augmented = orig+flip+jpeg+scale views; masked = face-masked windows (shortcut check); "
                         "robust = augmented + aug_0..5")
    ap.add_argument("--features", default="features.npz")
    ap.add_argument("--select-on", default="unchanged", choices=["unchanged", "unchanged+augmented"])
    args = ap.parse_args()

    run_dir = ROOT / args.out_dir / args.run_name
    if run_dir.exists():
        sys.exit(f"{run_dir} already exists; choose another --run-name.")
    F = load_features(ROOT / args.data, args.features)
    va_views = ("masked",) if args.views == "masked" else ("orig",)
    tr, va = rows(F, "train", VIEW_SETS[args.views]), rows(F, "val", va_views)
    va_aug = rows(F, "val", RANDVAL_VIEWS) if args.select_on == "unchanged+augmented" else None
    head, l2, s_sel, table = select_and_fit(F, tr, va, val_aug_idx=va_aug)
    y_sel = F["label"][va] if va_aug is None else np.r_[F["label"][va], F["label"][va_aug]]
    cut = choose_cutoff(s_sel, y_sel)
    s_va, y_va = s_sel[:len(va)], F["label"][va]

    run_dir.mkdir(parents=True)
    W, b, mean, std = head
    torch.save(dict(weight=torch.tensor(W), bias=b, mean=torch.tensor(mean), std=torch.tensor(std), l2=l2,
                    cutoff=cut, views=args.views, select_on=args.select_on, features_file=args.features,
                    feature_names=list(F["feature_names"]),
                    checkpoint_backbone=str(F["checkpoint"])), run_dir / "head.pt")
    report = dict(run=args.run_name, exploratory=True, views=args.views, select_on=args.select_on,
                  features_file=args.features,
                  train_images=int(len(np.unique(F["image"][tr]))), train_rows=int(len(tr)),
                  val_images=int(len(va)), l2_grid=table, chosen_l2=l2, val_cutoff=cut,
                  val_auc=roc_auc(s_va, y_va), val_at_0_5=rates(s_va, y_va, 0.5), val_at_cutoff=rates(s_va, y_va, cut))
    (run_dir / "train_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
