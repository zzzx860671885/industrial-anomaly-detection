"""Save per-image anomaly scores and heatmaps so that downstream analysis
(PR-AUC, visualisation, error cases) can be done without re-running models.

Usage:
  python save_outputs.py --category bottle --ratios 0.1 1.0 --methods ae padim patchcore --seed 0
"""
import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import load_mask, load_rgb, load_splits, sample_normal
from metrics import top_fraction_mean
from run_experiment import build_method, fit_method, make_anomaly_fn

OUT_ROOT = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "outputs"
)


def save_one(args, method_name, ratio, seed, val_images, test_images, test_masks,
             test_meta, device):
    _, pool, _ = load_splits(args.category, val_size=args.val_size)
    train_paths = sample_normal(pool, ratio, seed)
    train_images = [load_rgb(p) for p in train_paths]

    sub = argparse.Namespace(**vars(args))
    sub.method = method_name
    model, fit_time, extra = fit_method(sub, build_method(sub, device),
                                        train_images, device, seed)
    anomaly_fn = make_anomaly_fn(sub, model, device)

    if method_name == "ae" and sub.ae_norm == "pixel":
        errs = np.stack([anomaly_fn(im) for im in val_images])
        mu, sd = errs.mean(axis=0), errs.std(axis=0) + 1e-6
        raw = anomaly_fn
        anomaly_fn = lambda img: (raw(img) - mu) / sd
        extra = f"{extra}; norm=pixel"

    val_scores, val_pixels = [], []
    for im in val_images:
        m = anomaly_fn(im)
        val_scores.append(top_fraction_mean(m))
        val_pixels.append(m.ravel())
    img_thr = float(np.quantile(val_scores, sub.img_quantile))
    pix_thr = float(np.quantile(np.concatenate(val_pixels), sub.pix_quantile))

    maps, scores = [], []
    for im in test_images:
        m = anomaly_fn(im).astype(np.float32)
        maps.append(m)
        scores.append(top_fraction_mean(m))
    maps = np.stack(maps).astype(np.float16)
    scores = np.asarray(scores, dtype=np.float32)
    masks = np.stack(test_masks).astype(np.uint8)
    labels = np.array([m["label"] for m in test_meta], dtype=np.uint8)
    defects = np.array([m["defect"] for m in test_meta])

    assert maps.shape[0] == len(test_images) == scores.size == labels.size
    assert not np.isnan(maps).any() and not np.isnan(scores).any(), "NaN in outputs"

    os.makedirs(OUT_ROOT, exist_ok=True)
    name = f"{args.category}__{method_name}__r{ratio:g}__s{seed}.npz"
    np.savez_compressed(
        os.path.join(OUT_ROOT, name),
        maps=maps, scores=scores, masks=masks, labels=labels, defects=defects,
        img_thr=img_thr, pix_thr=pix_thr, n_train=len(train_images),
        fit_time=fit_time, extra=extra,
    )
    fpr = float(((scores > img_thr) & (labels == 0)).sum() / max(1, (labels == 0).sum()))
    print(f"saved {name}: n_test={len(test_images)} map={maps.shape[1:]} "
          f"img_thr={img_thr:.4f} pix_thr={pix_thr:.4f} "
          f"FPR_on_good={fpr:.3f} ({extra})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--category", required=True)
    ap.add_argument("--ratios", type=float, nargs="+", default=[0.1, 1.0])
    ap.add_argument("--methods", nargs="+", default=["ae", "padim", "patchcore"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--val-size", type=int, default=30)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--padim-dims", type=int, default=100)
    ap.add_argument("--coreset-ratio", type=float, default=0.01)
    ap.add_argument("--max-patches", type=int, default=20000)
    ap.add_argument("--seed-padim", type=int, default=0)
    ap.add_argument("--ae-norm", default="pixel", choices=["none", "pixel"])
    ap.add_argument("--ae-sigma", type=float, default=4.0)
    ap.add_argument("--img-quantile", type=float, default=0.99)
    ap.add_argument("--pix-quantile", type=float, default=0.999)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    device = args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu"

    val_paths, _, items = load_splits(args.category, val_size=args.val_size)
    val_images = [load_rgb(p) for p in val_paths]
    test_images = [load_rgb(it.path) for it in items]
    test_masks = [load_mask(it.mask) for it in items]
    test_meta = [dict(label=it.label, defect=it.defect) for it in items]
    print(f"category={args.category} val={len(val_images)} test={len(test_images)}")

    for method_name in args.methods:
        for ratio in args.ratios:
            save_one(args, method_name, ratio, args.seed, val_images,
                     test_images, test_masks, test_meta, device)


if __name__ == "__main__":
    main()
