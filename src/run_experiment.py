import argparse
import csv
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import IMG_SIZE, load_mask, load_rgb, load_splits, sample_normal
from metrics import auroc, dice_iou, prf, top_fraction_mean

OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
OVERALL_CSV = os.path.join(OUT_DIR, "results.csv")
PERTYPE_CSV = os.path.join(OUT_DIR, "per_type.csv")

OVERALL_FIELDS = [
    "method", "category", "ratio", "seed", "n_train",
    "image_auroc", "precision", "recall", "f1",
    "pixel_auroc", "dice", "iou",
    "fit_time_s", "infer_ms", "extra",
]
PERTYPE_FIELDS = [
    "method", "category", "ratio", "seed", "defect", "n_images",
    "image_auroc", "recall", "pixel_auroc", "dice",
]


def upsample(score_map, size=IMG_SIZE):
    if score_map.shape == (size, size):
        return score_map
    t = torch.from_numpy(np.asarray(score_map, dtype=np.float32))[None, None]
    t = F.interpolate(t, size=(size, size), mode="bilinear", align_corners=False)
    return t[0, 0].numpy()


def append_csv(path, fields, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    write_header = not os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        if write_header:
            w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fields})


def build_method(args, device):
    if args.method == "ae":
        return None
    if args.method == "padim":
        from features import ResNetFeatureExtractor
        from padim import PaDiM
        ex = ResNetFeatureExtractor(device)
        return PaDiM(ex, n_features=args.padim_dims, seed=args.seed_padim)
    if args.method == "patchcore":
        from features import ResNetFeatureExtractor
        from patchcore import PatchCore
        ex = ResNetFeatureExtractor(device)
        return PatchCore(ex, coreset_ratio=args.coreset_ratio,
                         max_patches=args.max_patches, seed=args.seed_padim)
    raise ValueError(args.method)


def fit_method(args, method, train_images, device, seed):
    t0 = time.time()
    extra = ""
    if args.method == "ae":
        from ae import train_autoencoder
        model = train_autoencoder(train_images, device, epochs=args.epochs,
                                  batch_size=args.batch_size, seed=seed)
        extra = f"epochs={args.epochs}"
        fit_time = time.time() - t0
        return model, fit_time, extra
    method.fit(train_images)
    fit_time = time.time() - t0
    if args.method == "patchcore":
        extra = f"bank={method.bank_size}"
    elif args.method == "padim":
        extra = f"dims={args.padim_dims}"
    return method, fit_time, extra


def make_anomaly_fn(args, model, device):
    if args.method == "ae":
        from ae import anomaly_map_ae, gaussian_smooth
        return lambda img: gaussian_smooth(anomaly_map_ae(model, img, device), args.ae_sigma)
    if args.method == "padim":
        return lambda img: upsample(model.anomaly_map(img))
    return lambda img: upsample(model.anomaly_map(img))


def run_one(args, ratio, seed, val_images, test_images, test_masks, test_meta, device):
    from data import load_splits, sample_normal
    _, pool, _ = load_splits(args.category, val_size=args.val_size)
    train_paths = sample_normal(pool, ratio, seed)
    train_images = [load_rgb(p) for p in train_paths]

    model, fit_time, extra = fit_method(args, build_method(args, device), train_images, device, seed)
    anomaly_fn = make_anomaly_fn(args, model, device)

    if args.method == "ae" and args.ae_norm == "pixel":
        # Per-pixel standardisation of reconstruction error using validation normals.
        errs = np.stack([anomaly_fn(im) for im in val_images])
        err_mu = errs.mean(axis=0)
        err_sd = errs.std(axis=0) + 1e-6
        raw_fn = anomaly_fn
        anomaly_fn = lambda img: (raw_fn(img) - err_mu) / err_sd
        extra = f"{extra}; norm=pixel"

    val_scores, val_pixels = [], []
    for img in val_images:
        m = anomaly_fn(img)
        val_scores.append(top_fraction_mean(m))
        val_pixels.append(m.ravel())
    img_thr = float(np.quantile(val_scores, args.img_quantile))
    pix_thr = float(np.quantile(np.concatenate(val_pixels), args.pix_quantile))

    labels, scores, types = [], [], []
    pixel_scores, pixel_masks = [], []
    dice_list, iou_list = [], []
    infer_ms = []

    for img, mask, meta in zip(test_images, test_masks, test_meta):
        t0 = time.time()
        m = anomaly_fn(img)
        infer_ms.append((time.time() - t0) * 1000.0 / max(1, 1))
        s = top_fraction_mean(m)
        labels.append(meta["label"])
        scores.append(s)
        types.append(meta["defect"])
        pixel_scores.append(m.ravel())
        pixel_masks.append(mask.ravel())
        if meta["label"] == 1:
            d, j = dice_iou(m > pix_thr, mask > 0)
            dice_list.append(d)
            iou_list.append(j)

    labels = np.array(labels)
    preds = (np.array(scores) > img_thr).astype(int)
    precision, recall, f1 = prf(labels, preds)
    pixel_auroc = auroc(np.concatenate(pixel_masks), np.concatenate(pixel_scores))

    overall = dict(
        method=args.method, category=args.category, ratio=ratio, seed=seed,
        n_train=len(train_images),
        image_auroc=auroc(labels, scores), precision=precision, recall=recall, f1=f1,
        pixel_auroc=pixel_auroc,
        dice=float(np.mean(dice_list)) if dice_list else "",
        iou=float(np.mean(iou_list)) if iou_list else "",
        fit_time_s=round(fit_time, 2),
        infer_ms=round(float(np.mean(infer_ms)), 2),
        extra=f"{extra}; img_thr={img_thr:.4f}; pix_thr={pix_thr:.6f}",
    )

    per_type_rows = []
    labels = np.array(labels)
    scores = np.array(scores)
    good_idx = np.where(labels == 0)[0]
    for dt in sorted(set(types)):
        if dt == "good":
            continue
        idx = np.where(np.array(types) == dt)[0]
        # AUROC is computed over this defect type plus normal test images,
        # otherwise there would be only positives in the subset.
        eval_idx = np.concatenate([good_idx, idx])
        sub_pixels = [pixel_scores[i] for i in eval_idx]
        sub_masks = [pixel_masks[i] for i in eval_idx]
        pred_idx = np.array([i in set(idx.tolist()) for i in eval_idx])
        per_type_rows.append(dict(
            method=args.method, category=args.category, ratio=ratio, seed=seed,
            defect=dt, n_images=int(idx.size),
            image_auroc=auroc(labels[eval_idx], scores[eval_idx]),
            recall=float((scores[idx] > img_thr).mean()),
            pixel_auroc=auroc(np.concatenate(sub_masks), np.concatenate(sub_pixels)),
            dice=float(np.mean([dice_iou(pixel_scores[i] > pix_thr, pixel_masks[i] > 0)[0]
                                for i in idx])),
        ))
    return overall, per_type_rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True, choices=["ae", "padim", "patchcore"])
    ap.add_argument("--category", default="bottle")
    ap.add_argument("--ratios", type=float, nargs="+", default=[0.1, 0.25, 0.5, 1.0])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--val-size", type=int, default=30)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--ae-norm", default="pixel", choices=["none", "pixel"])
    ap.add_argument("--ae-sigma", type=float, default=4.0)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--padim-dims", type=int, default=100)
    ap.add_argument("--coreset-ratio", type=float, default=0.01)
    ap.add_argument("--max-patches", type=int, default=20000)
    ap.add_argument("--seed-padim", type=int, default=0)
    ap.add_argument("--img-quantile", type=float, default=0.99)
    ap.add_argument("--pix-quantile", type=float, default=0.999)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    device = args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu"

    val_paths, _, test_items = load_splits(args.category, val_size=args.val_size)
    val_images = [load_rgb(p) for p in val_paths]
    test_images = [load_rgb(it.path) for it in test_items]
    test_masks = [load_mask(it.mask) for it in test_items]
    test_meta = [dict(label=it.label, defect=it.defect) for it in test_items]
    print(f"category={args.category} val={len(val_images)} "
          f"test={len(test_images)} (defect={sum(m['label'] for m in test_meta)})")

    for ratio in args.ratios:
        for seed in args.seeds:
            overall, per_type = run_one(args, ratio, seed, val_images,
                                        test_images, test_masks, test_meta, device)
            append_csv(OVERALL_CSV, OVERALL_FIELDS, [overall])
            append_csv(PERTYPE_CSV, PERTYPE_FIELDS, per_type)
            print(f"[{args.method}] ratio={ratio} seed={seed} n={overall['n_train']} "
                  f"I-AUROC={overall['image_auroc']:.4f} F1={overall['f1']:.4f} "
                  f"P-AUROC={overall['pixel_auroc']:.4f} "
                  f"dice={overall['dice']} fit={overall['fit_time_s']}s")


if __name__ == "__main__":
    main()
