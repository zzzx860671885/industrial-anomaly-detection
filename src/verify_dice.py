"""Verify whether the pixel threshold shift explains the Dice trend.

For PaDiM on bottle, recompute the validation-based pixel threshold and measure
the average predicted-area fraction on defect test images at several ratios.
"""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import load_mask, load_rgb, load_splits, sample_normal
from features import ResNetFeatureExtractor
from metrics import dice_iou
from padim import PaDiM
from run_experiment import upsample

device = "cuda" if torch.cuda.is_available() else "cpu"
val_paths, pool, items = load_splits("bottle")
val_images = [load_rgb(p) for p in val_paths]
test = [(load_rgb(it.path), load_mask(it.mask), it.label) for it in items]

ex = ResNetFeatureExtractor(device)

print("ratio  n_train  pix_thr   val_area%  test_area%  dice")
for ratio in [0.02, 0.1, 1.0]:
    for seed in [0]:
        paths = sample_normal(pool, ratio, seed)
        images = [load_rgb(p) for p in paths]
        model = PaDiM(ex, n_features=100, seed=0)
        model.fit(images)

        val_maps = [upsample(model.anomaly_map(im)) for im in val_images]
        pix_thr = float(np.quantile(np.concatenate([m.ravel() for m in val_maps]), 0.999))
        val_area = np.mean([(m > pix_thr).mean() for m in val_maps]) * 100

        areas, dices = [], []
        for img, mask, label in test:
            if label != 1:
                continue
            m = upsample(model.anomaly_map(img))
            areas.append((m > pix_thr).mean())
            dices.append(dice_iou(m > pix_thr, mask > 0)[0])
        print(f"{ratio:<6.2f} {len(images):<8d} {pix_thr:<9.4f} {val_area:<9.3f} "
              f"{np.mean(areas)*100:<10.3f} {np.mean(dices):.4f}")
