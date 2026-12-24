import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ae import ConvAE, anomaly_map_ae, train_autoencoder
from data import load_mask, load_rgb, load_splits, sample_normal
from metrics import auroc, dice_iou, prf, top_fraction_mean

device = "cuda" if torch.cuda.is_available() else "cpu"
val_paths, pool, items = load_splits("bottle")
val_images = [load_rgb(p) for p in val_paths]
test_images = [load_rgb(it.path) for it in items]
test_masks = [load_mask(it.mask) for it in items]
labels = np.array([it.label for it in items])

train_paths = sample_normal(pool, 1.0, 0)
train_images = [load_rgb(p) for p in train_paths]
ckpt = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_ae_probe.pth")
if os.path.exists(ckpt):
    model = ConvAE().to(device)
    model.load_state_dict(torch.load(ckpt))
    model.eval()
else:
    model = train_autoencoder(train_images, device, epochs=30, batch_size=8, seed=0)
    torch.save(model.state_dict(), ckpt)


def smooth(m, sigma):
    t = torch.from_numpy(m)[None, None]
    k = int(4 * sigma) | 1
    coords = torch.arange(k, dtype=torch.float32) - k // 2
    w = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    w = (w / w.sum()).view(1, 1, 1, -1)
    t = F.pad(t, (k // 2, k // 2, 0, 0), mode="reflect")
    t = F.conv2d(t, w)
    t = F.pad(t, (0, 0, k // 2, k // 2), mode="reflect")
    t = F.conv2d(t, w.transpose(2, 3))
    return t[0, 0].numpy()


raw = lambda im: anomaly_map_ae(model, im, device)
base = lambda im: smooth(raw(im), 4)


def evaluate(score_fn, name, mode):
    if mode == "pixnorm" or mode == "pixnorm_floor":
        val_maps = [base(im) for im in val_images]
        mu = np.stack(val_maps).mean(0)
        sd = np.stack(val_maps).std(0) + 1e-6
        if mode == "pixnorm_floor":
            sd = np.maximum(sd, np.median(sd))
        fn = lambda im: (base(im) - mu) / sd
    elif mode == "perimg":
        fn = lambda im: (lambda m: (m - m.mean()) / (m.std() + 1e-6))(base(im))
    else:
        fn = base
    val_maps = [fn(im) for im in val_images]
    img_thr = float(np.quantile([top_fraction_mean(m) for m in val_maps], 0.99))
    pix_thr = float(np.quantile(np.concatenate([m.ravel() for m in val_maps]), 0.999))

    scores, pix_scores, pix_masks, dice = [], [], [], []
    for img, mask in zip(test_images, test_masks):
        m = fn(img)
        scores.append(top_fraction_mean(m))
        pix_scores.append(m.ravel())
        pix_masks.append(mask.ravel())
        if mask.any():
            dice.append(dice_iou(m > pix_thr, mask > 0)[0])
    p, r, f1 = prf(labels, np.array(scores) > img_thr)
    print(f"{name:24s} I-AUROC={auroc(labels, scores):.4f} F1={f1:.4f} "
          f"P-AUROC={auroc(np.concatenate(pix_masks), np.concatenate(pix_scores)):.4f} "
          f"Dice={np.mean(dice):.4f}")


evaluate(base, "smooth4", "none")
evaluate(base, "smooth4+pixnorm_floor", "pixnorm_floor")
evaluate(base, "smooth4+perimg", "perimg")
