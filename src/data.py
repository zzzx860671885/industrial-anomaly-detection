import os
import random
from dataclasses import dataclass

import numpy as np
from PIL import Image

ROOT = r"E:\ai\datasets\mvtec_anomaly_detection"
IMG_SIZE = 256
VAL_SIZE = 30

_EXTS = (".png", ".jpg", ".jpeg", ".bmp")


def _images(path):
    if not os.path.isdir(path):
        return []
    return sorted(
        os.path.join(path, f) for f in os.listdir(path) if f.lower().endswith(_EXTS)
    )


@dataclass
class Item:
    path: str
    label: int
    defect: str
    mask: str


def load_splits(category="bottle", root=ROOT, val_size=VAL_SIZE):
    """Fixed split: first val_size normal images -> validation, rest -> training pool."""
    cdir = os.path.join(root, category)
    train_good = _images(os.path.join(cdir, "train", "good"))
    if not train_good:
        raise FileNotFoundError(f"no training images under {cdir}")

    idx = list(range(len(train_good)))
    random.Random(0).shuffle(idx)
    val = [train_good[i] for i in idx[:val_size]]
    pool = [train_good[i] for i in idx[val_size:]]

    items = []
    test_root = os.path.join(cdir, "test")
    for d in sorted(os.listdir(test_root)):
        dpath = os.path.join(test_root, d)
        if not os.path.isdir(dpath):
            continue
        for f in _images(dpath):
            if d == "good":
                items.append(Item(f, 0, "good", ""))
            else:
                stem = os.path.splitext(os.path.basename(f))[0]
                mp = os.path.join(cdir, "ground_truth", d, stem + "_mask.png")
                items.append(Item(f, 1, d, mp if os.path.exists(mp) else ""))
    return val, pool, items


def sample_normal(pool, ratio, seed):
    """Sample a subset of the normal training pool. ratio=1.0 uses all images."""
    k = max(1, int(round(len(pool) * ratio)))
    return random.Random(seed).sample(pool, k)


def load_rgb(path, size=IMG_SIZE):
    img = Image.open(path).convert("RGB")
    if img.size != (size, size):
        img = img.resize((size, size), Image.BILINEAR)
    return np.asarray(img, dtype=np.float32) / 255.0


def load_mask(path, size=IMG_SIZE):
    if not path:
        return np.zeros((size, size), dtype=np.uint8)
    m = Image.open(path).convert("L")
    if m.size != (size, size):
        m = m.resize((size, size), Image.NEAREST)
    return (np.asarray(m) > 127).astype(np.uint8)
