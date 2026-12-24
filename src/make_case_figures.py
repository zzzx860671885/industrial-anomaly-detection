# -*- coding: utf-8 -*-
"""Rebuild experiment case figures with labels that match the actual
detection outcome (no 'false alarm' label when the sample was rejected).
"""
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import load_mask, load_rgb, load_splits
from metrics import dice_iou

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(BASE, "results", "outputs")
FIG = os.path.join(BASE, "results", "figures")
LABEL = {"ae": "卷积自编码器", "padim": "PaDiM", "patchcore": "PatchCore"}
CATEGORY = {"bottle": "瓶子", "capsule": "胶囊", "screw": "螺丝"}
DEFECT = {
    "good": "正常",
    "broken_large": "大破损",
    "broken_small": "小破损",
    "contamination": "污染",
    "crack": "裂纹",
    "faulty_imprint": "印记异常",
    "poke": "穿孔",
    "scratch": "划痕",
    "squeeze": "挤压变形",
    "manipulated_front": "正面变形",
    "scratch_head": "螺钉头划痕",
    "scratch_neck": "螺钉颈划痕",
    "thread_side": "螺纹侧面缺陷",
    "thread_top": "螺纹顶部缺陷",
}
font_path = r"C:\Windows\Fonts\msyh.ttc"
if os.path.exists(font_path):
    fm.fontManager.addfont(font_path)
    plt.rcParams["font.family"] = "Microsoft YaHei"
else:
    plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "sans-serif"]
plt.rcParams["axes.unicode_minus"] = False
os.makedirs(FIG, exist_ok=True)


def load(cat, method, ratio=1.0, seed=0):
    p = os.path.join(OUT, f"{cat}__{method}__r{ratio:g}__s{seed}.npz")
    return np.load(p, allow_pickle=True) if os.path.exists(p) else None


def pick(d, masks):
    s, lab = d["scores"], d["labels"]
    thr, pix = float(d["img_thr"]), float(d["pix_thr"])
    maps = d["maps"].astype(np.float32)
    det = s > thr
    area = masks.reshape(len(masks), -1).mean(axis=1)
    dice = np.array([dice_iou(m > pix, g > 0)[0] for m, g in zip(maps, masks)])
    defect = np.where(lab == 1)[0]
    good = np.where(lab == 0)[0]
    ok = [i for i in defect if det[i]]
    missed = [i for i in defect if not det[i]]
    fa = [i for i in good if det[i]]
    idx = {
        "correct": max(ok, key=lambda i: dice[i]),
        "miss": min(missed, key=lambda i: s[i]) if missed else min(defect, key=lambda i: s[i]),
        "fa": max(fa, key=lambda i: s[i]) if fa else max(good, key=lambda i: s[i]),
        "small": min(defect, key=lambda i: area[i]),
    }
    titles = {
        "correct": "正确检出",
        "miss": "漏检（最低分）" if missed else "最低分缺陷（无漏检）",
        "fa": "误报（正常图超过阈值）" if fa else "最高分正常图（正确拒绝）",
        "small": "最小面积缺陷",
    }
    return idx, titles, thr, pix


def panels(axs, img, mask, heat, pred, title):
    axs[0].imshow(img)
    axs[0].set_ylabel(title, fontsize=8)
    axs[1].imshow(mask, cmap="gray")
    h = heat - heat.min()
    h = h / (h.max() + 1e-8)
    axs[2].imshow(h, cmap="jet")
    axs[3].imshow(pred, cmap="gray")
    for a in axs:
        a.set_xticks([])
        a.set_yticks([])


for cat in ("bottle", "capsule", "screw"):
    _, _, items = load_splits(cat)
    images = [load_rgb(it.path) for it in items]
    masks = np.stack([load_mask(it.mask) for it in items])
    defects = [it.defect for it in items]

    d = load(cat, "patchcore")
    idx, titles, thr, pix = pick(d, masks)

    fig, axs = plt.subplots(4, 4, figsize=(11, 10.5))
    for r, key in enumerate(["correct", "miss", "fa", "small"]):
        i = idx[key]
        m = d["maps"][i].astype(np.float32)
        defect_name = DEFECT.get(defects[i], defects[i])
        title = f"{titles[key]}\n{defect_name}"
        panels(axs[r], images[i], masks[i], m, m > pix, title)
    for c, name in enumerate(["原始图像", "真实缺陷掩码", "异常热力图", "预测区域"]):
        axs[0, c].set_title(name, fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, f"cases_{cat}.png"), dpi=150)
    plt.close(fig)
    print(cat, "thr", round(thr, 2), "pix", round(pix, 2), titles)

    i = idx["miss"]
    fig, axs = plt.subplots(1, 5, figsize=(15, 3.4))
    axs[0].imshow(images[i])
    axs[0].set_title("原始图像", fontsize=9)
    axs[1].imshow(masks[i], cmap="gray")
    axs[1].set_title("真实缺陷掩码", fontsize=9)
    for k, meth in enumerate(["ae", "padim", "patchcore"]):
        dm = load(cat, meth)
        h = dm["maps"][i].astype(np.float32)
        h = (h - h.min()) / (h.max() + 1e-8)
        axs[2 + k].imshow(h, cmap="jet")
        axs[2 + k].set_title(LABEL[meth], fontsize=9)
    for a in axs:
        a.set_xticks([])
        a.set_yticks([])
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, f"methods_{cat}.png"), dpi=150)
    plt.close(fig)
