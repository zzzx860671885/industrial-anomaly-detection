import csv
import os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(BASE, "results")
FIG = os.path.join(RES, "figures")
os.makedirs(FIG, exist_ok=True)

METHOD_LABEL = {"ae": "Conv-AE", "padim": "PaDiM", "patchcore": "PatchCore"}
COLORS = {"ae": "#c0392b", "padim": "#2980b9", "patchcore": "#27ae60"}
METRICS = ["image_auroc", "precision", "recall", "f1", "pixel_auroc", "dice", "iou"]


def load(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def group(rows, key_ratio="ratio"):
    buckets = defaultdict(lambda: defaultdict(list))
    for r in rows:
        key = (r["method"], float(r["ratio"]))
        for m in METRICS:
            if r[m] not in ("", None):
                buckets[key][m].append(float(r[m]))
        buckets[key]["infer_ms"].append(float(r["infer_ms"]))
    return buckets


def summarize(buckets):
    out = {}
    for key, d in buckets.items():
        out[key] = {m: (float(np.mean(v)), float(np.std(v))) for m, v in d.items() if v}
    return out


def fmt(pair):
    if pair is None:
        return "-"
    m, s = pair
    return f"{m:.4f}±{s:.4f}"


def markdown_tables(summary, methods=("ae", "padim", "patchcore")):
    ratios = sorted({k[1] for k in summary})
    lines = []
    for metric in ["image_auroc", "pixel_auroc", "dice", "f1"]:
        lines.append(f"\n#### {metric}\n")
        head = "| method | " + " | ".join(f"{r:.0%}" for r in ratios) + " |"
        sep = "|---|" + "---|" * len(ratios)
        lines += [head, sep]
        for m in methods:
            cells = [fmt(summary.get((m, r), {}).get(metric)) for r in ratios]
            lines.append(f"| {METHOD_LABEL[m]} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def plot_metric(summary, metric, ylabel, fname):
    plt.figure(figsize=(6.4, 4.2))
    for m in ("ae", "padim", "patchcore"):
        ratios = sorted([k[1] for k in summary if k[0] == m])
        xs = [r * 100 for r in ratios]
        ys = [summary[(m, r)][metric][0] for r in ratios]
        es = [summary[(m, r)][metric][1] for r in ratios]
        plt.errorbar(xs, ys, yerr=es, marker="o", capsize=3, label=METHOD_LABEL[m],
                     color=COLORS[m])
    plt.xlabel("Normal training images used (%)")
    plt.ylabel(ylabel)
    plt.xticks([2, 5, 10, 25, 50, 100])
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(FIG, fname), dpi=200)
    plt.close()


def main():
    rows = load(os.path.join(RES, "results.csv"))
    summary = summarize(group(rows))
    text = markdown_tables(summary)
    print(text)
    with open(os.path.join(RES, "table_summary.md"), "w", encoding="utf-8") as f:
        f.write(text)

    plot_metric(summary, "image_auroc", "Image-level AUROC", "image_auroc.png")
    plot_metric(summary, "pixel_auroc", "Pixel-level AUROC", "pixel_auroc.png")
    plot_metric(summary, "dice", "Dice", "dice.png")
    plot_metric(summary, "f1", "F1-score", "f1.png")

    pt = load(os.path.join(RES, "per_type.csv"))
    lines = ["\n#### per defect type (mean over seeds)\n"]
    for ratio in [0.02, 0.1, 1.0]:
        lines.append(f"\nratio={ratio:.0%}\n")
        lines.append("| method | defect | n | image_auroc | recall | pixel_auroc | dice |")
        lines.append("|---|---|---|---|---|---|---|")
        for m in ("ae", "padim", "patchcore"):
            for dt in ("broken_large", "broken_small", "contamination"):
                sel = [r for r in pt if r["method"] == m
                       and abs(float(r["ratio"]) - ratio) < 1e-9 and r["defect"] == dt]
                if not sel:
                    continue
                def mu(k):
                    return np.mean([float(r[k]) for r in sel])
                lines.append(
                    f"| {METHOD_LABEL[m]} | {dt} | {sel[0]['n_images']} | "
                    f"{mu('image_auroc'):.4f} | {mu('recall'):.4f} | "
                    f"{mu('pixel_auroc'):.4f} | {mu('dice'):.4f} |")
    text2 = "\n".join(lines)
    print(text2)
    with open(os.path.join(RES, "table_per_type.md"), "w", encoding="utf-8") as f:
        f.write(text2)

    eff = ["\n#### efficiency at ratio=100%\n",
           "| method | fit_time_s | infer_ms_per_image | extra |", "|---|---|---|---|"]
    for m in ("ae", "padim", "patchcore"):
        sel = [r for r in rows if r["method"] == m and abs(float(r["ratio"]) - 1.0) < 1e-9]
        eff.append(f"| {METHOD_LABEL[m]} | "
                   f"{np.mean([float(r['fit_time_s']) for r in sel]):.2f} | "
                   f"{np.mean([float(r['infer_ms']) for r in sel]):.2f} | "
                   f"{sel[0]['extra'].split(';')[0]} |")
    text3 = "\n".join(eff)
    print(text3)
    with open(os.path.join(RES, "table_efficiency.md"), "w", encoding="utf-8") as f:
        f.write(text3)


if __name__ == "__main__":
    main()
