import argparse
import os

import matplotlib
import pandas as pd

matplotlib.use("Agg")

COLORS = {"colmap": "#257de0", "da3-small": "#f47230", "vggt": "#00b894"}
MARKERS = {"colmap": "s", "da3-small": "o", "vggt": "D"}
NAMES = {"colmap": "COLMAP", "da3-small": "DA3-Small", "vggt": "VGGT"}


def summary(out):
    b = pd.read_csv(os.path.join(out, "benchmark.csv"))
    r = pd.read_csv(os.path.join(out, "runtime.csv"))
    b["model"] = b.method.str.split("_").str[0]
    b["frames"] = b.method.str.split("_").str[1].str.split("+").str[0].astype(int)
    b["improved"] = b.method.str.contains(r"\+manhattan")
    quality = b.groupby(["model", "frames", "improved"])[
        ["ate_cm", "iou", "corner_cm", "wall_precision", "wall_recall", "corners_pred"]].mean()
    cost = r.groupby(["model", "frames"]).agg(sec_per_frame=("sec_per_frame", "mean"),
                                              peak_vram_gb=("peak_vram_gb", "mean"),
                                              registered=("registered", "mean"), gpu=("gpu", "first"))
    table = quality.reset_index().merge(cost.reset_index(), on=["model", "frames"]).round(3)
    table.to_csv(os.path.join(out, "summary.csv"), index=False)
    return table


def chart(table, path):
    import matplotlib.pyplot as plt

    base = table[~table.improved]
    panels = [("iou", "Plan IoU (higher is better)"), ("ate_cm", "Camera path error, cm (lower is better)"),
              ("peak_vram_gb", "GPU memory, GB")]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    for ax, (col, title) in zip(axes, panels):
        for model, g in base.groupby("model"):
            if col == "peak_vram_gb" and model == "colmap":
                continue
            g = g.sort_values("frames")
            ax.plot(g.frames, g[col], color=COLORS[model], marker=MARKERS[model], lw=2, ms=8, label=NAMES[model])
        if col == "ate_cm":
            ax.text(34, 1.5, "COLMAP: only 3-13 frames used", color="#555555", fontsize=8)
        if col == "peak_vram_gb":
            ax.axhline(5.6, color="#999999", lw=1, ls="--")
            ax.text(16, 5.75, "6 GB GPU limit", color="#555555", fontsize=8)
        ax.set_title(title, fontsize=11)
        ax.set_xticks([16, 32, 64])
        ax.set_xlim(12, 68)
        ax.set_xlabel("frames per apartment")
        ax.grid(alpha=0.25)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False)
    plt.tight_layout(rect=(0, 0, 1, 0.92))
    plt.savefig(path, dpi=110)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="results")
    a = p.parse_args()
    table = summary(a.out)
    chart(table, os.path.join(a.out, "quality_vs_compute.png"))
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
