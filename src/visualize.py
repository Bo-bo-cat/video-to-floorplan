import matplotlib
import numpy as np

matplotlib.use("Agg")

MODELS = {"colmap": "COLMAP", "da3-small": "DA3-Small", "vggt": "VGGT"}


def closed(p):
    return np.vstack([p, p[:1]]) if len(p) else p


def label(method):
    name, rest = method.split("_", 1)
    frames = rest.split("+")[0]
    return f"{MODELS.get(name, name)}, {frames} кадрів" + (" + Manhattan" if "+manhattan" in method else "")


def plan_figure(path, extent, gt_walls, gt_poly, pred_walls, pred_poly, cameras, method, row):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    ok = len(pred_poly) >= 3
    fig, ax = plt.subplots(1, 3, figsize=(17, 6.4))
    ax[0].imshow(gt_walls, origin="lower", extent=extent, cmap="Greys")
    ax[0].plot(*closed(gt_poly).T, "g-", lw=2.5)
    ax[0].set_title("(a) Еталон, ARKitScenes", fontsize=12)
    ax[0].legend(handles=[Patch(color="black", label="стіни"), Line2D([], [], color="g", lw=2.5, label="план")],
                 loc="lower left", fontsize=9)
    ax[1].imshow(pred_walls, origin="lower", extent=extent, cmap="Greys")
    ax[1].plot(*closed(pred_poly).T, "r-", lw=2.5)
    ax[1].plot(cameras[:, 0], cameras[:, 1], "b.", ms=4)
    ax[1].set_title(f"(b) {label(method)}" + ("" if ok else f", зареєстровано {row['frames']}"), fontsize=12)
    ax[1].legend(handles=[Patch(color="black", label="стіни"), Line2D([], [], color="r", lw=2.5, label="план"),
                          Line2D([], [], color="b", marker=".", ls="", label="позиції камери")],
                 loc="lower left", fontsize=9)
    ax[2].plot(*closed(gt_poly).T, "g-", lw=2.5, label="еталон")
    ax[2].plot(*closed(pred_poly).T, "r--", lw=2.5, label="прогноз")
    ax[2].set_xlim(extent[:2])
    ax[2].set_ylim(extent[2:])
    ax[2].legend(loc="lower left", fontsize=9)
    ax[2].set_title(f"(c) IoU {row['iou']:.2f} · кути {row['corner_cm'] / 100:.2f} м · ATE {row['ate_cm'] / 100:.2f} м"
                    if ok else f"(c) IoU {row['iou']:.2f}", fontsize=12)
    for a in ax:
        a.set_aspect("equal")
        a.set_xlabel("x, м")
        a.grid(alpha=0.3)
    ax[0].set_ylabel("y, м")
    fig.suptitle(f"Сцена {row['scene']}", fontsize=13)
    plt.tight_layout()
    plt.savefig(path, dpi=80)
    plt.close(fig)
