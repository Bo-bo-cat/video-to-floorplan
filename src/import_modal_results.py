import argparse
import glob
import os
from types import SimpleNamespace

import numpy as np

from evaluate import evaluate
from reconstruction import save


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--raw", default="results/modal_raw")
    p.add_argument("--data", default="data")
    p.add_argument("--out", default="results")
    a = p.parse_args()
    for path in sorted(glob.glob(os.path.join(a.raw, "*", "*.npz"))):
        model = os.path.basename(os.path.dirname(path)).split("_")[0]
        scene = os.path.join(a.data, os.path.splitext(os.path.basename(path))[0])
        r = np.load(path)
        images = [os.path.join(scene, "images", n) for n in r["names"]]
        timer = SimpleNamespace(seconds=float(r["seconds"]), vram_gb=float(r["vram_gb"]), gpu=str(r["gpu"]))
        args = SimpleNamespace(scene=scene, model=model, keep=0.6, out=a.out)
        save(args, images, r["depth"], r["conf"], r["K"], r["w2c"], r["colors"], timer)
        rec = os.path.join(a.out, "reconstructions", f"{model}_{len(images)}", os.path.basename(scene))
        for improve in (False, True):
            print(evaluate(scene, rec, improve, a.out))


if __name__ == "__main__":
    main()
