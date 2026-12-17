import argparse
import os
import subprocess
import sys

from evaluate import evaluate

SCRIPTS = {"da3-small": "reconstruct_da3.py", "da3-base": "reconstruct_da3.py", "vggt": "reconstruct_vggt.py",
           "colmap": "reconstruct_colmap.py"}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", default=["da3-small"])
    p.add_argument("--frames", nargs="+", type=int, default=[16, 32, 64])
    p.add_argument("--data", default="data")
    p.add_argument("--out", default="results")
    p.add_argument("--evaluate-only", action="store_true")
    a = p.parse_args()
    here = os.path.dirname(os.path.abspath(__file__))
    scenes = sorted(d for d in os.listdir(a.data) if os.path.exists(os.path.join(a.data, d, "done.txt")))
    for model in a.models:
        for n in a.frames:
            for scene in scenes:
                path = os.path.join(a.data, scene)
                cmd = [sys.executable, os.path.join(here, SCRIPTS[model]), path, "--model", model,
                       "--frames", str(n), "--out", a.out]
                if not a.evaluate_only and subprocess.run(cmd).returncode != 0:
                    print(f"failed: {model} {n} {scene}")
                    continue
                rec = os.path.join(a.out, "reconstructions", f"{model}_{n}", scene)
                if not os.path.exists(os.path.join(rec, "points.npz")):
                    continue
                for improve in (False, True):
                    print(evaluate(path, rec, improve, a.out))


if __name__ == "__main__":
    main()
