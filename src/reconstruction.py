import argparse
import csv
import glob
import os
import time

import numpy as np
import torch


def parse_args(models):
    p = argparse.ArgumentParser()
    p.add_argument("scene")
    p.add_argument("--model", default=next(iter(models)), choices=list(models))
    p.add_argument("--frames", type=int, default=64)
    p.add_argument("--keep", type=float, default=0.6)
    p.add_argument("--out", default="results")
    return p.parse_args()


def pick_frames(scene, n):
    images = sorted(glob.glob(os.path.join(scene, "images", "*.png")))
    return images[::max(1, len(images) // n)][:n]


def to_4x4(w2c):
    if w2c.shape[1] == 4:
        return w2c
    bottom = np.tile([[[0, 0, 0, 1]]], (len(w2c), 1, 1))
    return np.concatenate([w2c, bottom], 1)


def backproject(depth, K, w2c, conf, keep):
    n, h, w = depth.shape
    thr = np.quantile(conf, 1 - keep)
    u, v = np.meshgrid(np.arange(w), np.arange(h))
    points, pixels = [], []
    for i in range(n):
        m = conf[i] >= thr
        z = depth[i][m]
        cam = np.stack([(u[m] - K[i, 0, 2]) / K[i, 0, 0] * z, (v[m] - K[i, 1, 2]) / K[i, 1, 1] * z, z], 1)
        points.append((cam - w2c[i, :3, 3]) @ w2c[i, :3, :3])
        pixels.append(np.stack([np.full(m.sum(), i), v[m], u[m]], 1))
    return np.concatenate(points), np.concatenate(pixels)


class Timer:
    def __enter__(self):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        self.start = time.time()
        return self

    def __exit__(self, *exc):
        torch.cuda.synchronize()
        self.seconds = time.time() - self.start
        self.vram_gb = torch.cuda.max_memory_allocated() / 1024 ** 3
        self.gpu = torch.cuda.get_device_name(0)


def save_outputs(args, frames, xyz, rgb, w2c, K, names):
    scene_id = os.path.basename(os.path.normpath(args.scene))
    out = os.path.join(args.out, "reconstructions", f"{args.model}_{frames}", scene_id)
    os.makedirs(out, exist_ok=True)
    np.savez_compressed(os.path.join(out, "points.npz"), xyz=xyz.astype(np.float32), rgb=rgb)
    np.savez_compressed(os.path.join(out, "cameras.npz"), w2c=w2c, names=names,
                        **({} if K is None else {"K": K}))


def log_runtime(args, frames, timer, **extra):
    row = dict(model=args.model, scene=os.path.basename(os.path.normpath(args.scene)), frames=frames,
               sec_total=round(timer.seconds, 2), sec_per_frame=round(timer.seconds / frames, 3),
               peak_vram_gb=round(timer.vram_gb, 2), gpu=timer.gpu, registered=extra.get("registered", frames))
    log = os.path.join(args.out, "runtime.csv")
    new = not os.path.exists(log)
    with open(log, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)
    print(row)


def save(args, images, depth, conf, K, w2c, colors, timer):
    w2c = to_4x4(w2c)
    xyz, px = backproject(depth, K, w2c, conf, args.keep)
    names = [os.path.basename(x) for x in images]
    save_outputs(args, len(images), xyz, colors[px[:, 0], px[:, 1], px[:, 2]], w2c, K, names)
    log_runtime(args, len(images), timer)
