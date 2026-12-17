import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import torch
from PIL import Image
from vggt.models.vggt import VGGT
from vggt.utils.pose_enc import pose_encoding_to_extri_intri

from reconstruction import Timer, parse_args, pick_frames, save

MODELS = {"vggt": "facebook/VGGT-1B"}


def load_images(paths, max_side=518, patch=14):
    w, h = Image.open(paths[0]).size
    scale = max_side / max(w, h)
    size = (round(w * scale / patch) * patch, round(h * scale / patch) * patch)
    arr = np.stack([np.asarray(Image.open(p).convert("RGB").resize(size, Image.BICUBIC)) for p in paths])
    return torch.from_numpy(arr).permute(0, 3, 1, 2).float().div(255), arr


def main():
    args = parse_args(MODELS)
    paths = pick_frames(args.scene, args.frames)
    images, colors = load_images(paths)
    model = VGGT.from_pretrained(MODELS[args.model]).eval()
    model.point_head = None
    model.track_head = None
    model.aggregator.to(torch.bfloat16)
    model.to("cuda")
    with Timer() as timer, torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        x = images.to("cuda", torch.bfloat16)[None]
        pred = model(x)
        w2c, K = pose_encoding_to_extri_intri(pred["pose_enc"].float(), x.shape[-2:])
    depth = pred["depth"][0, ..., 0].float().cpu().numpy()
    conf = pred["depth_conf"][0].float().cpu().numpy()
    save(args, paths, depth, conf, K[0].cpu().numpy(), w2c[0].cpu().numpy(), colors, timer)


if __name__ == "__main__":
    main()
