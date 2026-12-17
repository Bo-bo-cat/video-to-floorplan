import torch
from depth_anything_3.api import DepthAnything3

from reconstruction import Timer, parse_args, pick_frames, save

MODELS = {"da3-small": "depth-anything/DA3-SMALL", "da3-base": "depth-anything/DA3-BASE"}


def main():
    args = parse_args(MODELS)
    images = pick_frames(args.scene, args.frames)
    model = DepthAnything3.from_pretrained(MODELS[args.model]).to("cuda").eval()
    with Timer() as timer, torch.no_grad():
        pred = model.inference(images)
    save(args, images, pred.depth, pred.conf, pred.intrinsics, pred.extrinsics, pred.processed_images, timer)


if __name__ == "__main__":
    main()
