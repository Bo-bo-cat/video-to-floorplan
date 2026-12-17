import glob
import os

import modal

VGGT_COMMIT = "a288dd0f14786c93483e45524328726ab7b1b4ce"

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.7.1", "numpy<2", "pillow", "huggingface_hub", "einops", "safetensors")
    .apt_install("git")
    .run_commands(f"pip install --no-deps git+https://github.com/facebookresearch/vggt.git@{VGGT_COMMIT}")
    .add_local_python_source("reconstruct_vggt", "reconstruction")
)
app = modal.App("video-to-floorplan-vggt", image=image)


@app.function(gpu="A10", timeout=900)
def reconstruct(jobs):
    import io
    import tempfile

    import numpy as np
    import torch
    from vggt.models.vggt import VGGT
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri

    from reconstruct_vggt import load_images
    from reconstruction import Timer

    model = VGGT.from_pretrained("facebook/VGGT-1B").eval()
    model.point_head = None
    model.track_head = None
    model.aggregator.to(torch.bfloat16)
    model.to("cuda")
    results = []
    for scene, frames, files in jobs:
        with tempfile.TemporaryDirectory() as tmp:
            paths = []
            for name, data in files:
                paths.append(os.path.join(tmp, name))
                open(paths[-1], "wb").write(data)
            images, colors = load_images(paths)
        with Timer() as timer, torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            x = images.to("cuda", torch.bfloat16)[None]
            pred = model(x)
            w2c, K = pose_encoding_to_extri_intri(pred["pose_enc"].float(), x.shape[-2:])
        buf = io.BytesIO()
        np.savez_compressed(buf, depth=pred["depth"][0, ..., 0].float().cpu().numpy(),
                            conf=pred["depth_conf"][0].float().cpu().numpy(), K=K[0].cpu().numpy(),
                            w2c=w2c[0].cpu().numpy(), colors=colors, names=[n for n, _ in files],
                            seconds=timer.seconds, vram_gb=timer.vram_gb, gpu=timer.gpu)
        results.append((scene, frames, buf.getvalue()))
        print(scene, frames, round(timer.seconds, 2), "s", round(timer.vram_gb, 2), "GB")
    return results


@app.local_entrypoint()
def main(frames: str = "32,64", data: str = "data", out: str = "results/modal_raw"):
    jobs = []
    for scene in sorted(os.listdir(data)):
        images = sorted(glob.glob(os.path.join(data, scene, "images", "*.png")))
        for n in map(int, frames.split(",")):
            chosen = images[::max(1, len(images) // n)][:n]
            jobs.append((scene, n, [(os.path.basename(p), open(p, "rb").read()) for p in chosen]))
    for scene, n, raw in reconstruct.remote(jobs):
        os.makedirs(os.path.join(out, f"vggt_{n}"), exist_ok=True)
        open(os.path.join(out, f"vggt_{n}", f"{scene}.npz"), "wb").write(raw)
        print("saved", scene, n)
