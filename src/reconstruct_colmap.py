import os
import shutil
import tempfile

import numpy as np
import pycolmap

from reconstruction import Timer, log_runtime, parse_args, pick_frames, save_outputs


def main():
    args = parse_args({"colmap": None})
    images = pick_frames(args.scene, args.frames)
    with tempfile.TemporaryDirectory() as tmp:
        image_dir = os.path.join(tmp, "images")
        os.makedirs(image_dir)
        for p in images:
            shutil.copy(p, image_dir)
        db = os.path.join(tmp, "database.db")
        with Timer() as timer:
            pycolmap.extract_features(db, image_dir, camera_mode=pycolmap.CameraMode.SINGLE)
            pycolmap.match_exhaustive(db)
            maps = pycolmap.incremental_mapping(db, image_dir, tmp)
    if not maps:
        raise SystemExit("COLMAP could not reconstruct the scene")
    rec = max(maps.values(), key=lambda r: r.num_reg_images())
    registered = sorted(rec.images.values(), key=lambda im: im.name)
    w2c = np.stack([np.vstack([im.cam_from_world().matrix(), [0, 0, 0, 1]]) for im in registered])
    points = list(rec.points3D.values())
    xyz = np.array([p.xyz for p in points])
    rgb = np.array([p.color for p in points], dtype=np.uint8)
    names = [im.name for im in registered]
    save_outputs(args, len(images), xyz, rgb, w2c, None, names)
    log_runtime(args, len(images), timer, registered=len(registered))


if __name__ == "__main__":
    main()
