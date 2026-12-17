import os

import numpy as np

from geometry import axis_angle_to_matrix


def frame_time(name):
    return float(os.path.splitext(os.path.basename(str(name)))[0].split("_")[1])


def camera_centers(scene, names):
    traj = np.loadtxt(os.path.join(scene, "lowres_wide.traj"))
    out = []
    for n in names:
        r = traj[np.abs(traj[:, 0] - frame_time(n)).argmin()]
        out.append(-axis_angle_to_matrix(r[1:4]).T @ r[4:7])
    return np.array(out)


def mesh_points(scene):
    vid = os.path.basename(os.path.normpath(scene))
    raw = open(os.path.join(scene, f"{vid}_3dod_mesh.ply"), "rb").read()
    end = raw.index(b"end_header\n") + len(b"end_header\n")
    head = raw[:end].decode(errors="ignore")
    n = int(head.split("element vertex ")[1].split()[0])
    props = [l.split()[-1] for l in head.splitlines() if l.startswith("property") and "list" not in l]
    dtype = np.dtype([(p, "<f4" if p in ("x", "y", "z") else "u1") for p in props])
    v = np.frombuffer(raw[end:end + n * dtype.itemsize], dtype=dtype)
    return np.stack([v["x"], v["y"], v["z"]], 1).astype(np.float64)
