import argparse
import csv
import io
import json
import os
import urllib.error
import zipfile

import numpy as np
from PIL import Image

from geometry import axis_angle_to_matrix
from remote_zip import RemoteFile, fetch

BASE = "https://docs-assets.developer.apple.com/ml-research/datasets/arkitscenes/v1/raw"
SCENES = ["41069021", "41254435", "45261632", "45261121", "42899696", "47331061"]
FURNITURE = {"sofa", "bed", "table", "chair", "cabinet", "tv_monitor", "refrigerator", "stove"}
ROTATE = {90: Image.ROTATE_270, 180: Image.ROTATE_180, 270: Image.ROTATE_90}


def frame_time(name):
    return float(os.path.basename(name)[:-4].split("_")[1])


def load_trajectory(data):
    return np.loadtxt(io.StringIO(data.decode()))


def motion_scores(traj):
    R = np.stack([axis_angle_to_matrix(r) for r in traj[:, 1:4]])
    a, b = np.r_[[0] * 3, np.arange(len(traj) - 3)], np.r_[np.arange(3, len(traj)), [len(traj) - 1] * 3]
    dt = np.maximum(traj[b, 0] - traj[a, 0], 1e-6)
    cos = (np.einsum("nij,nij->n", R[a], R[b]) - 1) / 2
    angular = np.arccos(np.clip(cos, -1, 1)) / dt
    linear = np.linalg.norm(traj[b, 4:7] - traj[a, 4:7], axis=1) / dt
    return angular + linear / 2


def upright_rotation(traj):
    votes = {0: 0, 90: 0, 180: 0, 270: 0}
    for r in traj[::max(1, len(traj) // 500)]:
        up = axis_angle_to_matrix(r[1:4])[:2, 2]
        if abs(up[1]) >= abs(up[0]):
            votes[0 if up[1] < 0 else 180] += 1
        else:
            votes[90 if up[0] < 0 else 270] += 1
    return max(votes, key=votes.get)


def rotate_intrinsics(line, rot):
    w, h, fx, fy, cx, cy = map(float, line.split())
    if rot == 90:
        w, h, fx, fy, cx, cy = h, w, fy, fx, h - cy, cx
    elif rot == 270:
        w, h, fx, fy, cx, cy = h, w, fy, fx, cy, w - cx
    elif rot == 180:
        cx, cy = w - cx, h - cy
    return f"{int(w)} {int(h)} {fx} {fy} {cx} {cy}\n"


def find_split(video_id):
    for split in ("Training", "Validation"):
        try:
            fetch(f"{BASE}/{split}/{video_id}/lowres_wide.traj", "HEAD")
            return split
        except urllib.error.HTTPError:
            pass
    raise SystemExit(f"Scene {video_id} not found")


def pick_more_scenes(ids, count):
    meta = csv.DictReader(io.StringIO(fetch(f"{BASE}/metadata.csv")[1].decode()))
    rows = sorted((r for r in meta if r["is_in_threedod"] == "True" and r["sky_direction"] != "NA"),
                  key=lambda r: (r["fold"] != "Validation", r["video_id"]))
    ids = list(ids)
    visits = {r["visit_id"] for r in rows if r["video_id"] in ids}
    for r in rows:
        if len(ids) >= count:
            break
        if r["video_id"] in ids or r["visit_id"] in visits:
            continue
        url = f"{BASE}/{r['fold']}/{r['video_id']}/{r['video_id']}_3dod_annotation.json"
        try:
            labels = {o.get("label") for o in json.loads(fetch(url)[1]).get("data", [])}
        except Exception:
            continue
        if len(labels & FURNITURE) >= 3:
            ids.append(r["video_id"])
            visits.add(r["visit_id"])
    return ids


def select_frames(frames, traj, n):
    scores = motion_scores(traj)
    times = np.array([frame_time(f) for f in frames])
    j = np.clip(np.searchsorted(traj[:, 0], times), 1, len(traj) - 1)
    nearest = np.where(np.abs(traj[j - 1, 0] - times) <= np.abs(traj[j, 0] - times), j - 1, j)
    ok = np.abs(traj[nearest, 0] - times) <= 0.05
    candidates = [(f, scores[i]) for f, i, k in zip(frames, nearest, ok) if k]
    if len(candidates) < n:
        raise SystemExit(f"Only {len(candidates)} frames have camera poses")
    m = len(candidates)
    return [min(candidates[k * m // n:(k + 1) * m // n], key=lambda c: c[1])[0] for k in range(n)]


def download_scene(video_id, n, out_dir):
    root = f"{BASE}/{find_split(video_id)}/{video_id}"
    out = os.path.join(out_dir, video_id)
    os.makedirs(os.path.join(out, "images"), exist_ok=True)
    os.makedirs(os.path.join(out, "intrinsics"), exist_ok=True)

    traj_bytes = fetch(f"{root}/lowres_wide.traj")[1]
    open(os.path.join(out, "lowres_wide.traj"), "wb").write(traj_bytes)
    traj = load_trajectory(traj_bytes)
    rot = upright_rotation(traj)

    frames_zip = zipfile.ZipFile(RemoteFile(f"{root}/vga_wide.zip"))
    frames = sorted((f for f in frames_zip.namelist() if f.endswith(".png")), key=frame_time)
    chosen = select_frames(frames, traj, n)
    for name in chosen:
        img = Image.open(io.BytesIO(frames_zip.read(name)))
        (img.transpose(ROTATE[rot]) if rot else img).save(os.path.join(out, "images", os.path.basename(name)))

    intr_zip = zipfile.ZipFile(RemoteFile(f"{root}/vga_wide_intrinsics.zip"))
    intr = {os.path.basename(f)[:-7]: f for f in intr_zip.namelist() if f.endswith(".pincam")}
    for name in chosen:
        key = os.path.basename(name)[:-4]
        if key in intr:
            line = intr_zip.read(intr[key]).decode()
            open(os.path.join(out, "intrinsics", key + ".pincam"), "w").write(rotate_intrinsics(line, rot))

    open(os.path.join(out, "rotation.txt"), "w").write(f"{rot}\n")
    mesh = fetch(f"{root}/{video_id}_3dod_mesh.ply")[1]
    open(os.path.join(out, f"{video_id}_3dod_mesh.ply"), "wb").write(mesh)
    open(os.path.join(out, "done.txt"), "w").write("ok\n")
    return len(frames), rot


def main():
    p = argparse.ArgumentParser()
    p.add_argument("video_ids", nargs="*")
    p.add_argument("--frames", type=int, default=64)
    p.add_argument("--count", type=int, default=0)
    p.add_argument("--out", default="data")
    a = p.parse_args()
    ids = a.video_ids or SCENES
    if a.count > len(ids):
        ids = pick_more_scenes(ids, a.count)
    for i, vid in enumerate(ids, 1):
        if os.path.exists(os.path.join(a.out, vid, "done.txt")):
            print(f"[{i}/{len(ids)}] {vid}: already downloaded")
            continue
        total, rot = download_scene(vid, a.frames, a.out)
        print(f"[{i}/{len(ids)}] {vid}: {a.frames} of {total} frames, rotated {rot}°")


if __name__ == "__main__":
    main()
