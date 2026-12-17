import cv2
import numpy as np
import open3d as o3d

import plan


def clean_points(xyz, voxel=0.03, neighbours=20, std_ratio=2.0):
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(xyz)).voxel_down_sample(voxel)
    pc, _ = pc.remove_statistical_outlier(nb_neighbors=neighbours, std_ratio=std_ratio)
    return np.asarray(pc.points)


def fit_floor(xyz):
    low = xyz[xyz[:, 2] < np.percentile(xyz[:, 2], 20)]
    if len(low) < 100:
        return plan.floor_height(xyz)
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(low))
    (_, _, c, _), inliers = pc.segment_plane(distance_threshold=0.03, ransac_n=3, num_iterations=500)
    if abs(c) > 0.95 and len(inliers) > 200:
        return float(np.median(low[inliers, 2]))
    return plan.floor_height(xyz)


def dominant_angle(xy):
    best, best_score = 0.0, -1.0
    for th in np.radians(np.arange(0, 90, 0.5)):
        r = xy @ np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
        score = 0.0
        for k in (0, 1):
            h, _ = np.histogram(r[:, k], bins=np.arange(r[:, k].min(), r[:, k].max() + 0.05, 0.05))
            score += (h.astype(float) ** 2).sum()
        if score > best_score:
            best, best_score = th, score
    return best


def wall_lines(coords, lo, hi, min_gap=0.3, rel=0.2):
    bins = np.arange(lo, hi + plan.CELL, plan.CELL)
    h = np.convolve(np.histogram(coords, bins=bins)[0], np.ones(3) / 3, mode="same")
    peaks = [i for i in range(1, len(h) - 1) if h[i] >= h[i - 1] and h[i] >= h[i + 1] and h[i] > rel * h.max()]
    lines = []
    for i in sorted(peaks, key=lambda i: -h[i]):
        x = bins[i] + plan.CELL / 2
        if all(abs(x - y) >= min_gap for y in lines):
            lines.append(x)
    return sorted(lines + [lo, hi])


def manhattan_polygon(xyz, room, origin, floor, fill=0.5, band=(0.5, 1.8)):
    walls = xyz[(xyz[:, 2] > floor + band[0]) & (xyz[:, 2] < floor + band[1])]
    ys, xs = np.nonzero(room)
    if len(xs) == 0 or len(walls) < 50:
        return room, plan.outline(room)
    x0, x1 = origin[0] + xs.min() * plan.CELL, origin[0] + (xs.max() + 1) * plan.CELL
    y0, y1 = origin[1] + ys.min() * plan.CELL, origin[1] + (ys.max() + 1) * plan.CELL
    near = (walls[:, 0] > x0 - 0.2) & (walls[:, 0] < x1 + 0.2) & (walls[:, 1] > y0 - 0.2) & (walls[:, 1] < y1 + 0.2)
    gx, gy = wall_lines(walls[near, 0], x0, x1), wall_lines(walls[near, 1], y0, y1)
    ix = [int(round((x - origin[0]) / plan.CELL)) for x in gx]
    iy = [int(round((y - origin[1]) / plan.CELL)) for y in gy]
    out = np.zeros_like(room)
    for a, b in zip(ix[:-1], ix[1:]):
        for c, d in zip(iy[:-1], iy[1:]):
            if b > a and d > c and room[c:d, a:b].mean() > fill:
                out[c:d, a:b] = 1
    out = plan.largest_component(out, connectivity=4)
    contours, _ = cv2.findContours(out, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return out, np.zeros((0, 2))
    return out, max(contours, key=cv2.contourArea)[:, 0, :].astype(float)
