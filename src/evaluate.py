import argparse
import csv
import json
import os

import numpy as np

import ground_truth
import manhattan
import metrics
import plan
from geometry import apply_sim3, camera_centers, rotate_xy, rotation_2d, umeyama
from visualize import plan_figure


def gt_plan(scene):
    G = ground_truth.mesh_points(scene)
    floor = plan.floor_height(G)
    walls = G[(G[:, 2] > floor + 1.0) & (G[:, 2] < floor + 1.6)]
    angle = manhattan.dominant_angle(walls[:, :2])
    G = rotate_xy(G, angle)
    origin, shape = plan.grid_frame(G)
    _, poly = manhattan.manhattan_polygon(G, plan.room_mask(G, origin, shape), origin, floor)
    return angle, origin, shape, poly, plan.wall_mask(G, origin, shape)


def baseline_plan(xyz, angle, origin, shape):
    X = rotate_xy(xyz, angle)
    return plan.outline(plan.room_mask(X, origin, shape)), plan.wall_mask(X, origin, shape)


def improved_plan(xyz, angle, origin, shape, fill=0.3):
    X = manhattan.clean_points(xyz)
    floor = manhattan.fit_floor(X)
    walls = X[(X[:, 2] > floor + 1.0) & (X[:, 2] < floor + 1.6)]
    own = manhattan.dominant_angle(walls[:, :2]) if len(walls) > 100 else angle
    Xo = rotate_xy(X, own)
    o2, s2 = plan.grid_frame(Xo)
    _, poly = manhattan.manhattan_polygon(Xo, plan.room_mask(Xo, o2, s2, floor), o2, floor, fill=fill)
    world = plan.to_metres(poly, o2) @ rotation_2d(own).T
    poly = plan.to_cells(world @ rotation_2d(-angle).T, origin)
    return poly, plan.wall_mask(rotate_xy(X, angle), origin, shape, floor, min_points=1)


def evaluate(scene, reconstruction, improve=False, out="results", draw=True):
    scene_id = os.path.basename(os.path.normpath(scene))
    method = os.path.basename(os.path.dirname(os.path.normpath(reconstruction))) + ("+manhattan" if improve else "")
    P = np.load(os.path.join(reconstruction, "points.npz"))
    C = np.load(os.path.join(reconstruction, "cameras.npz"))

    gt_cams = ground_truth.camera_centers(scene, C["names"])
    sim3 = umeyama(camera_centers(C["w2c"]), gt_cams)
    cams = apply_sim3(camera_centers(C["w2c"]), *sim3)
    xyz = apply_sim3(P["xyz"].astype(np.float64), *sim3)

    angle, origin, shape, gt_poly, gt_walls = gt_plan(scene)
    pred_poly, pred_walls = (improved_plan if improve else baseline_plan)(xyz, angle, origin, shape)
    gt_m, pred_m = plan.to_metres(gt_poly, origin), plan.to_metres(pred_poly, origin)

    precision, recall = metrics.wall_precision_recall(gt_walls, pred_walls)
    row = dict(method=method, scene=scene_id, frames=len(C["names"]),
               ate_cm=round(metrics.trajectory_error(cams, gt_cams) * 100, 1),
               iou=round(metrics.iou(plan.fill(gt_poly, shape), plan.fill(pred_poly, shape)), 3),
               corner_cm=round(metrics.corner_distance(gt_m, pred_m) * 100, 1),
               wall_precision=round(precision, 3), wall_recall=round(recall, 3),
               corners_gt=len(gt_poly), corners_pred=len(pred_poly))

    os.makedirs(os.path.join(out, "plans", method), exist_ok=True)
    name = os.path.join(out, "plans", method, scene_id)
    with open(name + ".json", "w") as f:
        json.dump(dict(scene=scene_id, method=method, units="metres", room_polygon=pred_m.round(3).tolist(),
                       gt_room_polygon=gt_m.round(3).tolist(), metrics=row), f, indent=1)
    if draw:
        extent = [origin[0], origin[0] + shape[1] * plan.CELL, origin[1], origin[1] + shape[0] * plan.CELL]
        plan_figure(name + ".png", extent, gt_walls, gt_m, pred_walls, pred_m,
                    cams[:, :2] @ rotation_2d(angle), method, row)

    log = os.path.join(out, "benchmark.csv")
    new = not os.path.exists(log)
    with open(log, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)
    return row


def main():
    p = argparse.ArgumentParser()
    p.add_argument("scene")
    p.add_argument("reconstruction")
    p.add_argument("--improve", action="store_true")
    p.add_argument("--out", default="results")
    a = p.parse_args()
    print(evaluate(a.scene, a.reconstruction, a.improve, a.out))


if __name__ == "__main__":
    main()
