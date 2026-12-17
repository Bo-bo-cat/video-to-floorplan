import cv2
import numpy as np

from plan import CELL


def trajectory_error(pred, gt):
    return float(np.sqrt(((pred - gt) ** 2).sum(1).mean()))


def iou(a, b):
    union = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / union) if union else 0.0


def corner_distance(gt, pred):
    if len(gt) == 0 or len(pred) == 0:
        return float("nan")
    d = np.linalg.norm(gt[:, None] - pred[None], axis=2)
    return float((d.min(1).mean() + d.min(0).mean()) / 2)


def wall_precision_recall(gt, pred, tolerance=0.15):
    r = max(1, int(round(tolerance / CELL)))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    precision = (pred & cv2.dilate(gt, k)).sum() / max(1, pred.sum())
    recall = (gt & cv2.dilate(pred, k)).sum() / max(1, gt.sum())
    return float(precision), float(recall)
