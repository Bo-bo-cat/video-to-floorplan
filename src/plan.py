import cv2
import numpy as np

CELL = 0.05


def floor_height(xyz):
    return np.percentile(xyz[:, 2], 2)


def grid_frame(xyz, margin=1.0):
    lo = np.percentile(xyz[:, :2], 0.5, axis=0) - margin
    hi = np.percentile(xyz[:, :2], 99.5, axis=0) + margin
    return lo, (int((hi[1] - lo[1]) / CELL) + 1, int((hi[0] - lo[0]) / CELL) + 1)


def density(xy, origin, shape):
    ij = np.floor((xy - origin) / CELL).astype(int)
    ok = (ij >= 0).all(1) & (ij[:, 0] < shape[1]) & (ij[:, 1] < shape[0])
    g = np.zeros(shape, np.uint16)
    np.add.at(g, (ij[ok, 1], ij[ok, 0]), 1)
    return g


def largest_component(mask, connectivity=8):
    n, lab, st, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=connectivity)
    if n <= 1:
        return mask.astype(np.uint8)
    return (lab == 1 + np.argmax(st[1:, cv2.CC_STAT_AREA])).astype(np.uint8)


def room_mask(xyz, origin, shape, floor=None, min_points=2):
    floor = floor_height(xyz) if floor is None else floor
    ceiling = np.percentile(xyz[:, 2], 98)
    body = xyz[(xyz[:, 2] > floor - 0.1) & (xyz[:, 2] < ceiling - 0.2)]
    occ = (density(body[:, :2], origin, shape) >= min_points).astype(np.uint8)
    occ = cv2.morphologyEx(occ, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    occ = largest_component(occ)
    contours, _ = cv2.findContours(occ, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    filled = np.zeros_like(occ)
    cv2.drawContours(filled, contours, -1, 1, -1)
    return filled


def wall_mask(xyz, origin, shape, floor=None, min_points=3):
    floor = floor_height(xyz) if floor is None else floor
    band = xyz[(xyz[:, 2] > floor + 1.0) & (xyz[:, 2] < floor + 1.6)]
    return (density(band[:, :2], origin, shape) >= min_points).astype(np.uint8)


def outline(mask, tolerance=0.15):
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return np.zeros((0, 2))
    c = max(contours, key=cv2.contourArea)
    return cv2.approxPolyDP(c, tolerance / CELL, True)[:, 0, :].astype(float)


def to_metres(poly, origin):
    return poly * CELL + origin


def to_cells(poly_m, origin):
    return (poly_m - origin) / CELL


def fill(poly, shape):
    m = np.zeros(shape, np.uint8)
    if len(poly) >= 3:
        cv2.fillPoly(m, [np.round(poly).astype(np.int32)], 1)
    return m
