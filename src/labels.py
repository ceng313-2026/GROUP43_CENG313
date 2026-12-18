"""Pixel labels for training a trace-segmentation model, with no hand annotation.

Every scanned/photographed training image is a print of the record's own clean page (type 0001),
and the clean page is drawn from the ground-truth signals at known template positions
(src/layout.py). So:

1. register the image onto its own clean page (src/rectify.py with that page as the template;
   more accurate than the shared median template, because the record's own traces match too);
2. draw the ground-truth trace of every lead at its template position.

The label has one channel per paper row (rows 1-3: four 2.5 s leads each, row 4: the 10 s lead-II
strip). A large QRS can reach into the neighbouring row; with one channel per row the model can
still say which row a stroke belongs to.
(Idea adapted from: one output channel per printed row is also used by the public hengck23
pipeline, https://www.kaggle.com/code/hengck23/demo-submission; the code here is our own.)
"""
import cv2
import numpy as np
import pandas as pd

from .layout import ROWS, lead_positions
from .rectify import PAGE_H, PAGE_W, LayoutTemplate, rectify

N_ROWS = 4


def lead_segments(gt: pd.DataFrame, fs: int):
    """[(row, col, signal_mV)] for the 12 short cells and the rhythm strip, as drawn on the page."""
    out = []
    for row, leads in enumerate(ROWS):
        for col, lead in enumerate(leads):
            v = gt[lead].to_numpy(float)
            f = np.flatnonzero(np.isfinite(v))
            if lead == "II":                       # short II cell = first 2.5 s of the II column
                f = f[: int(np.floor(fs * 2.5))]
            out.append((row, col, v[f]))
    out.append((3, 0, gt["II"].to_numpy(float)))   # 10 s strip
    return out


def render_label(gt: pd.DataFrame, fs: int, thickness: int = 3, shape=(PAGE_H, PAGE_W)) -> np.ndarray:
    """uint8 mask (N_ROWS, H, W): 1 on the ground-truth trace of each row, drawn as a polyline."""
    lab = np.zeros((N_ROWS,) + tuple(shape), np.uint8)
    for row, col, sig in lead_segments(gt, fs):
        if len(sig) < 2:
            continue
        x, y = lead_positions(sig, fs, row, col)
        pts = np.round(np.stack([x, y], 1) * 4).astype(np.int32)     # 2 fractional bits, sub-pixel drawing
        cv2.polylines(lab[row], [pts], False, 1, thickness, cv2.LINE_8, shift=2)
    return lab


def lead_points(gt: pd.DataFrame, fs: int):
    """[(row, x, y)] page coordinates (px) of every ground-truth sample, one entry per drawn segment."""
    out = []
    for row, col, sig in lead_segments(gt, fs):
        if len(sig) >= 2:
            x, y = lead_positions(sig, fs, row, col)
            out.append((row, x, y))
    return out


def render_sparse(points, shape, M=None) -> np.ndarray:
    """float32 (N_ROWS, H, W) 'column' label: in every pixel column a segment covers, the signal's
    y at that column (linear between samples), split over the two nearest pixel rows by its
    fractional part (weights 1-f and f). Unlike a drawn line, this keeps the signal's value per
    column also on steep QRS flanks and at peak tips; the per-column weighted mean of the label
    gives the signal back exactly.
    M: optional 2x3 affine map from page to output coordinates (training crops and jitter): the
    points are mapped first, so the label stays exact under the augmentation.
    (Idea adapted from: the 2nd place solution of the competition (T. Someya) uses a sparse mask of
    at most 2 pixels per column with sub-pixel weights; the code here is our own.)"""
    H, W = shape
    lab = np.zeros((N_ROWS, H, W), np.float32)
    for row, x, y in points:
        if M is not None:
            x, y = M[0, 0] * x + M[0, 1] * y + M[0, 2], M[1, 0] * x + M[1, 1] * y + M[1, 2]
        c = np.arange(max(0, int(np.ceil(x[0]))), min(W - 1, int(np.floor(x[-1]))) + 1)
        if len(c) == 0:
            continue
        yc = np.interp(c, x, y)
        i = np.floor(yc).astype(int)
        f = (yc - i).astype(np.float32)
        ok = (i >= 0) & (i < H - 1)
        np.add.at(lab[row], (i[ok], c[ok]), 1 - f[ok])
        np.add.at(lab[row], (i[ok] + 1, c[ok]), f[ok])
    return np.minimum(lab, 1.0)


def make_training_pair(img_bgr: np.ndarray, own_clean_page_bgr: np.ndarray, gt: pd.DataFrame, fs: int):
    """(rectified page, label, info). The page is in the template frame, so the label applies to it."""
    page, info = rectify(img_bgr, LayoutTemplate(own_clean_page_bgr))
    return page, render_label(gt, fs), info


def label_agreement(page_bgr: np.ndarray, label_1px: np.ndarray, grid_lines: np.ndarray, tol: int = 2) -> float:
    """Share of the (1 px wide) label pixels that lie on dark ink of the page, +-tol px vertically.
    Used to choose between two rectifications and to drop images whose labels do not fit."""
    from .template_reader import ink_mask
    ink = ink_mask(page_bgr, grid_lines).astype(np.uint8)
    ink = cv2.dilate(ink, np.ones((2 * tol + 1, 1), np.uint8)) > 0
    m = label_1px.any(0)
    return float(ink[m].mean()) if m.any() else 0.0
