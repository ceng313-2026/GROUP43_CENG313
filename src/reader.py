"""Read the 12 leads from a page that is in template coordinates (a clean render, or a page
mapped onto the template by rectify.py).

For every lead the template says where its 2.5 s cell (or the 10 s strip) is. Inside that band the
reader
  1. turns the image into an ink map (trace = dark; on colour pages the red channel is used, where
     the red grid almost vanishes; on black-and-white pages the grid lines are erased);
  2. splits every pixel column into runs of ink;
  3. follows the trace from column to column with a beam search: moving to a run costs its vertical
     gap, a column where the trace is not visible costs a fixed amount, and runs far from the row's
     zero line or inside a printed lead name cost a little extra;
  4. takes the centre of the chosen run, or its outer edge at a peak or a trough;
  5. converts pixels to mV and samples the required number of rows.
"""
import cv2
import numpy as np

from .layout import (BIG_SQUARE, GRID_X0, GRID_Y0, PX_PER_MV, PX_PER_S, SEPARATOR, X_SHIFT, X_START, ZERO_Y,
                     cell_start, label_boxes, lead_cell)
from .metric import LEADS


# ----------------------------------------------------------------------------
# Ink map
# ----------------------------------------------------------------------------

def remove_grid_lines(w: np.ndarray, half_major: int = 3, half_minor: int = None, gap: int = 2) -> np.ndarray:
    """Erase the printed grid of a B/W page that is locked onto the template grid.

    A pixel on a grid line keeps ink only if there is ink on both sides of the line, so the trace
    survives where it crosses a line, and the line itself disappears. Only the thick lines are erased
    by default: the thin ones are mostly removed by the median filter in ink_weight, and erasing
    them too hides more trace than it saves (measured on the validation scans).
    """
    out = w.copy()
    H, W = w.shape
    step = BIG_SQUARE / 5
    for axis, origin, n in ((1, GRID_X0, W), (0, GRID_Y0, H)):
        for k in range(int(np.floor(-origin / step)), int((n - origin) / step) + 2):
            c = int(round(origin + k * step))
            half = half_major if k % 5 == 0 else half_minor
            if half is None:
                continue
            a, b = max(c - half, 0), min(c + half + 1, n)
            if b <= a:
                continue
            lo, hi = max(0, a - gap), min(n - 1, b - 1 + gap)
            src = w if axis == 1 else out
            if axis == 1:
                out[:, a:b] = np.minimum(src[:, lo], src[:, hi])[:, None]
            else:
                out[a:b, :] = np.minimum(src[lo, :], src[hi, :])[None, :]
    return out


def ink_weight(rgb: np.ndarray, colour: bool = None, bg_size: int = 15) -> np.ndarray:
    """Trace ink in 0..1, relative to the local paper brightness (handles stains and shadows)."""
    im = rgb.astype(np.float32)
    if colour is None:
        red = im[..., 0] - np.maximum(im[..., 1], im[..., 2])
        colour = np.percentile(red, 95) > 20
    if colour:
        ch = im[..., 0]                                   # the red grid is almost invisible here
    else:
        ch = cv2.medianBlur(im.mean(axis=2).astype(np.uint8), 3).astype(np.float32)   # removes dither dots
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (bg_size, bg_size))
    bg = cv2.blur(cv2.dilate(ch, kernel), (bg_size, bg_size))
    contrast = np.clip((bg - ch) / np.maximum(bg, 1.0), 0.0, 1.0)
    w = np.clip(contrast / max(np.percentile(contrast, 99.7), 0.05), 0.0, 1.0)
    return w if colour else remove_grid_lines(w)


# ----------------------------------------------------------------------------
# Trace following
# ----------------------------------------------------------------------------

def column_runs(col: np.ndarray, thr: float = 0.3):
    """Runs of ink in one pixel column: (top, bottom, weighted centre)."""
    idx = np.flatnonzero(col > thr)
    if len(idx) == 0:
        return []
    out = []
    for g in np.split(idx, np.where(np.diff(idx) > 1)[0] + 1):
        ww = col[g]
        out.append((g[0], g[-1], float((g * ww).sum() / ww.sum())))
    return out


def track(band: np.ndarray, zero: float, penalty=None, gap_cost: float = 1.0, hidden_cost: float = 2.0,
          alpha: float = 0.15, beam: int = 10):
    """Follow one trace through a band, column by column (beam search over ink runs).

    Returns (y, top, bottom) per column in band coordinates; NaN where the trace was not visible.
    """
    H, W = band.shape
    runs = [column_runs(band[:, x]) for x in range(W)]
    states = []                                   # per column: (top, bottom, centre, cost, parent, seen)
    prev = [(zero - 1, zero + 1, zero, hidden_cost, -1, False)]
    for x in range(W):
        cand = []
        for (t, b, c) in runs[x]:
            e = alpha * abs(c - zero) / PX_PER_MV + (penalty(x, t, b) if penalty else 0.0)
            best, bi = np.inf, -1
            for i, (pt, pb, _, pcost, _, _) in enumerate(prev):
                cc = pcost + gap_cost * max(0.0, t - pb - 1, pt - b - 1)
                if cc < best:
                    best, bi = cc, i
            cand.append((t, b, c, best + e, bi, True))
        for i, (pt, pb, pc, pcost, _, _) in enumerate(prev):       # trace hidden in this column
            cand.append((pt, pb, pc, pcost + hidden_cost + alpha * abs(pc - zero) / PX_PER_MV, i, False))
        cand.sort(key=lambda s: s[3])
        kept, seen = [], set()
        for s in cand:
            key = (int(round(s[2])), s[5])
            if key not in seen:
                seen.add(key)
                kept.append(s)
                if len(kept) >= beam:
                    break
        states.append(kept)
        prev = kept
    y, top, bot = (np.full(W, np.nan) for _ in range(3))
    j = 0
    for x in range(W - 1, -1, -1):
        t, b, c, _, parent, seen = states[x][j]
        if seen:
            y[x], top[x], bot[x] = c, t, b
        j = parent
        if j < 0:
            break
    return y, top, bot


def refine_extrema(y, top, bot, line_width: float = 3.0):
    """At a peak or trough the run spans the whole stroke; use its outer edge instead of its middle."""
    out = y.copy()
    ok = np.flatnonzero(np.isfinite(y))
    for a, b, c in zip(ok[:-2], ok[1:-1], ok[2:]):
        if bot[b] - top[b] + 1 <= 2 * line_width:
            continue
        if y[a] > y[b] and y[c] > y[b]:
            out[b] = top[b] + line_width / 2
        elif y[a] < y[b] and y[c] < y[b]:
            out[b] = bot[b] - line_width / 2
    return out


# ----------------------------------------------------------------------------
# Leads
# ----------------------------------------------------------------------------

def read_span(w: np.ndarray, row: int, x0: int, x1: int, up: int = 290, down: int = 290, y_max: int = 1675):
    """Read the trace of one row between columns x0 and x1. Returns (xs, mV, diagnostics) or None."""
    zy = ZERO_Y[row]
    y0, y1 = max(0, zy - up), min(w.shape[0], zy + down, y_max)
    band = w[y0:y1, x0:x1]
    boxes = [(a - x0, b - x0, c - y0, d - y0) for (a, b, c, d) in label_boxes(row)]

    def penalty(x, t, b):
        return 5.0 if any(a <= x < bb and t >= c and b <= d for a, bb, c, d in boxes) else 0.0

    yb, top, bot = track(band, zy - y0, penalty)
    seen = np.isfinite(yb)
    xs = np.arange(x0, x1)
    if seen.sum() < 10:
        return None
    yb = refine_extrema(yb, top, bot)
    y = np.interp(xs, xs[seen], yb[seen]) + y0
    ink = w[np.clip(np.round(y).astype(int), 0, w.shape[0] - 1), xs]
    jumps = np.abs(np.diff(yb[seen]))
    diag = dict(hidden=float(1 - seen.mean()), ink=float(ink.mean()),
                max_jump_px=float(jumps.max()) if len(jumps) else 0.0,
                edge=float(np.mean((y < y0 + 15) | (y > y1 - 15))))
    return xs, (zy - y) / PX_PER_MV, diag


def read_page(rgb_t: np.ndarray, fs: int, n_rows: dict, colour: bool = None):
    """Digitize all 12 leads of a page in template coordinates.

    n_rows: {lead: number of rows required}. Returns (preds, diags): {lead: mV array} and
    {lead: diagnostics}; preds also holds 'II_short', the 2.5 s lead II cell, for physics.py.
    """
    w = ink_weight(rgb_t, colour)
    preds, diags = {}, {}
    for lead in LEADS + ['II_short']:
        if lead == 'II':
            row, col, dur = 3, 0, 10.0
        else:
            row, col = lead_cell('II' if lead == 'II_short' else lead)
            dur = 2.5
        n = n_rows['II'] // 4 if lead == 'II_short' else n_rows[lead]
        t0 = col * 2.5
        xa, xb = cell_start(col), cell_start(col) + dur * PX_PER_S
        a = int(np.floor(xa)) + (SEPARATOR if col > 0 else 2)
        b = int(np.ceil(xb)) - (SEPARATOR if (row < 3 and col < 3) else 2)
        res = read_span(w, row, a, b)
        if res is None:
            preds[lead], diags[lead] = np.zeros(n), dict(hidden=1.0, ink=0.0, max_jump_px=0.0, edge=0.0)
            continue
        xs, mv, diag = res
        xk = X_START + X_SHIFT + (t0 + np.arange(n) / fs) * PX_PER_S
        preds[lead], diags[lead] = np.interp(xk, xs, mv), diag
    return preds, diags
