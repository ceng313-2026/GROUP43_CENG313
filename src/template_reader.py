"""Read the 12 leads from a rectified page (output of src/rectify.py), using the known page layout.

After rectification the layout constants of src/layout.py hold exactly, so there is nothing to
estimate: every lead has a known cell (x range) and a known 0 mV line, and the scale is fixed
(196.85 px per second, 78.74 px per mV). What is left is finding the trace inside each cell:

1. Ink mask: pixels clearly darker than their surroundings and not red (the grid is red). On
   black-and-white pages the grid is grey, so pixels on the known grid lines count as ink only
   when they are as dark as a trace.
2. Tracking: in every column the ink forms one or more vertical runs (the trace, a neighbouring
   lead that reaches into this row, text). A Viterbi pass chooses one run per column so that the
   path is continuous (consecutive runs touch) and stays near the cell's 0 mV line when in doubt.
3. Conversion: one y per column (run centre, run end at peaks, or the model's highest score in the
   run) -> mV with the fixed scale, then sampled at the record's fs. 'centreline' adds, on steep
   flanks, one point per pixel row (the x centre of the line in that row), see centreline_points.
"""
import os

import cv2
import numpy as np

from .layout import PX_PER_S, PX_PER_MV, X_START, ZERO_Y, ROWS

CELL_W = 2.5 * PX_PER_S
ROW_PITCH = ZERO_Y[1] - ZERO_Y[0]          # ~283 px between short-lead rows


# ----------------------------------------------------------------------------
# Ink
# ----------------------------------------------------------------------------

def grid_line_mask(template_page_bgr: np.ndarray) -> np.ndarray:
    """Pixels on the printed grid lines of the layout template (exact positions, not dilated)."""
    b, g, r = [c.astype(np.int16) for c in cv2.split(template_page_bgr)]
    return (r - np.maximum(g, b)) > 30


def _remove_specks(mask: np.ndarray, min_px: int) -> np.ndarray:
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    keep = stats[:, cv2.CC_STAT_AREA] >= min_px
    keep[0] = False
    return keep[lab]


def _hysteresis(strong: np.ndarray, weak: np.ndarray) -> np.ndarray:
    """Weak pixels are kept only when their connected component also holds strong pixels: faint
    steep QRS strokes stay attached to the trace, faint noise on its own is dropped."""
    n, lab = cv2.connectedComponents((weak | strong).astype(np.uint8), connectivity=8)
    keep = np.zeros(n, bool)
    keep[np.unique(lab[strong])] = True
    keep[0] = False
    return keep[lab]


def ink_mask(page_bgr: np.ndarray, grid_lines: np.ndarray = None,
             dark=45, dark_bw=60, red_margin=30, min_px=12, weak=None) -> np.ndarray:
    """Trace ink of a rectified page.

    Colour pages: dark relative to the local paper and not red.
    Black-and-white pages: the grid is printed in grey/black and is often as dark as the trace,
    so no threshold separates them. There we use the known grid position instead: ink is found
    off the grid lines only, and a grid-line pixel counts as ink when the pixels on both sides of
    the line are ink (the trace crossing the line). Isolated specks (halftone dots) are removed."""
    gray = cv2.cvtColor(page_bgr, cv2.COLOR_BGR2GRAY)
    bg = cv2.medianBlur(gray, 31).astype(np.int16)
    d = bg - gray.astype(np.int16)                         # darkness relative to the local paper
    b, g, r = [c.astype(np.int16) for c in cv2.split(page_bgr)]
    red = (r - np.maximum(g, b)) > red_margin
    if red.mean() > 0.01 or grid_lines is None:          # colour page (or no grid model)
        ink = (d > dark) & ~red
        if weak is not None:
            ink = _hysteresis(ink, (d > weak) & ~red)
        return _remove_specks(ink, min_px)
    off = ((d > dark_bw) & ~grid_lines).astype(np.uint8)
    across_h = cv2.morphologyEx(off, cv2.MORPH_CLOSE, np.ones((7, 1), np.uint8))   # bridges horizontal lines
    across_v = cv2.morphologyEx(off, cv2.MORPH_CLOSE, np.ones((1, 7), np.uint8))   # bridges vertical lines
    ink = off.astype(bool) | (grid_lines & (across_h | across_v).astype(bool))
    return _remove_specks(ink, min_px)


# ----------------------------------------------------------------------------
# Tracking
# ----------------------------------------------------------------------------

def column_runs(ink_col: np.ndarray, y0: int):
    idx = np.flatnonzero(ink_col)
    if len(idx) == 0:
        return []
    groups = np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1)
    return [(g[0] + y0, g[-1] + y0) for g in groups]


def track_cell(ink: np.ndarray, x0: int, x1: int, y_zero: float, half_band: int, y_max: int = None,
               prior_w=0.02, centre_w=0.1, skip_cost=10.0, max_runs=8):
    """Top and bottom (px) of the chosen ink run in every column x0..x1-1 of one lead cell;
    NaN where the column was skipped.

    Viterbi over columns. In every column the path either takes one of the ink runs or *skips*
    the column (fixed cost), carrying its last run forward. Without the skip option a faint stretch
    of trace forces the path onto whatever else is in the band (a neighbouring lead, text, the
    paper edge), and continuity then keeps it there."""
    H = ink.shape[0] if y_max is None else y_max
    y0, y1 = int(max(0, y_zero - half_band)), int(min(H, y_zero + half_band))
    cols = []
    for x in range(x0, x1):
        runs = column_runs(ink[y0:y1, x], y0)
        if len(runs) > max_runs:                           # keep the runs closest to the 0 mV line
            runs = sorted(runs, key=lambda r: abs((r[0] + r[1]) / 2 - y_zero))[:max_runs]
        cols.append(runs)
    tops = np.full(x1 - x0, np.nan)
    bots = np.full(x1 - x0, np.nan)
    if sum(1 for r in cols if r) < 0.3 * (x1 - x0):
        return tops, bots

    def prior(run):
        return prior_w * abs((run[0] + run[1]) / 2 - y_zero)

    def trans(prev, cur):
        gap = max(0, max(cur[0], prev[0]) - min(cur[1], prev[1]) - 1)
        return gap + centre_w * abs((cur[0] + cur[1]) / 2 - (prev[0] + prev[1]) / 2)

    # state list per column: the column's runs, then one skip state; carried[s] = run the state stands on
    start = (y_zero, y_zero)
    states = cols[0] + [None]
    carried = cols[0] + [start]
    cost = np.array([prior(r) for r in cols[0]] + [skip_cost])
    back = []
    for k in range(1, len(cols)):
        C = cols[k]
        new_cost = np.empty(len(C) + 1)
        arg = np.empty(len(C) + 1, int)
        new_carried = []
        for i, run in enumerate(C):
            tot = cost + np.array([trans(c, run) for c in carried])
            arg[i] = int(np.argmin(tot)); new_cost[i] = tot[arg[i]] + prior(run)
            new_carried.append(run)
        arg[-1] = int(np.argmin(cost)); new_cost[-1] = cost[arg[-1]] + skip_cost
        new_carried.append(carried[arg[-1]])
        back.append(arg); cost = new_cost; carried = new_carried
        cols[k] = C + [None]
    cols[0] = states
    s = int(np.argmin(cost))
    for k in range(len(cols) - 1, -1, -1):
        run = cols[k][s]
        if run is not None:
            tops[k], bots[k] = run
        if k:
            s = int(back[k - 1][s])
    return tops, bots


def decode_columns(tops, bots, mode="extent", steep_factor=2.0, reach=3):
    """One y (px) per column from the chosen run's top and bottom.

    'centre': the run's middle. In a QRS spike the trace is nearly vertical, so a single column
    holds a long run and its middle lies far below the true tip: peaks come out too small.
    'extent': where a long run is a local extreme of the path (both neighbours lie on the same
    side of it), take its end on the extreme side, moved inwards by half the line thickness."""
    c = (tops + bots) / 2
    if mode == "centre":
        return c
    length = bots - tops + 1
    ok = np.isfinite(length)
    if ok.sum() < 3:
        return c
    thick = float(np.median(length[ok]))                   # typical line thickness (flat parts dominate)
    y = c.copy()
    idx = np.flatnonzero(ok)
    for n, k in enumerate(idx):
        if length[k] <= steep_factor * thick:
            continue
        left = c[idx[max(0, n - reach):n]]
        right = c[idx[n + 1:n + 1 + reach]]
        if len(left) == 0 or len(right) == 0:
            continue
        if left.min() > c[k] and right.min() > c[k]:       # peak (smaller y = higher voltage)
            y[k] = tops[k] + thick / 2
        elif left.max() < c[k] and right.max() < c[k]:     # trough
            y[k] = bots[k] - thick / 2
    return y


def ridge_columns(score: np.ndarray, tops, bots, x0):
    """One y (px) per column: the row of the highest model score inside the chosen run (the middle
    of ties). With a model's probability map this follows the line's centre even where the run is
    long (steep QRS flanks, a neighbouring trace touching the line)."""
    y = np.full(len(tops), np.nan)
    for i, (t, b) in enumerate(zip(tops, bots)):
        if not np.isfinite(t):
            continue
        a, z = int(t), int(b) + 1
        w = score[a:z, x0 + i]
        hit = np.flatnonzero(w == w.max())
        y[i] = a + (hit[0] + hit[-1]) / 2
    return y


def centreline_points(score: np.ndarray, tops, bots, x0, score_zero=0.0, col_thr=1.5, row_thr=1.0,
                      half_thick=0.5):
    """(x, y) points along the centre of the traced line, for decode='centreline'.

    One y per column is not enough on steep QRS flanks: there one pixel column holds 10-100 px of
    signal, and which row of that run is 'the' value is undefined. On a steep flank the timing
    sits in the other direction: every pixel row crosses the line in a short horizontal run whose
    centre gives the x (time) of that y. So:
      - flat columns (run no longer than col_thr x line thickness): the ridge row (as 'ridge');
      - every pixel row of the traced line (runs shrunk by half the thickness at both ends, so the
        round caps of peaks do not overshoot): each horizontal run no longer than row_thr x
        thickness gives a point at its score-weighted centre, unless all its columns were flat.
    The points are sorted by x and later interpolated at the sampling times."""
    r = ridge_columns(score, tops, bots, x0)
    idx = np.flatnonzero(np.isfinite(r))
    if len(idx) < 3:
        return x0 + idx.astype(float), r[idx]
    length = bots - tops + 1
    thick = float(np.median(length[idx]))
    h = max(0.0, half_thick * thick - 0.5)
    flat = np.zeros(len(tops), bool)
    flat[idx] = length[idx] <= col_thr * thick
    xs, ys = list(x0 + np.flatnonzero(flat).astype(float)), list(r[flat])
    ya, yb = int(np.nanmin(tops)), int(np.nanmax(bots)) + 1
    line = np.zeros((yb - ya, len(tops)), bool)          # the traced run of every column, shrunk
    for k in idx:
        a, b = tops[k] + h, bots[k] - h
        if a > b:
            a = b = (tops[k] + bots[k]) / 2
        line[int(np.ceil(a)) - ya:int(np.floor(b)) - ya + 1, k] = True
    w = np.clip(score[ya:yb, x0:x0 + len(tops)].astype(np.float64) - score_zero, 0, None) + 1e-6
    for yy in np.flatnonzero(line.any(axis=1)):
        on = np.flatnonzero(line[yy])
        for run in np.split(on, np.flatnonzero(np.diff(on) > 1) + 1):
            if len(run) > row_thr * thick or flat[run].all():
                continue
            ww = w[yy, run]
            xs.append(x0 + float((ww * run).sum() / ww.sum()))
            ys.append(float(ya + yy))
    xs, ys = np.asarray(xs), np.asarray(ys)
    order = np.argsort(xs, kind="stable")
    return xs[order], ys[order]


def column_centroid(score: np.ndarray, x0: int, x1: int, y_zero: float, half_band: int, y_max: int,
                    keep=None, thr=0.0, win=2, max_jump=None, pos_weight=20.0, track=None, k_peaks=3):
    """y (px, sub-pixel) of the trace in every column x0..x1-1, for a model trained on the sparse
    column labels (src/labels.render_sparse): the logit maximum inside the row's band, refined by
    the probability-weighted mean of the rows within +-win px of it. NaN where the maximum logit
    is below thr (no trace found) or outside `keep` (pixels from inside the original image).
    max_jump: optional, drop a column whose y differs from the median of its 9 neighbours by more
    than this many px (isolated wrong maxima).
    track: optional jump penalty (logit units per px). Instead of the plain maximum of each column,
    pick one of the k_peaks highest local maxima per column by dynamic programming (Viterbi):
    maximise the sum of peak logits minus track * |y jump| between neighbouring columns, so a strong
    wrong peak (text, a neighbouring trace, a stain) loses against the continuous trace.
    pos_weight: the BCE positive weight used in training. It inflates the predicted probabilities
    (p = w*t / (w*t + 1 - t) for a target t); the weights are mapped back to t before averaging."""
    y0, y1 = int(max(0, y_zero - half_band)), int(min(y_max, y_zero + half_band))
    band = score[y0:y1, x0:x1].astype(np.float32)
    if keep is not None:
        band = np.where(keep[y0:y1, x0:x1], band, -1e4)
    k = band.argmax(0) if track is None else _track_peaks(band, thr, track, k_peaks)
    cols = np.arange(band.shape[1])
    peak = band[k, cols]
    p = 1 / (1 + np.exp(-np.clip(band, -30, 30)))
    p = p / (pos_weight - (pos_weight - 1) * p)            # back to the label scale
    num = np.zeros(len(cols)); den = np.zeros(len(cols))
    for d in range(-win, win + 1):
        r = k + d
        ok = (r >= 0) & (r < band.shape[0])
        w = np.where(ok, p[np.clip(r, 0, band.shape[0] - 1), cols], 0.0)
        num += w * r; den += w
    y = np.where((peak >= thr) & (den > 0), y0 + num / np.maximum(den, 1e-9), np.nan)
    if max_jump is not None and np.isfinite(y).sum() > 9:
        from scipy.ndimage import generic_filter
        med = generic_filter(y, np.nanmedian, size=9, mode="nearest")
        y[np.abs(y - med) > max_jump] = np.nan
    return y


def _track_peaks(band: np.ndarray, thr: float, penalty: float, k: int) -> np.ndarray:
    """Row index per column of band (rows x cols): Viterbi path over the k strongest local maxima of
    each column. Score = sum of peak logits - penalty * |row jump|. Columns without a peak >= thr
    keep their plain maximum (column_centroid marks them as missing anyway) and do not break the
    path: the jump is measured to the last column that had a peak."""
    h, w = band.shape
    up = np.vstack([band[:1] - 1, band[:-1]]); dn = np.vstack([band[1:], band[-1:] - 1])
    is_max = (band >= up) & (band > dn) & (band >= thr)
    masked = np.where(is_max, band, -np.inf)
    order = np.argsort(-masked, axis=0)[:k]                 # (k, w) candidate rows, best first
    cand_s = np.take_along_axis(masked, order, 0)           # their logits (-inf = no candidate)
    out = band.argmax(0)
    cols = np.flatnonzero(np.isfinite(cand_s[0]))
    if len(cols) == 0:
        return out
    score = cand_s[:, cols[0]].copy()
    back = np.zeros((len(cols), k), int)
    for j in range(1, len(cols)):
        c, p = cols[j], cols[j - 1]
        jump = np.abs(order[:, c][:, None] - order[:, p][None, :]).astype(np.float32)   # (cur, prev)
        tot = score[None, :] - penalty * jump
        back[j] = tot.argmax(1)
        score = tot.max(1) + cand_s[:, c]
    i = int(np.argmax(score))
    for j in range(len(cols) - 1, -1, -1):
        out[cols[j]] = order[i, cols[j]]
        i = back[j, i]
    return out


def _points_to_samples(xs, ys, x0, ncols, fs, seconds, edge_px=3, resample=None):
    """(x, y) points -> y at the record's sampling times; drops the cell-border columns."""
    keep = (xs >= x0 + edge_px) & (xs <= x0 + ncols - 1 - edge_px)
    if keep.sum() < 2:
        return None
    n = int(np.floor(fs * seconds))
    if (resample or RESAMPLE) == "fourier":
        return _fourier_samples(xs[keep], ys[keep], x0, n, fs)
    return np.interp(x0 + np.arange(n) / fs * PX_PER_S, xs[keep], ys[keep])


# How pixel positions become samples: "linear" (np.interp) or "fourier" (band-limited, scipy resample).
RESAMPLE = os.environ.get("ECG_RESAMPLE", "linear")


def _fourier_samples(xs, ys, x0, n, fs):
    """Band-limited resampling: y on a 1-px grid (linear between points), then FFT resampling to n
    samples. The straight line between the two ends is removed first, so the periodic extension
    that the FFT assumes has no jump at the cell border."""
    from scipy.signal import resample
    span = n / fs * PX_PER_S                               # px covered by the n samples
    m = int(round(span))
    yg = np.interp(x0 + np.arange(m) * span / m, xs, ys)
    ramp = yg[0] + (yg[-1] - yg[0]) * np.arange(m) / (m - 1)
    out = resample(yg - ramp, n)
    t = np.arange(n) * m / n                               # sample k sits at grid position t
    return out + yg[0] + (yg[-1] - yg[0]) * t / (m - 1)


def _to_samples(ys_cols, x0, fs, seconds, edge_px=3):
    """Column values -> y at the record's sampling times (linear interpolation over columns)."""
    ys = ys_cols.copy()
    ys[:edge_px] = np.nan                                  # separator ticks at the cell borders
    ys[-edge_px:] = np.nan
    ok = np.flatnonzero(np.isfinite(ys))
    n = int(np.floor(fs * seconds))
    if len(ok) < 2:
        return None
    xc = x0 + np.arange(len(ys))
    xs = x0 + np.arange(n) / fs * PX_PER_S
    return np.interp(xs, xc[ok], ys[ok])


PAGE_MARGIN = 25          # px kept clear of the page edge (scanned paper edges, borders)


def read_page(page_bgr: np.ndarray, fs: int, grid_lines: np.ndarray = None, valid: np.ndarray = None,
              decode: str = "centre", band: float = 0.9, weak=None, row_masks=None, row_scores=None,
              score_zero: float = 0.0, resample: str = None, col_kwargs: dict = None):
    """{lead: mV array} for the 12 leads (II = the 10 s rhythm strip). Missing leads are zeros.
    The short lead-II cell (row 2, first 2.5 s) is returned as 'II_short' (for the limb-lead repair).

    valid: optional boolean mask of the pixels that came from inside the original image
    (see rectify(); everything else is fill and is ignored).
    row_masks: optional (4, H, W) boolean trace masks, one per printed row (from the segmentation
    model). When given they replace the hand-made ink mask, and each row is read from its own mask.
    row_scores: optional (4, H, W) model scores (probabilities or logits), needed by decode='ridge'
    and decode='centreline'. score_zero: the score of 'no evidence' (0 for logits); centreline
    weights each pixel by max(0, score - score_zero). decode='colcentroid' (model trained on the sparse
    column labels) needs only row_scores as logits; score_zero is then the logit threshold.
    resample: 'linear' or 'fourier' (pixel positions -> samples); default: module setting RESAMPLE.
    col_kwargs: extra arguments for column_centroid (e.g. track=0.1, max_jump=10)."""
    keep = None
    if decode == "colcentroid":
        masks = [np.zeros((1, 1), bool)] * 4                # no masks: read from row_scores directly
        y_max = row_scores.shape[1] - PAGE_MARGIN
    elif row_masks is None:
        ink = ink_mask(page_bgr, grid_lines, weak=weak)
        masks = [ink] * 4
    else:
        masks = [np.asarray(m, bool) for m in row_masks]
    if valid is not None:
        keep = cv2.erode(valid.astype(np.uint8), np.ones((15, 15), np.uint8)).astype(bool)
        if decode != "colcentroid":
            masks = [m & keep for m in masks]
    if decode != "colcentroid":
        y_max = masks[0].shape[0] - PAGE_MARGIN
    half = int(band * ROW_PITCH)

    def read(x0, x1, row, seconds):
        if decode == "colcentroid":
            ys = column_centroid(row_scores[row], x0, x1, ZERO_Y[row], half, y_max, keep=keep, thr=score_zero,
                                 **(col_kwargs or {}))
            ok = np.isfinite(ys)
            y = _points_to_samples((x0 + np.arange(x1 - x0))[ok], ys[ok], x0, x1 - x0, fs, seconds, resample=resample)
            n = int(np.floor(fs * seconds))
            return np.zeros(n) if y is None else (ZERO_Y[row] - y) / PX_PER_MV
        tops, bots = track_cell(masks[row], x0, x1, ZERO_Y[row], half, y_max)
        if decode == "centreline":
            px, py = centreline_points(row_scores[row], tops, bots, x0, score_zero=score_zero)
            y = _points_to_samples(px, py, x0, x1 - x0, fs, seconds, resample=resample)
        else:
            if decode == "ridge":
                ys = ridge_columns(row_scores[row], tops, bots, x0)
            else:
                ys = decode_columns(tops, bots, decode)
            y = _to_samples(ys, x0, fs, seconds)
        n = int(np.floor(fs * seconds))
        return np.zeros(n) if y is None else (ZERO_Y[row] - y) / PX_PER_MV

    out = {}
    for row, leads in enumerate(ROWS):
        for col, lead in enumerate(leads):
            x0 = int(round(X_START + col * CELL_W))
            x1 = int(round(X_START + (col + 1) * CELL_W))
            out["II_short" if lead == "II" else lead] = read(x0, x1, row, 2.5)
    out["II"] = read(int(round(X_START)), int(round(X_START + 10 * PX_PER_S)), 3, 10.0)
    return out
