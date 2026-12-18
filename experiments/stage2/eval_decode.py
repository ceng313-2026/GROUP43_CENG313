"""Compare ways of turning the U-Net probabilities into signals, on the 270 cached validation pages
(experiments/stage1/cache_pages + experiments/stage2/cache_probs or cache_logits). Official per-image SNR.

Variants: threshold of the mask; column decode ('centre' = middle of the tracked run, 'extent' = run
end at local extremes, 'soft' = probability-weighted centroid over the tracked run, 'ridge' = row of
the highest score in the tracked run, 'centreline' = ridge on flat parts plus one point per pixel
row on steep flanks); and the hybrid (classical ink reader on the clean 0001 page).
With a logit cache (cache_probs.py with LOGITS=1) the thresholds are in logit units (LOGIT_VARIANTS).
Usage: [PROBS_DIR=...] eval_decode.py [OUT_CSV]
Results: eval_decode*.csv (model 1), eval_decode_v3.csv (model 2, probability cache),
eval_decode_v3_logit.csv (model 2, logit cache)."""
import os, sys
from multiprocessing import get_context
import cv2
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # repository root
sys.path.insert(0, ROOT); sys.path.insert(0, f'{ROOT}/experiments/stage1')
from eval_reader import IDS, TYPES
from src.metric import record_linear_snr
from src.layout import PX_PER_MV, X_START, ZERO_Y, ROWS, PX_PER_S
from src.template_reader import (read_page, track_cell, decode_columns, _to_samples, grid_line_mask,
                                 centreline_points, column_centroid, _points_to_samples, CELL_W, ROW_PITCH, PAGE_MARGIN)

PAGES = os.environ.get('PAGES_DIR', f'{ROOT}/experiments/stage1/cache_pages')
PROBS = os.environ.get('PROBS_DIR', f'{ROOT}/experiments/stage2/cache_probs')


def soft_columns(prob, tops, bots, x0, reach=2):
    """Probability-weighted centroid of each column over the tracked run (+- reach px)."""
    y = np.full(len(tops), np.nan)
    for i, (t, b) in enumerate(zip(tops, bots)):
        if not np.isfinite(t):
            continue
        a, z = max(0, int(t) - reach), min(prob.shape[0], int(b) + reach + 1)
        w = prob[a:z, x0 + i].astype(np.float64)
        if w.sum() > 0:
            y[i] = (w * np.arange(a, z)).sum() / w.sum()
    return y


def ridge_columns(prob, tops, bots, x0):
    """Row of the highest score inside the tracked run of each column (middle of ties)."""
    y = np.full(len(tops), np.nan)
    for i, (t, b) in enumerate(zip(tops, bots)):
        if not np.isfinite(t):
            continue
        a, z = int(t), int(b) + 1
        w = prob[a:z, x0 + i]
        hit = np.flatnonzero(w == w.max())
        y[i] = a + (hit[0] + hit[-1]) / 2
    return y


def ridge_sub_columns(prob, tops, bots, x0):
    """ridge + parabola through the maximum and its two neighbours (sub-pixel centre)."""
    y = ridge_columns(prob, tops, bots, x0)
    H = prob.shape[0]
    for i in np.flatnonzero(np.isfinite(y)):
        k = int(round(y[i]))
        if 0 < k < H - 1:
            l, c, r = (float(v) for v in prob[k - 1:k + 2, x0 + i])
            den = l - 2 * c + r
            if den < 0:
                y[i] = k + float(np.clip(0.5 * (l - r) / den, -0.5, 0.5))
    return y


def read_unet(prob, valid, fs, thr=0.5, decode='centre', band=0.9, logit=False):
    """prob: (4, H, W) uint8 score: probability * 255, or with logit=True the logit cache
    (q = 10 * logit + 100, thr in logit units)."""
    level = thr * 10 + 100 if logit else thr * 255
    masks = [p >= level for p in prob]
    keep = cv2.erode(valid.astype(np.uint8), np.ones((15, 15), np.uint8)).astype(bool)
    masks = [m & keep for m in masks]
    y_max = masks[0].shape[0] - PAGE_MARGIN
    half = int(band * ROW_PITCH)

    def read(x0, x1, row, seconds):
        if decode.startswith('colcentroid'):             # sparse-label model; 'colcentroid_f' = fourier
            score = (prob[row].astype(np.float32) - 100) / 10 if logit else prob[row].astype(np.float32)
            ys = column_centroid(score, x0, x1, ZERO_Y[row], half, y_max, keep=keep, thr=thr)
            ok = np.isfinite(ys)
            y = _points_to_samples((x0 + np.arange(x1 - x0))[ok], ys[ok], x0, x1 - x0, fs, seconds,
                                   resample='fourier' if decode.endswith('_f') else 'linear')
            n = int(np.floor(fs * seconds))
            return np.zeros(n) if y is None else (ZERO_Y[row] - y) / PX_PER_MV
        tops, bots = track_cell(masks[row], x0, x1, ZERO_Y[row], half, y_max)
        if decode == 'centreline':
            px, py = centreline_points(prob[row], tops, bots, x0, score_zero=100 if logit else 0)
            y = _points_to_samples(px, py, x0, x1 - x0, fs, seconds)
            n = int(np.floor(fs * seconds))
            return np.zeros(n) if y is None else (ZERO_Y[row] - y) / PX_PER_MV
        if decode == 'soft':
            ys = soft_columns(prob[row], tops, bots, x0)
        elif decode == 'ridge':
            ys = ridge_columns(prob[row], tops, bots, x0)
        elif decode == 'ridgesub':
            ys = ridge_sub_columns(prob[row], tops, bots, x0)
        else:
            ys = decode_columns(tops, bots, decode)
        y = _to_samples(ys, x0, fs, seconds)
        n = int(np.floor(fs * seconds))
        return np.zeros(n) if y is None else (ZERO_Y[row] - y) / PX_PER_MV

    out = {}
    for row, leads in enumerate(ROWS):
        for col, lead in enumerate(leads):
            x0 = int(round(X_START + col * CELL_W)); x1 = int(round(X_START + (col + 1) * CELL_W))
            out['II_short' if lead == 'II' else lead] = read(x0, x1, row, 2.5)
    out['II'] = read(int(round(X_START)), int(round(X_START + 10 * PX_PER_S)), 3, 10.0)
    return out


VARIANTS = [('t0.5_centre', 0.5, 'centre'), ('t0.95_centre', 0.95, 'centre'), ('t0.5_extent', 0.5, 'extent'),
            ('t0.8_extent', 0.8, 'extent'), ('t0.9_extent', 0.9, 'extent'), ('t0.95_extent', 0.95, 'extent'),
            ('t0.98_extent', 0.98, 'extent'), ('t0.99_extent', 0.99, 'extent'), ('t0.995_extent', 0.995, 'extent'),
            ('t1.0_extent', 1.0, 'extent'), ('t0.98_centre', 0.98, 'centre')]
# logit cache (PROBS_DIR=.../cache_logits_v3): thresholds in logit units
LOGIT_VARIANTS = [(f'L{l}_{d}', float(l), d) for l in (3, 4, 5, 5.5, 6, 6.5, 7, 7.5, 8, 9) for d in ('extent', 'ridge')] + \
                 [(f'L{l}_ridge', float(l), 'ridge') for l in (-2, 0, 1, 2, 2.5, 3.5)] + \
                 [('L0_ridgesub', 0.0, 'ridgesub'), ('L-2_ridgesub', -2.0, 'ridgesub'),
                  ('L0_centreline', 0.0, 'centreline'), ('L2_centreline', 2.0, 'centreline')] + \
                 [(f'L{l}_colc{f}', float(l), f'colcentroid{f}') for l in (-6, -4, -3, -2, 0, 2) for f in ('', '_f')]
if os.environ.get('ONLY'):                                 # e.g. ONLY=L0_centreline: run just these columns
    LOGIT_VARIANTS = [v for v in LOGIT_VARIANTS if v[0] in os.environ['ONLY'].split(',')]
GRID = None


def job(args):
    rid, ty, fs = args
    page = cv2.imread(f'{PAGES}/{rid}-{ty}.png', cv2.IMREAD_COLOR)
    valid = cv2.imread(f'{PAGES}/{rid}-{ty}.valid.png', cv2.IMREAD_GRAYSCALE) > 0
    z = np.load(f'{PROBS}/{rid}-{ty}.npz')
    prob = z['logit_q'] if 'logit_q' in z.files else z['prob']
    gt = pd.read_csv(f'{ROOT}/data/train/{rid}/{rid}.csv')
    row = dict(record=rid, variant=ty, classical=record_linear_snr(gt, read_page(page, fs, GRID, valid), fs))
    for name, thr, dec in (LOGIT_VARIANTS if 'logit_q' in z.files else VARIANTS):
        row[name] = record_linear_snr(gt, read_unet(prob, valid, fs, thr, dec, logit='logit_q' in z.files), fs)
    return row


def table(df):
    db = lambda s: round(float(10 * np.log10(np.mean(s))), 2)
    cols = [c for c in df.columns if c not in ('record', 'variant')]
    t = df.groupby('variant')[cols].agg(db)
    t.loc['ALL'] = df[cols].agg(db)
    t.loc['ALL w/o 0001'] = df[df.variant != '0001'][cols].agg(db)
    return t


if __name__ == '__main__':
    train = pd.read_csv(f'{ROOT}/data/train.csv'); train['id'] = train['id'].astype(str)
    fs_of = dict(zip(train.id, train.fs))
    tpl_page = cv2.imread(f'{ROOT}/data/train/{IDS[0]}/{IDS[0]}-0001.png')
    GRID = grid_line_mask(tpl_page)
    jobs = [(r, t, int(fs_of[r])) for r in IDS for t in TYPES if os.path.exists(f'{PROBS}/{r}-{t}.npz')]
    with get_context('fork').Pool(12) as pool:
        df = pd.DataFrame(pool.map(job, jobs))
    for name in [c for c in df.columns if c not in ('record', 'variant', 'classical')]:
        df[f'hyb_{name}'] = np.where(df.variant == '0001', df.classical, df[name])
    out = sys.argv[1] if len(sys.argv) > 1 else f'{ROOT}/experiments/stage2/eval_decode.csv'
    df.to_csv(out, index=False)
    pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30)
    print(len(df), 'images'); print(table(df))
