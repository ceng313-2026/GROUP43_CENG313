"""Geometry ceiling: what SNR would a PERFECT trace reader get on our rectified pages?

Each image is registered onto one fixed reference page (test-time setting). For every GT sample we read
the ink centroid in its template column, within +-W px of the template y (a GT-guided, optimistic reader),
convert back to mV with the template scale, and score with the official metric. What is lost here is lost
to registration error (shift, local warp, scale), which no segmentation model can win back.
Optimistic: the reader is guided by the truth, so slow horizontal misplacement is under-penalised."""
import sys, os
import numpy as np, pandas as pd, cv2
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from align_feasibility import gray_small, ink_adaptive, TYPES, ROOT, train
from src.layout import lead_positions, ROWS, PX_PER_MV, ZERO_Y
from src.metric import record_linear_snr, extract_lead_signal
from src.data import load_val_ids

REF_ID = sys.argv[1] if __name__ == '__main__' and len(sys.argv) > 1 else '1006867983'
W = int(sys.argv[2]) if __name__ == '__main__' and len(sys.argv) > 2 else 8
_ref = None


def read_lead(ink, sig, fs, row, col):
    x, y = lead_positions(sig, fs, row, col)
    xi = np.clip(np.round(x).astype(int), 0, ink.shape[1] - 1)
    out = np.full(len(sig), np.nan)
    for i, (cx, cy) in enumerate(zip(xi, y)):
        y0, y1 = int(max(0, cy - W)), int(min(ink.shape[0], cy + W + 1))
        ys = np.flatnonzero(ink[y0:y1, cx])
        if len(ys):
            out[i] = (ZERO_Y[row] - (y0 + ys.mean())) / PX_PER_MV
    k = np.arange(len(out)); ok = np.isfinite(out)
    if ok.sum() < 2:
        return np.zeros(len(out))
    return np.interp(k, k[ok], out[ok])


def predict(ink, gt, fs):
    preds = {}
    for row, leads in enumerate(ROWS):
        for col, lead in enumerate(leads):
            if lead == 'II':
                continue
            preds[lead] = read_lead(ink, extract_lead_signal(gt, lead), fs, row, col)
    preds['II'] = read_lead(ink, extract_lead_signal(gt, 'II'), fs, 3, 0)
    return preds


def job(rid):
    global _ref
    sift = cv2.SIFT_create(nfeatures=12000)
    if _ref is None:
        ref = cv2.imread(f'{ROOT}/data/train/{REF_ID}/{REF_ID}-0001.png')
        gr, sr = gray_small(ref)
        kr, dr = sift.detectAndCompute(gr, None)
        _ref = (ref.shape[:2], sr, kr, dr)
    (H0, W0), sr, kr, dr = _ref
    fs = int(train.loc[int(rid), 'fs'])
    gt = pd.read_csv(f'{ROOT}/data/train/{rid}/{rid}.csv')
    out = []
    for t in ['0001'] + TYPES:
        img = cv2.imread(f'{ROOT}/data/train/{rid}/{rid}-{t}.png')
        gi, si = gray_small(img)
        ki, di = sift.detectAndCompute(gi, None)
        m = [a for a, b in cv2.BFMatcher().knnMatch(di, dr, k=2) if a.distance < 0.8 * b.distance]
        src = np.float32([ki[a.queryIdx].pt for a in m]) / si
        dst = np.float32([kr[a.trainIdx].pt for a in m]) / sr
        H, _ = cv2.findHomography(src, dst, cv2.USAC_MAGSAC, 6.0)
        w = cv2.warpPerspective(img, H, (W0, H0), borderValue=(255, 255, 255))
        out.append(dict(record=rid, variant=t, ratio=record_linear_snr(gt, predict(ink_adaptive(w), gt, fs), fs)))
    return out


if __name__ == '__main__':
    ids = [str(i) for i in load_val_ids(30)]
    with Pool(6) as p:
        df = pd.DataFrame([r for rs in p.map(job, ids) for r in rs])
    df.to_csv(f'geometry_ceiling_W{W}.csv', index=False)
    db = lambda s: round(float(10 * np.log10(s.mean())), 2)
    print('ALL', db(df.ratio), '| without 0001', db(df[df.variant != '0001'].ratio))
    print(df.groupby('variant').ratio.agg([db, lambda s: round(float(10 * np.log10(s.median())), 2)]).set_axis(['dB(mean)', 'dB(median img)'], axis=1).to_string())
