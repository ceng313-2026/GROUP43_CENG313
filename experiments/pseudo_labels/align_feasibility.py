"""Feasibility: can a scanned/photographed image be registered onto its own clean 0001 render
with classical feature matching (SIFT + RANSAC homography)? If yes, the ground-truth trace,
drawn at the known template positions, becomes a pixel label for the real image.

Quality measure: share of ground-truth samples that land on dark ink after warping the
real image into the 0001 frame (the clean 0001 render itself gives ~99.9%)."""
import sys, os
import numpy as np, pandas as pd, cv2
from multiprocessing import Pool

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # repository root
sys.path.insert(0, ROOT)
from src.layout import lead_positions, ROWS
from src.data import load_val_ids

TYPES = ['0003', '0004', '0005', '0006', '0009', '0010', '0011', '0012']
train = pd.read_csv(f'{ROOT}/data/train.csv').set_index('id')
sift = None


def gray_small(img, max_side=1600):
    s = max_side / max(img.shape[:2])
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), s


def ink_adaptive(img_bgr):
    """Dark-relative-to-surroundings pixels, robust to lighting; red grid removed via the red channel."""
    r = img_bgr[..., 2].astype(np.int16)
    g = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.int16)
    bg = cv2.medianBlur(g.astype(np.uint8), 31).astype(np.int16)
    return ((bg - g) > 35) & ((bg - r) > 25)  # trace is dark in red channel too; grid is not


def gt_points(rid, fs):
    gt = pd.read_csv(f'{ROOT}/data/train/{rid}/{rid}.csv')
    xs, ys = [], []
    for row, leads in enumerate(ROWS):
        for col, lead in enumerate(leads):
            v = gt[lead].values
            f = np.flatnonzero(np.isfinite(v))
            if lead == 'II':
                f = f[:int(fs * 2.5)]
            x, y = lead_positions(v[f], fs, row, col)
            xs.append(x); ys.append(y)
    v = gt['II'].values; x, y = lead_positions(v, fs, 3, 0)
    xs.append(x); ys.append(y)
    return np.concatenate(xs), np.concatenate(ys)


def hit(ink, x, y, tol=3):
    xi, yi = np.round(x).astype(int), np.round(y).astype(int)
    ok = (xi >= 0) & (xi < ink.shape[1]) & (yi >= 0) & (yi < ink.shape[0])
    xi, yi = xi[ok], yi[ok]
    h = np.zeros(len(xi), bool)
    for d in range(-tol, tol + 1):
        h |= ink[np.clip(yi + d, 0, ink.shape[0] - 1), xi]
    return float(h.mean())


def job(rid):
    global sift
    sift = sift or cv2.SIFT_create(nfeatures=8000)
    fs = int(train.loc[int(rid), 'fs'])
    ref = cv2.imread(f'{ROOT}/data/train/{rid}/{rid}-0001.png')
    H0, W0 = ref.shape[:2]
    gr, sr = gray_small(ref)
    kr, dr = sift.detectAndCompute(gr, None)
    x, y = gt_points(rid, fs)
    out = [dict(record=rid, variant='0001', hit=hit(ink_adaptive(ref), x, y), inliers=np.nan)]
    bf = cv2.BFMatcher()
    for t in TYPES:
        p = f'{ROOT}/data/train/{rid}/{rid}-{t}.png'
        img = cv2.imread(p)
        gi, si = gray_small(img)
        ki, di = sift.detectAndCompute(gi, None)
        r = dict(record=rid, variant=t, hit=np.nan, inliers=0)
        if di is not None and len(ki) > 10:
            m = [a for a, b in bf.knnMatch(di, dr, k=2) if a.distance < 0.75 * b.distance]
            if len(m) >= 12:
                src = np.float32([ki[a.queryIdx].pt for a in m]) / si
                dst = np.float32([kr[a.trainIdx].pt for a in m]) / sr
                H, mask = cv2.findHomography(src, dst, cv2.USAC_MAGSAC, 4.0)
                if H is not None:
                    warped = cv2.warpPerspective(img, H, (W0, H0), borderValue=(255, 255, 255))
                    r['hit'] = hit(ink_adaptive(warped), x, y)
                    r['inliers'] = int(mask.sum())
                    if rid == sys.argv[1] if len(sys.argv) > 1 else False:
                        cv2.imwrite(f'{os.path.dirname(__file__)}/warp_{rid}_{t}.jpg', warped[::2, ::2])
        out.append(r)
    return out


if __name__ == '__main__':
    ids = [str(i) for i in load_val_ids(30)]
    with Pool(6) as p:
        df = pd.DataFrame([r for rs in p.map(job, ids) for r in rs])
    df.to_csv(f'{os.path.dirname(__file__)}/align_feasibility.csv', index=False)
    print(df.groupby('variant').agg(hit_median=('hit', 'median'), hit_p10=('hit', lambda s: s.quantile(.1)),
                                    failed=('hit', lambda s: s.isna().sum()),
                                    good_ge_0_9=('hit', lambda s: (s >= .9).mean()),
                                    inliers_med=('inliers', 'median')).round(3).to_string())
