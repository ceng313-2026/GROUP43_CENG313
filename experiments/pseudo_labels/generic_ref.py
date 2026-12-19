"""Same test, but every image is registered onto ONE fixed 0001 page of a different (train-split) record:
the page layout (lead labels, calibration pulses, header text) is shared by all records, so no
per-record clean render is needed at test time."""
import sys, os
import numpy as np, pandas as pd, cv2
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(__file__))
from align_feasibility import gray_small, ink_adaptive, gt_points, hit, TYPES, ROOT, train
from src.data import load_val_ids

REF_ID = sys.argv[1]
_ref = None


def job(rid):
    global _ref
    sift = cv2.SIFT_create(nfeatures=12000)
    if _ref is None:
        ref = cv2.imread(f'{ROOT}/data/train/{REF_ID}/{REF_ID}-0001.png')
        gr, sr = gray_small(ref)
        # keep only keypoints that are NOT on the ECG traces region of the reference? use all; RANSAC sorts it out
        kr, dr = sift.detectAndCompute(gr, None)
        _ref = (ref.shape[:2], sr, kr, dr)
    (H0, W0), sr, kr, dr = _ref
    fs = int(train.loc[int(rid), 'fs'])
    x, y = gt_points(rid, fs)
    out = []
    for t in ['0001'] + TYPES:
        img = cv2.imread(f'{ROOT}/data/train/{rid}/{rid}-{t}.png')
        gi, si = gray_small(img)
        ki, di = sift.detectAndCompute(gi, None)
        r = dict(record=rid, variant=t, hit=np.nan, inliers=0)
        m = [a for a, b in cv2.BFMatcher().knnMatch(di, dr, k=2) if a.distance < 0.8 * b.distance]
        if len(m) >= 12:
            src = np.float32([ki[a.queryIdx].pt for a in m]) / si
            dst = np.float32([kr[a.trainIdx].pt for a in m]) / sr
            H, mask = cv2.findHomography(src, dst, cv2.USAC_MAGSAC, 6.0)
            if H is not None:
                w = cv2.warpPerspective(img, H, (W0, H0), borderValue=(255, 255, 255))
                r['hit'] = hit(ink_adaptive(w), x, y); r['inliers'] = int(mask.sum())
        out.append(r)
    return out


if __name__ == '__main__':
    ids = [str(i) for i in load_val_ids(30)]
    with Pool(6) as p:
        df = pd.DataFrame([r for rs in p.map(job, ids) for r in rs])
    df.to_csv(f'generic_ref_{REF_ID}.csv', index=False)
    print(df.groupby('variant').agg(hit_median=('hit', 'median'), hit_p10=('hit', lambda s: s.quantile(.1)),
                                    failed=('hit', lambda s: s.isna().sum()),
                                    good_ge_0_9=('hit', lambda s: (s >= .9).mean()),
                                    inliers_med=('inliers', 'median')).round(3).to_string())
