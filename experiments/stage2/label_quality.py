"""How good are the automatic labels? For the 30 local records x 8 real image types: register the
image onto its own clean page (src/labels.py) and measure the share of label pixels (GT trace,
1 px wide) that fall on dark ink of the rectified image (+-2 px). Compares with the shared-template
rectification used at test time. Also saves a few overlays for visual checks."""
import sys, os
import numpy as np, pandas as pd, cv2
from multiprocessing import Pool
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # repository root
sys.path.insert(0, ROOT); sys.path.insert(0, f'{ROOT}/experiments/stage1')
from eval_reader import IDS, FOLD, tpl, train
from src.labels import make_training_pair, render_label
from src.template_reader import ink_mask
from src.rectify import LayoutTemplate, rectify

TYPES = ['0003', '0004', '0005', '0006', '0009', '0010', '0011', '0012']
OUT = f'{ROOT}/experiments/stage2'


def on_ink(page, lab1, grid, tol=2):
    ink = ink_mask(page, grid).astype(np.uint8)
    ink = cv2.dilate(ink, np.ones((2 * tol + 1, 1), np.uint8)) > 0   # vertical tolerance
    m = lab1.any(0)
    return float(ink[m].mean())


def job(rid):
    t_shared, grid = tpl(1 - FOLD[rid])
    fs = int(train.loc[int(rid), 'fs'])
    gt = pd.read_csv(f'{ROOT}/data/train/{rid}/{rid}.csv')
    own = cv2.imread(f'{ROOT}/data/train/{rid}/{rid}-0001.png')
    lab1 = render_label(gt, fs, thickness=1)
    rows = []
    for ty in TYPES:
        img = cv2.imread(f'{ROOT}/data/train/{rid}/{rid}-{ty}.png')
        page_own, lab, info = make_training_pair(img, own, gt, fs)
        page_sh = cv2.imread(f'{ROOT}/experiments/stage1/cache_pages/{rid}-{ty}.png')
        rows.append(dict(record=rid, variant=ty, ok=info['ok'], own=on_ink(page_own, lab1, grid), shared=on_ink(page_sh, lab1, grid)))
        if rid == IDS[0]:
            ov = page_own.copy(); ov[lab1.any(0) > 0] = (0, 200, 0)
            cv2.imwrite(f'{OUT}/overlay_{rid}_{ty}.jpg', ov[600:1100, 1200:2150])
    return rows


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    with Pool(6) as pool:
        df = pd.DataFrame([r for rs in pool.map(job, IDS) for r in rs])
    df.to_csv(f'{OUT}/label_quality.csv', index=False)
    print('failed:', (~df.ok).sum())
    print(df.groupby('variant')[['own', 'shared']].agg(['median', lambda s: s.quantile(.1)]).round(3).to_string())
