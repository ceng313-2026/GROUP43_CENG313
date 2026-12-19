"""Sweep the reader's band half-width and hysteresis (weak) threshold on cached pages; centre decode + projection."""
import os, sys
import numpy as np, pandas as pd, cv2
from multiprocessing import Pool
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # repository root
sys.path.insert(0, ROOT); sys.path.insert(0, f'{ROOT}/experiments/stage1')
from eval_reader import IDS, FOLD, tpl, TYPES, train
from src.template_reader import read_page
from src.postprocess import project_limb_leads
from src.metric import record_linear_snr
CACHE = f'{ROOT}/experiments/stage1/cache_pages'
SETS = [(0.6, None), (0.9, None), (1.2, None), (0.6, 25), (0.9, 25), (0.9, 15)]

def job(rid):
    _, grid = tpl(1 - FOLD[rid]); fs = int(train.loc[int(rid), 'fs'])
    gt = pd.read_csv(f'{ROOT}/data/train/{rid}/{rid}.csv'); rows = []
    for ty in TYPES:
        page = cv2.imread(f'{CACHE}/{rid}-{ty}.png'); valid = cv2.imread(f'{CACHE}/{rid}-{ty}.valid.png', 0) > 0
        r = dict(record=rid, variant=ty)
        for b, w in SETS:
            r[f'b{b}_w{w}'] = record_linear_snr(gt, project_limb_leads(read_page(page, fs, grid, valid, band=b, weak=w)), fs)
        rows.append(r)
    return rows

if __name__ == '__main__':
    with Pool(6) as pool:
        df = pd.DataFrame([r for rs in pool.map(job, IDS) for r in rs])
    df.to_csv(f'{ROOT}/experiments/stage1/sweep_band.csv', index=False)
    db = lambda s: round(float(10 * np.log10(s.mean())), 2)
    cols = [c for c in df.columns if c.startswith('b')]
    t = df.groupby('variant')[cols].agg(db); t.loc['ALL'] = df[cols].agg(db); t.loc['w/o 0001'] = df[df.variant != '0001'][cols].agg(db)
    print(t.to_string())
