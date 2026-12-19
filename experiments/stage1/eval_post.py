"""Ablation of reader decoding and post-processing on the cached rectified pages (270 images).

Variants per image: decode centre / extent, each without and with the limb-lead projection, and
with a global gain. The gain is chosen 2-fold by record (chosen on one half, applied to the other).
Usage: eval_post.py [n_records]"""
import os, sys
import numpy as np, pandas as pd, cv2
from multiprocessing import Pool
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # repository root
sys.path.insert(0, ROOT); sys.path.insert(0, f'{ROOT}/experiments/stage1')
from eval_reader import IDS, FOLD, tpl, TYPES, train
from src.template_reader import read_page
from src.postprocess import project_limb_leads, apply_gain
from src.metric import record_linear_snr

CACHE = f'{ROOT}/experiments/stage1/cache_pages'
GAINS = [1.0, 1.02, 1.04, 1.06, 1.08, 1.10]


def job(rid):
    _, grid = tpl(1 - FOLD[rid])
    fs = int(train.loc[int(rid), 'fs'])
    gt = pd.read_csv(f'{ROOT}/data/train/{rid}/{rid}.csv')
    rows = []
    for ty in TYPES:
        page = cv2.imread(f'{CACHE}/{rid}-{ty}.png')
        valid = cv2.imread(f'{CACHE}/{rid}-{ty}.valid.png', cv2.IMREAD_GRAYSCALE) > 0
        r = dict(record=rid, variant=ty)
        for dec in ('centre', 'extent'):
            p = read_page(page, fs, grid, valid, decode=dec)
            q = project_limb_leads(p)
            r[f'{dec}'] = record_linear_snr(gt, p, fs)
            r[f'{dec}+proj'] = record_linear_snr(gt, q, fs)
            for g in GAINS:
                r[f'{dec}+proj+g{g}'] = record_linear_snr(gt, apply_gain(q, g), fs)
        rows.append(r)
    return rows


if __name__ == '__main__':
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 30
    with Pool(6) as pool:
        df = pd.DataFrame([r for rs in pool.map(job, IDS[:n]) for r in rs])
    df.to_csv(f'{ROOT}/experiments/stage1/eval_post.csv', index=False)
    db = lambda s: round(float(10 * np.log10(s.mean())), 2)
    # 2-fold gain choice by record
    for dec in ('centre', 'extent'):
        gcols = [f'{dec}+proj+g{g}' for g in GAINS]
        picked = pd.Series(np.nan, index=df.index)
        for f in (0, 1):
            tr = df[df.record.map(FOLD) == f]; te_idx = df.index[df.record.map(FOLD) != f]
            best = max(gcols, key=lambda c: tr[tr.variant != '0001'][c].mean())
            print(f'{dec}: gain chosen on fold {f}: {best}')
            picked[te_idx] = df.loc[te_idx, best]
        df[f'{dec}+proj+gain(2fold)'] = picked
    cols = ['centre', 'centre+proj', 'centre+proj+gain(2fold)', 'extent', 'extent+proj', 'extent+proj+gain(2fold)']
    t = df.groupby('variant')[cols].agg(db)
    t.loc['ALL'] = df[cols].agg(db)
    t.loc['ALL w/o 0001'] = df[df.variant != '0001'][cols].agg(db)
    print(t.to_string())
