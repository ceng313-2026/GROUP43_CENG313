"""Stage 1: rectify (src/rectify.py) + template reader (src/template_reader.py), scored with the
official metric on the 30 validation records x 9 image types. 2-fold median layout template
(see eval_rectify.py). Usage: eval_reader.py OUT_CSV [n_records] [local 0/1]"""
import sys, os, time
import numpy as np, pandas as pd, cv2
from multiprocessing import Pool

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # repository root
sys.path.insert(0, ROOT)
from src.rectify import LayoutTemplate, rectify
from src.template_reader import read_page, grid_line_mask
from src.postprocess import project_limb_leads
from src.metric import record_linear_snr
from src.data import load_val_ids

TYPES = ['0001', '0003', '0004', '0005', '0006', '0009', '0010', '0011', '0012']
IDS = [str(i) for i in load_val_ids(30)]
FOLD = {r: i % 2 for i, r in enumerate(IDS)}
TPL = f'{ROOT}/experiments/stage1/layout_template_fold{{}}.png'
train = pd.read_csv(f'{ROOT}/data/train.csv').set_index('id')
LOCAL = bool(int(sys.argv[3])) if len(sys.argv) > 3 else True
_c = {}


def tpl(k):
    if k not in _c:
        t = LayoutTemplate.load(TPL.format(k)); _c[k] = (t, grid_line_mask(t.page))
    return _c[k]


def job(rid):
    t, grid = tpl(1 - FOLD[rid])
    fs = int(train.loc[int(rid), 'fs'])
    gt = pd.read_csv(f'{ROOT}/data/train/{rid}/{rid}.csv')
    rows = []
    for ty in TYPES:
        t0 = time.time()
        page, info = rectify(cv2.imread(f'{ROOT}/data/train/{rid}/{rid}-{ty}.png'), t, local=LOCAL)
        preds = project_limb_leads(read_page(page, fs, grid, info['valid']))
        rows.append(dict(record=rid, variant=ty, ok=info['ok'], inliers=info['inliers'],
                         ratio=record_linear_snr(gt, preds, fs), sec=time.time() - t0))
    return rows


if __name__ == '__main__':
    out = sys.argv[1]
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 30
    with Pool(6) as p:
        df = pd.DataFrame([r for rs in p.map(job, IDS[:n]) for r in rs])
    df.to_csv(out, index=False)
    db = lambda s: round(float(10 * np.log10(s.mean())), 2)
    print(f'ALL {db(df.ratio)} | w/o 0001 {db(df[df.variant != "0001"].ratio)} | failed {(~df.ok).sum()} | '
          f'{df.sec.mean():.1f} s/img | images below 0 dB: {(df.ratio < 1).sum()}/{len(df)}')
    g = df.groupby('variant').ratio
    print(pd.DataFrame({'dB': g.agg(db), 'median_img_dB': g.median().apply(lambda r: round(10 * np.log10(r), 1)),
                        'below0': g.apply(lambda s: int((s < 1).sum()))}).T.to_string())
