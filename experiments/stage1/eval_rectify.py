"""Stage 1 evaluation of src/rectify.py on the 30 validation records x 9 image types (270 images).

Per image and per rectification setting:
  hit      share of ground-truth samples on ink (+-3 px) after rectification
  ceiling  SNR of a GT-guided ideal reader (ink centroid within +-8 px of the true y), i.e. what
           is still lost to geometry alone.
Median template, 2-fold: records are split in two halves; each half is scored with the template built
from the clean pages of the OTHER half (+ record 1006867983, the only other local record with images),
so no record is ever rectified onto a template that contains its own page."""
import sys, os, time
import numpy as np, pandas as pd, cv2
from multiprocessing import Pool

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # repository root
sys.path.insert(0, ROOT)
sys.path.insert(0, f'{ROOT}/experiments/pseudo_labels')
from src.rectify import LayoutTemplate, rectify, default_template_paths
from src.data import load_val_ids
from src.metric import record_linear_snr
from align_feasibility import ink_adaptive, gt_points, hit, train
from geometry_ceiling import predict

TYPES = ['0001', '0003', '0004', '0005', '0006', '0009', '0010', '0011', '0012']
TPL_PATH = f'{ROOT}/experiments/stage1/layout_template_fold{{}}.png'
IDS = [str(i) for i in load_val_ids(30)]
FOLD = {r: i % 2 for i, r in enumerate(IDS)}   # module level: workers are not forked on Python 3.14
SETTINGS = {'single_global': ('single', False), 'median_global': ('median', False), 'median_local': ('median', True)}
_tpls = {}


def tpl(kind, rid):
    key = kind if kind == 'single' else (kind, FOLD[rid])
    if key not in _tpls:
        if kind == 'single':
            _tpls[key] = LayoutTemplate(cv2.imread(f'{ROOT}/data/train/1006867983/1006867983-0001.png'))
        else:
            _tpls[key] = LayoutTemplate.load(TPL_PATH.format(1 - FOLD[rid]))
    return _tpls[key]


def job(rid):
    fs = int(train.loc[int(rid), 'fs'])
    gt = pd.read_csv(f'{ROOT}/data/train/{rid}/{rid}.csv')
    x, y = gt_points(rid, fs)
    rows = []
    for t in TYPES:
        img = cv2.imread(f'{ROOT}/data/train/{rid}/{rid}-{t}.png')
        for name, (kind, local) in SETTINGS.items():
            t0 = time.time()
            out, info = rectify(img, tpl(kind, rid), local=local)
            dt = time.time() - t0
            ink = ink_adaptive(out)
            rows.append(dict(record=rid, variant=t, setting=name, ok=info['ok'], inliers=info['inliers'],
                             local_shift=info['local_shift_px'], sec=dt, hit=hit(ink, x, y),
                             ceiling=record_linear_snr(gt, predict(ink, gt, fs), fs)))
    return rows


if __name__ == '__main__':
    ids = IDS
    for k in (0, 1):
        if not os.path.exists(TPL_PATH.format(k)):
            fold_ids = ids[k::2] + ['1006867983']
            LayoutTemplate.from_clean_pages(default_template_paths(f'{ROOT}/data/train', fold_ids)).save(TPL_PATH.format(k))
    with Pool(6) as p:
        df = pd.DataFrame([r for rs in p.map(job, ids) for r in rs])
    df.to_csv(f'{ROOT}/experiments/stage1/eval_rectify.csv', index=False)
    db = lambda s: round(float(10 * np.log10(s.mean())), 2)
    print('failed:', (~df.ok).groupby(df.setting).sum().to_dict())
    print('sec/image:', df.groupby('setting').sec.mean().round(2).to_dict())
    print('\nceiling dB (mean of linear SNR):')
    t = df.pivot_table(index='variant', columns='setting', values='ceiling', aggfunc=db)
    t.loc['ALL'] = df.groupby('setting').ceiling.agg(db)
    t.loc['ALL w/o 0001'] = df[df.variant != '0001'].groupby('setting').ceiling.agg(db)
    print(t[list(SETTINGS)].to_string())
    print('\nmedian hit rate:')
    print(df.pivot_table(index='variant', columns='setting', values='hit', aggfunc='median')[list(SETTINGS)].round(3).to_string())
