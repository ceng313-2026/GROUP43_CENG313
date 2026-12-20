"""Reader upgrades for the sparse-label U-Net (model 3), on the 270 cached validation pages
(experiments/stage1/cache_pages + experiments/stage2/cache_logits_sparse, from cache_probs.py with LOGITS=1).
Official per-image SNR. Every variant reads 'colcentroid' at the submission's logit threshold (-2).

Variants
  base          the submission reader (plain logit maximum per column)
  track{p}      Viterbi over the 3 strongest peaks per column, jump penalty p logits per px
  jump{m}       base + drop columns more than m px from the median of their 9 neighbours
  ...+fuse{w}   lead II fusion: the first 2.5 s of the rhythm strip averaged with the short lead-II
                cell, weights w (short) : 1 (strip). Idea adapted from the 1st-3rd place write-ups.
Usage: [ONLY=base,track0.1] eval_tracking.py [OUT_CSV]"""
import os, sys
from multiprocessing import get_context
import cv2
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # repository root
sys.path.insert(0, ROOT); sys.path.insert(0, f'{ROOT}/experiments/stage1')
from eval_reader import IDS, TYPES
from src.metric import record_linear_snr
from src.template_reader import read_page
from src.postprocess import fuse_lead_ii

PAGES = os.environ.get('PAGES_DIR', f'{ROOT}/experiments/stage1/cache_pages')
PROBS = os.environ.get('PROBS_DIR', f'{ROOT}/experiments/stage2/cache_logits_sparse')
THR = -2.0
READERS = {'base': {}, 'track0.005': dict(track=0.005), 'track0.01': dict(track=0.01), 'track0.02k5': dict(track=0.02, k_peaks=5), 'track0.03': dict(track=0.03), 'track0.02': dict(track=0.02), 'track0.05': dict(track=0.05), 'track0.1': dict(track=0.1),
           'track0.2': dict(track=0.2), 'track0.5': dict(track=0.5), 'jump8': dict(max_jump=8), 'jump15': dict(max_jump=15)}
FUSE = (0.5, 1.0, 1.35, 2.0)
if os.environ.get('ONLY'):
    READERS = {k: v for k, v in READERS.items() if k in os.environ['ONLY'].split(',')}


def job(args):
    rid, ty, fs = args
    page = cv2.imread(f'{PAGES}/{rid}-{ty}.png', cv2.IMREAD_COLOR)
    valid = cv2.imread(f'{PAGES}/{rid}-{ty}.valid.png', cv2.IMREAD_GRAYSCALE) > 0
    logit = (np.load(f'{PROBS}/{rid}-{ty}.npz')['logit_q'].astype(np.float32) - 100) / 10
    gt = pd.read_csv(f'{ROOT}/data/train/{rid}/{rid}.csv')
    row = dict(record=rid, variant=ty)
    for name, kw in READERS.items():
        p = read_page(page, fs, valid=valid, row_scores=logit, decode='colcentroid', score_zero=THR,
                      resample='linear', col_kwargs=kw)
        row[name] = record_linear_snr(gt, p, fs)
        for w in FUSE:
            row[f'{name}+fuse{w}'] = record_linear_snr(gt, fuse_lead_ii(p, w), fs)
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
    jobs = [(r, t, int(fs_of[r])) for r in IDS for t in TYPES if os.path.exists(f'{PROBS}/{r}-{t}.npz')]
    with get_context('fork').Pool(int(os.environ.get('WORKERS', '4'))) as pool:
        df = pd.DataFrame(pool.map(job, jobs))
    out = sys.argv[1] if len(sys.argv) > 1 else f'{ROOT}/experiments/stage2/eval_tracking.csv'
    df.to_csv(out, index=False)
    pd.set_option('display.width', 250); pd.set_option('display.max_columns', 60)
    print(len(df), 'images'); print(table(df).T)
