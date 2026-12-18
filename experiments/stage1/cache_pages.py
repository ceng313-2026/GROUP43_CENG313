"""Rectify the 270 validation images once (2-fold median template, as in eval_reader.py) and cache
the rectified page (PNG) + validity mask (PNG), so reader changes can be evaluated quickly.
Cache: experiments/stage1/cache_pages/  (derived from competition images: never commit it)."""
import os, sys
import cv2
from multiprocessing import Pool
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # repository root
sys.path.insert(0, ROOT); sys.path.insert(0, f'{ROOT}/experiments/stage1')
from eval_reader import IDS, FOLD, tpl, TYPES
from src.rectify import rectify

OUT = f'{ROOT}/experiments/stage1/cache_pages'


def job(rid):
    t, _ = tpl(1 - FOLD[rid])
    for ty in TYPES:
        p = f'{OUT}/{rid}-{ty}.png'
        if os.path.exists(p):
            continue
        page, info = rectify(cv2.imread(f'{ROOT}/data/train/{rid}/{rid}-{ty}.png'), t)
        cv2.imwrite(f'{OUT}/{rid}-{ty}.valid.png', info['valid'].astype('uint8') * 255)
        cv2.imwrite(p, page)
    return rid


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    with Pool(6) as pool:
        for r in pool.imap_unordered(job, IDS):
            print(r, flush=True)
