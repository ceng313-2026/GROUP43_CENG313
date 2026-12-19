"""Evaluate the segmentation model inside the full pipeline on validation records (official metric).

Per image: rectify with the shared template (as at test time) -> model probabilities -> per-row
masks -> template reader (several mask thresholds and column decodes). The classical ink-mask reader runs on the same
rectified page, so both readers are compared on identical input.
"""
import os
import time

import cv2
import numpy as np
import pandas as pd

from .metric import record_linear_snr
from .postprocess import project_limb_leads
from .rectify import rectify
from .seg_model import predict_page
from .template_reader import read_page

TYPES_ALL = ("0001", "0003", "0004", "0005", "0006", "0009", "0010", "0011", "0012")


_TPL = None   # set before the pool forks: the template holds an OpenCV SIFT object, which cannot be pickled


def _rectify_job(args):
    comp_dir, rid, ty = args
    img = cv2.imread(os.path.join(comp_dir, "train", rid, f"{rid}-{ty}.png"), cv2.IMREAD_COLOR)
    page, info = rectify(img, _TPL)
    return rid, ty, page, info["valid"]


def evaluate(model, comp_dir, record_ids, fs_of, tpl, grid_lines, types=TYPES_ALL, thresholds=(0.5,),
             device="cuda", workers=4, out_csv=None, decodes=("centre", "extent"), col_thr=-2.0):
    import multiprocessing as mp
    global _TPL
    _TPL = tpl
    jobs = [(comp_dir, str(r), t) for r in record_ids for t in types]
    gts = {}
    rows, t0 = [], time.time()
    model.eval()
    with mp.get_context("fork").Pool(workers) as pool:
        for k, (rid, ty, page, valid) in enumerate(pool.imap(_rectify_job, jobs), 1):
            if rid not in gts:
                gts[rid] = pd.read_csv(os.path.join(comp_dir, "train", rid, f"{rid}.csv"))
            gt, fs = gts[rid], int(fs_of[rid])
            row = dict(record=rid, variant=ty)
            # with and without the limb-lead projection: on Kaggle it cost 0.12 dB although it helped locally
            c = read_page(page, fs, grid_lines, valid)
            row["classical"] = record_linear_snr(gt, c, fs)
            row["classical+proj"] = record_linear_snr(gt, project_limb_leads(c), fs)
            logit = predict_page(model, page, device=device, logits=True)
            for dec in decodes:
                if dec == "colcentroid":                     # model trained on sparse column labels
                    for rs in ("linear", "fourier"):
                        p = read_page(page, fs, valid=valid, row_scores=logit, decode=dec, resample=rs,
                                      score_zero=col_thr)   # same logit threshold as the submission
                        row[f"unet_colcentroid_{rs}"] = record_linear_snr(gt, p, fs)
                    continue
                for thr in thresholds:
                    p = read_page(page, fs, valid=valid, row_masks=1 / (1 + np.exp(-logit)) > thr, decode=dec)
                    row[f"unet_t{thr}_{dec}"] = record_linear_snr(gt, p, fs)
            rows.append(row)
            if k % 50 == 0 or k == len(jobs):
                print(f"eval {k}/{len(jobs)} {time.time() - t0:.0f} s", flush=True)
                if out_csv:
                    pd.DataFrame(rows).to_csv(out_csv, index=False)
    df = pd.DataFrame(rows)
    if out_csv:
        df.to_csv(out_csv, index=False)
    return df


def summary(df):
    db = lambda s: round(float(10 * np.log10(s.mean())), 2)
    cols = [c for c in df.columns if c not in ("record", "variant")]
    t = df.groupby("variant")[cols].agg(db)
    t.loc["ALL"] = df[cols].agg(db)
    t.loc["ALL w/o 0001"] = df[df.variant != "0001"][cols].agg(db)
    return t
