"""Ceiling of the sparse column label: render it from GT, turn it into the logits a calibrated
model (pos_weight 20) would give, read it back with decode='colcentroid'."""
import sys, os, numpy as np, pandas as pd
sys.path.insert(0, ".")
import src.template_reader as tr
from src.labels import lead_points, render_sparse
from src.metric import record_linear_snr
from src.data import load_val_ids
fs_of = {str(a): int(b) for a, b in pd.read_csv("data/train.csv")[["id", "fs"]].values}
for mode in ("linear", "fourier"):
    tr.RESAMPLE = mode
    r = []
    for rid in [str(i) for i in load_val_ids(30)]:
        gt = pd.read_csv(f"data/train/{rid}/{rid}.csv"); fs = fs_of[rid]
        lab = render_sparse(lead_points(gt, fs), (1700, 2200))
        t = np.clip(lab, 1e-6, 1 - 1e-6)
        logit = np.log(20 * t / (1 - t))
        preds = tr.read_page(None, fs, row_scores=logit, decode="colcentroid", score_zero=0.0)
        r.append(record_linear_snr(gt, preds, fs))
    print(mode, round(10 * np.log10(np.mean(r)), 2), "dB", flush=True)
