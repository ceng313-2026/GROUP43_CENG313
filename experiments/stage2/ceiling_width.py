"""Ideal ceiling: GT sampled once per output column (width factor k x 196.85 px/s), y rounded to
1/q px, then back to fs. Linear vs Fourier reconstruction. 30 val records."""
import sys, numpy as np, pandas as pd
sys.path.insert(0, ".")
from scipy.signal import resample
from src.metric import record_linear_snr, extract_lead_signal, LEADS
from src.data import load_val_ids
from src.layout import PX_PER_S, PX_PER_MV
tr = pd.read_csv("data/train.csv"); fs_of = dict(zip(tr.id.astype(str), tr.fs.astype(int)))
ids = [str(i) for i in load_val_ids(30)]
def recon(sig, fs, k, mode, q):
    n = len(sig); m = int(round(n / fs * PX_PER_S * k))
    col = resample(sig, m) if mode == "fourier" else np.interp(np.arange(m) * n / m, np.arange(n), sig)
    col = np.round(col * PX_PER_MV * q) / (PX_PER_MV * q)          # vertical precision 1/q px
    return resample(col, n) if mode == "fourier" else np.interp(np.arange(n), np.arange(m) * n / m, col)
res = {}
for k in (1, 2, 2.5):
    for mode in ("linear", "fourier"):
        for q in (1, 10):
            r = []
            for rid in ids:
                gt = pd.read_csv(f"data/train/{rid}/{rid}.csv"); fs = fs_of[rid]
                preds = {}
                for lead in LEADS:
                    s = extract_lead_signal(gt, lead)
                    if len(s): preds[lead] = recon(np.asarray(s, float), fs, k, mode, q)
                r.append(record_linear_snr(gt, preds, fs))
            res[(k, mode, q)] = 10 * np.log10(np.mean(r))
            print(f"width x{k}  {mode:8s} y-step 1/{q} px: {res[(k,mode,q)]:.2f} dB", flush=True)
