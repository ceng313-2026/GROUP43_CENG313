"""Where is the error of 'centre + projection' on real images? Per lead instance on cached pages:
SNR, share of the noise, and whether the error is a gross failure (lead < 0 dB) or spread out."""
import os, sys
import numpy as np, pandas as pd, cv2
from multiprocessing import Pool
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # repository root
sys.path.insert(0, ROOT); sys.path.insert(0, f'{ROOT}/experiments/stage1')
from eval_reader import IDS, FOLD, tpl, TYPES, train
from src.template_reader import read_page
from src.postprocess import project_limb_leads
from src.metric import LEADS, extract_lead_signal, align_signals
CACHE = f'{ROOT}/experiments/stage1/cache_pages'

def job(rid):
    _, grid = tpl(1 - FOLD[rid]); fs = int(train.loc[int(rid), 'fs'])
    gt = pd.read_csv(f'{ROOT}/data/train/{rid}/{rid}.csv'); rows = []
    for ty in TYPES:
        page = cv2.imread(f'{CACHE}/{rid}-{ty}.png'); valid = cv2.imread(f'{CACHE}/{rid}-{ty}.valid.png', 0) > 0
        p = project_limb_leads(read_page(page, fs, grid, valid))
        for L in LEADS:
            lab = extract_lead_signal(gt, L); al = align_signals(lab, np.asarray(p[L], float).copy(), int(fs * .2))
            al[~np.isfinite(al)] = 0; e = lab - al
            se = np.sort(e ** 2)[::-1]
            rows.append(dict(record=rid, variant=ty, lead=L, sig=float(np.sum(lab ** 2)), noi=float(np.sum(e ** 2)),
                             top5=float(se[:len(se) // 20].sum() / (se.sum() + 1e-12))))
    return rows

if __name__ == '__main__':
    with Pool(6) as pool:
        df = pd.DataFrame([r for rs in pool.map(job, IDS) for r in rs])
    df['db'] = 10 * np.log10(df.sig / df.noi)
    df.to_csv(f'{ROOT}/experiments/stage1/diag_errors.csv', index=False)
    real = df[df.variant != '0001']
    # image-level: what if the failed leads (<0 dB) were perfect? -> upper bound of fixing gross failures
    def img_db(d):
        r = d.groupby(['record', 'variant']).apply(lambda g: g.sig.sum() / g.noi.sum(), include_groups=False)
        return round(10 * np.log10(r.mean()), 2)
    print('real images: score', img_db(real))
    for thr in (0, 5):
        fixed = real.copy(); m = fixed.db < thr
        fixed.loc[m, 'noi'] = fixed.loc[m, 'sig'] / 10 ** (np.median(real.db) / 10)
        print(f'  if leads < {thr} dB were read at the median lead quality: {img_db(fixed)}  ({m.mean():.1%} of lead instances, {real[m].noi.sum() / real.noi.sum():.0%} of noise)')
    print('median lead dB by type:', real.groupby('variant').db.median().round(1).to_dict())
    print('noise share by lead:', (real.groupby('lead').noi.sum() / real.noi.sum()).round(2)[LEADS].to_dict())
    print('share of noise in worst 5% samples (median over lead instances):', round(real.top5.median(), 2))
