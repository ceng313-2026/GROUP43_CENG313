"""Per-lead SNR of rectify + template reader for chosen image types (diagnostic)."""
import sys, os
import numpy as np, pandas as pd, cv2
from multiprocessing import Pool
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # repository root
sys.path.insert(0, ROOT); sys.path.insert(0, f'{ROOT}/experiments/stage1')
from eval_reader import IDS, FOLD, tpl, train
from src.rectify import rectify
from src.template_reader import read_page
from src.metric import LEADS, extract_lead_signal, align_signals
TYPES = sys.argv[1].split(',')

def job(rid):
    t, grid = tpl(1 - FOLD[rid]); fs = int(train.loc[int(rid), 'fs'])
    gt = pd.read_csv(f'{ROOT}/data/train/{rid}/{rid}.csv'); rows = []
    for ty in TYPES:
        page, info = rectify(cv2.imread(f'{ROOT}/data/train/{rid}/{rid}-{ty}.png'), t)
        p = read_page(page, fs, grid, info['valid'])
        for L in LEADS:
            lab = extract_lead_signal(gt, L); al = align_signals(lab, p[L].copy(), int(fs * .2)); al[~np.isfinite(al)] = 0
            rows.append(dict(record=rid, variant=ty, lead=L, sig=np.sum(lab**2), noi=np.sum((lab - al)**2),
                             gain=float(np.dot(al - al.mean(), lab - lab.mean()) / (np.dot(al - al.mean(), al - al.mean()) + 1e-9))))
    return rows

if __name__ == '__main__':
    with Pool(6) as p:
        df = pd.DataFrame([r for rs in p.map(job, IDS[:int(sys.argv[2])]) for r in rs])
    df['db'] = 10 * np.log10(df.sig / df.noi)
    df.to_csv(f'{ROOT}/experiments/stage1/perlead_{sys.argv[1].replace(",", "_")}.csv', index=False)
    print(df.pivot_table(index='lead', columns='variant', values='db', aggfunc='median').round(1).loc[LEADS].to_string())
    print('median optimal gain', df.groupby('variant').gain.median().round(3).to_dict())
    print('share of noise per lead (all types):', (df.groupby('lead').noi.sum() / df.noi.sum()).round(2)[LEADS].to_dict())
