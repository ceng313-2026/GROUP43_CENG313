"""End-to-end dry run of a Kaggle submission notebook on a fake /kaggle/input built from local
validation images, scored with the official metric.

Usage: fake_kaggle_dryrun.py NOTEBOOK.ipynb WORKDIR
Six validation images (types 0003, 0006, 0009, 0012, 0005, 0004 of the first six validation records)
play the hidden test set; template pages come from validation records 11-25 (not among the six)."""
import os, sys, shutil, subprocess
import numpy as np, pandas as pd

R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # repository root
sys.path.insert(0, R)
from src.metric import score, extract_lead_signal, LEADS

nb, W = sys.argv[1], sys.argv[2]
shutil.rmtree(W, ignore_errors=True)
comp = f'{W}/input/physionet-ecg-image-digitization'
os.makedirs(f'{comp}/test'); os.makedirs(f'{comp}/train')
train = pd.read_csv(f'{R}/data/train.csv').set_index('id')
val = open(f'{R}/data/split_val_ids.txt').read().split()[:30]
cases = list(zip(val[:7], ['0003', '0006', '0009', '0012', '0005', '0004', '0001']))
rows, samp, mapping = [], [], {}
for k, (rid, ty) in enumerate(cases):
    fid = str(900000 + k); mapping[fid] = (rid, ty); fs = int(train.loc[int(rid), 'fs'])
    os.symlink(f'{R}/data/train/{rid}/{rid}-{ty}.png', f'{comp}/test/{fid}.png')
    for L in LEADS:
        n = int(np.floor(fs * (10 if L == 'II' else 2.5)))
        rows.append(dict(id=fid, lead=L, fs=fs, number_of_rows=n))
        samp += [f'{fid}_{i}_{L}' for i in range(n)]
pd.DataFrame(rows).to_csv(f'{comp}/test.csv', index=False)
shutil.copy(f'{R}/data/train.csv', f'{comp}/train.csv')
pd.DataFrame({'id': samp, 'value': 0.0}).to_parquet(f'{comp}/sample_submission.parquet')
tpl_ids = val[10:25]
for rid in tpl_ids:
    os.makedirs(f'{comp}/train/{rid}')
    os.symlink(f'{R}/data/train/{rid}/{rid}-0001.png', f'{comp}/train/{rid}/{rid}-0001.png')
shutil.copy(nb, f'{W}/nb.ipynb')
env = dict(os.environ, ECG_INPUT_ROOT=f'{W}/input', ECG_TEMPLATE_IDS=','.join(tpl_ids))
subprocess.run([f'{os.path.dirname(sys.executable)}/jupyter', 'nbconvert', '--to', 'notebook', '--execute',
                'nb.ipynb', '--output', 'executed.ipynb'], cwd=W, env=env, check=True, capture_output=True)
test = pd.read_csv(f'{comp}/test.csv')
sol = []
for fid, (rid, ty) in mapping.items():
    gt = pd.read_csv(f'{R}/data/train/{rid}/{rid}.csv')
    for L in LEADS:
        n = int(test[(test.id == int(fid)) & (test.lead == L)].number_of_rows.iloc[0])
        g = extract_lead_signal(gt, L)[:n]
        sol.append(pd.DataFrame({'id': [f'{fid}_{i}_{L}' for i in range(len(g))], 'value': g, 'fs': int(train.loc[int(rid), 'fs'])}))
sub = pd.read_csv(f'{W}/submission.csv')
print('rows', len(sub), '/', len(samp), '| official score on the fake test images:', round(score(pd.concat(sol, ignore_index=True), sub, 'id'), 3))
