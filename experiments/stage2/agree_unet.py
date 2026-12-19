"""Is a low label agreement (ink mask vs label) a bad label or just a faint photo?
On the cached validation pages: classical agreement vs agreement measured on the U-Net mask
(p>0.5 of any row), next to the U-Net reading score (eval_decode3.csv, t0.95 extent)."""
import os, sys
import cv2, numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # repository root
sys.path.insert(0, ROOT); sys.path.insert(0, f'{ROOT}/experiments/stage1')
from eval_reader import IDS, TYPES
from src.labels import render_label, label_agreement
from src.template_reader import grid_line_mask

train = pd.read_csv(f'{ROOT}/data/train.csv'); train['id'] = train['id'].astype(str); fs_of = dict(zip(train.id, train.fs))
grid = grid_line_mask(cv2.imread(f'{ROOT}/data/train/{IDS[0]}/{IDS[0]}-0001.png'))
sc = pd.read_csv(f'{ROOT}/experiments/stage2/eval_decode3.csv', dtype={'record': str, 'variant': str}).set_index(['record', 'variant'])
rows = []
for r in IDS:
    lab = render_label(pd.read_csv(f'{ROOT}/data/train/{r}/{r}.csv'), int(fs_of[r]), thickness=1)
    m = lab.any(0)
    for t in TYPES[1:]:
        page = cv2.imread(f'{ROOT}/experiments/stage1/cache_pages/{r}-{t}.png')
        prob = np.load(f'{ROOT}/experiments/stage2/cache_probs/{r}-{t}.npz')['prob'].max(0) >= 128
        u = cv2.dilate(prob.astype(np.uint8), np.ones((5, 1), np.uint8)) > 0
        rows.append(dict(record=r, variant=t, agree_ink=label_agreement(page, lab, grid), agree_unet=float(u[m].mean()),
                         snr=sc.loc[(r, t), 't0.95_extent']))
df = pd.DataFrame(rows)
df['db'] = 10 * np.log10(df.snr)
pd.set_option('display.width', 200)
print(df.groupby('variant')[['agree_ink', 'agree_unet', 'db']].median().round(3))
low = df[df.agree_ink < 0.75]
print('ink<0.75:', len(low), 'of', len(df)); print(low[['variant', 'agree_ink', 'agree_unet', 'db']].round(2).sort_values('agree_ink').to_string())
print(df[['agree_ink', 'agree_unet', 'db']].corr().round(2))
