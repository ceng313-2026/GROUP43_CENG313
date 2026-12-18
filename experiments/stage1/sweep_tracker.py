"""Small sweep of the tracker's skip cost and centre weight (6 records x 9 types).
Settings are read at import so that the pool workers (spawned, not forked) see them too."""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # repository root
sys.path.insert(0, ROOT); sys.path.insert(0, f'{ROOT}/experiments/stage1')
import src.template_reader as tr
SKIP, CW = float(os.environ['SKIP']), float(os.environ['CW'])
d = list(tr.track_cell.__defaults__)   # (y_max, prior_w, centre_w, skip_cost, max_runs)
d[2], d[3] = CW, SKIP
tr.track_cell.__defaults__ = tuple(d)
import eval_reader
eval_reader.read_page = tr.read_page
if __name__ == '__main__':
    import numpy as np, pandas as pd
    from multiprocessing import Pool
    with Pool(6) as p:
        df = pd.DataFrame([r for rs in p.map(eval_reader.job, eval_reader.IDS[:6]) for r in rs])
    db = lambda s: round(float(10 * np.log10(s.mean())), 2)
    print(f'skip={SKIP} cw={CW}: ALL {db(df.ratio)} | w/o 0001 {db(df[df.variant != "0001"].ratio)} | 0001 {db(df[df.variant == "0001"].ratio)} | <0dB {(df.ratio < 1).sum()}')
