"""Run the trained trace U-Net once on the 270 cached validation pages (experiments/stage1/cache_pages,
records never used for training) and cache the per-row probabilities as uint8 (0-255), so decoding
changes can be evaluated without re-running the network.
Cache: experiments/stage2/cache_probs/  (derived data: never commit it).
Usage: [PROBS_DIR=...] [LOGITS=1] cache_probs.py [WEIGHTS]
LOGITS=1 stores the logit (0.1 steps, +100 offset) instead of the probability: high thresholds need it.   (default kaggle/train_out/trace_unet.pt)"""
import glob, os, sys, time
import cv2
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # repository root
sys.path.insert(0, ROOT)
from src.seg_model import TraceUNet, predict_page

PAGES = os.environ.get('PAGES_DIR', f'{ROOT}/experiments/stage1/cache_pages')
OUT = os.environ.get('PROBS_DIR', f'{ROOT}/experiments/stage2/cache_probs')
SHIFT = tuple(int(v) for v in os.environ.get('SHIFT', '0,0').split(','))   # (dy, dx) test-time shift, see predict_page

if __name__ == '__main__':
    torch.set_num_threads(12)
    weights = sys.argv[1] if len(sys.argv) > 1 else f'{ROOT}/kaggle/train_out/trace_unet.pt'
    os.makedirs(OUT, exist_ok=True)
    model = TraceUNet(pretrained=False)
    model.load_state_dict(torch.load(weights, map_location='cpu'))
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    model.to(dev).eval()
    paths = sorted(p for p in glob.glob(f'{PAGES}/*.png') if not p.endswith('.valid.png'))
    t0 = time.time()
    for k, p in enumerate(paths, 1):
        out = f'{OUT}/{os.path.basename(p)[:-4]}.npz'
        if os.path.exists(out):
            continue
        prob = predict_page(model, cv2.imread(p, cv2.IMREAD_COLOR), device=dev, shift=SHIFT)
        if os.environ.get('LOGITS'):        # logit in 0.1 steps, offset 100: covers -10 .. +15.5
            p = np.clip(prob.astype(np.float64), 1e-12, 1 - 1e-12)
            q = np.clip(np.round(np.log(p / (1 - p)) * 10) + 100, 0, 255).astype(np.uint8)
            np.savez_compressed(out, logit_q=q)
        else:
            np.savez_compressed(out, prob=np.round(prob * 255).astype(np.uint8))
        if k % 10 == 0:
            print(f'{k}/{len(paths)} {time.time() - t0:.0f} s', flush=True)
