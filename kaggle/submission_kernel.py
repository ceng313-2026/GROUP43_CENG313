"""Kaggle late submission for GROUP43_CENG313 (Assignment 2 pipeline).

Runs inside a Kaggle notebook with internet OFF. It needs two inputs attached to the notebook:
  * the competition data (physionet-ecg-image-digitization);
  * our dataset "group43-ceng313-code" = this repository's src/ and models/ folders (see kaggle/README.md).
All the code is ours and lives in the repository; this file only wires it to the Kaggle paths.

The same file runs locally for a dry run: set ECG_COMP_DIR (a folder with test.csv and test/<id>.png),
ECG_CODE_DIR (the repository root) and ECG_OUT (where to write submission.parquet).
"""
import glob
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
import pandas as pd
from PIL import Image

cv2.setNumThreads(1)              # one OpenCV thread per worker process

INPUT = "/kaggle/input"
COMP = os.environ.get("ECG_COMP_DIR", f"{INPUT}/physionet-ecg-image-digitization")
OUT = os.environ.get("ECG_OUT", "/kaggle/working/submission.parquet")


def find(relative: str) -> str:
    """Path of a file of our code dataset, wherever Kaggle mounted it (the competition data is skipped)."""
    if os.environ.get("ECG_CODE_DIR"):
        path = os.path.join(os.environ["ECG_CODE_DIR"], relative)
        if os.path.exists(path):
            return path
    for root in sorted(glob.glob(f"{INPUT}/*")):
        if os.path.abspath(root) == os.path.abspath(COMP):
            continue
        hits = sorted(glob.glob(os.path.join(root, "**", relative), recursive=True))
        if hits:
            return hits[0]
    raise FileNotFoundError(f"{relative} not found: attach the group43-ceng313-code dataset to this notebook")


CODE = os.path.dirname(os.path.dirname(find("src/models.py")))
ROUTER_CSV, TRUST_JSON = find("models/router_features.csv"), find("models/trust_logistic.json")
print("code:", CODE, "| router table:", ROUTER_CSV, "| trust model:", TRUST_JSON, flush=True)
sys.path.insert(0, CODE)

from src.models import TrustModel, digitize, train_router   # noqa: E402
from src.utils import submission_frame                      # noqa: E402

router_tab = pd.read_csv(ROUTER_CSV)
ROUTER = train_router(router_tab.drop(columns=["record", "type", "route"]), router_tab.route)
TRUST = TrustModel(TRUST_JSON)
# exact file name -> path, built once (no prefix matching between ids)
IMAGES = {os.path.splitext(f)[0]: os.path.join(d, f)
          for d, _, files in os.walk(os.path.join(COMP, "test")) for f in files
          if f.lower().endswith((".png", ".jpg", ".jpeg"))}


def run_one(args):
    image_id, fs, n_rows = args
    path = IMAGES.get(image_id)
    if path is None:
        return image_id, {}, "missing"
    try:
        rgb = np.asarray(Image.open(path).convert("RGB"))
        preds, info = digitize(rgb, fs, n_rows, router=ROUTER, trust=TRUST)
        return image_id, {(image_id, lead): v for lead, v in preds.items()}, info.get("route")
    except Exception as e:                       # never lose the whole submission to one image
        return image_id, {}, f"error {e!r}"


if __name__ == "__main__":
    t0 = time.time()
    test = pd.read_csv(os.path.join(COMP, "test.csv"))
    test["id"] = test["id"].astype(str)
    jobs = [(image_id, int(g.fs.iloc[0]), dict(zip(g.lead, g.number_of_rows)))
            for image_id, g in test.groupby("id", sort=False)]
    preds, routes = {}, {}
    with ProcessPoolExecutor(max(1, os.cpu_count() or 1)) as ex:
        for image_id, p, route in ex.map(run_one, jobs):
            preds.update(p)
            routes[image_id] = route
    sub = submission_frame(test, preds)          # wrong length / NaN / missing -> zeros
    sub.to_parquet(OUT, index=False)
    print(f"{len(jobs)} images in {time.time() - t0:.0f} s; routes:", pd.Series(routes).value_counts().to_dict())
