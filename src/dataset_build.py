"""Build the segmentation training set (run on Kaggle, where the full training data is mounted).

For every training record and image type: rectify the image twice (onto the record's own clean page
and onto the shared layout template used at test time), keep the version whose automatic label fits
the ink better, drop images whose label still fits badly (noisy labels), and store the rectified page
as JPEG plus the validity mask as PNG in tar shards. Labels are not stored: they are drawn from the
ground-truth CSV at training time (src/labels.py).
"""
import io
import json
import os
import tarfile
import time

import cv2
import numpy as np
import pandas as pd

from .labels import label_agreement, render_label
from .rectify import LayoutTemplate, rectify

TYPES_ALL = ("0001", "0003", "0004", "0005", "0006", "0009", "0010", "0011", "0012")


def process_record(args):
    """Returns (list of (name, bytes) files, list of meta rows) for one record."""
    comp_dir, rid, fs, types, shared_page, grid_lines, min_agree, jpeg_q, templates = args
    files, meta = [], []
    try:
        gt = pd.read_csv(os.path.join(comp_dir, "train", rid, f"{rid}.csv"))
        own = cv2.imread(os.path.join(comp_dir, "train", rid, f"{rid}-0001.png"), cv2.IMREAD_COLOR)
        lab1 = render_label(gt, fs, thickness=1)
        own_tpl = LayoutTemplate(own)
        shared_tpl = LayoutTemplate(shared_page) if "shared" in templates else None
    except Exception as e:  # noqa: BLE001
        return files, [dict(record=rid, variant="*", kept=False, reason=f"load: {e}")]
    for ty in types:
        t0 = time.time()
        row = dict(record=rid, variant=ty, fs=fs)
        try:
            if ty == "0001":
                page, valid, agree, src = own, np.ones(own.shape[:2], bool), 1.0, "own"
            else:
                img = cv2.imread(os.path.join(comp_dir, "train", rid, f"{rid}-{ty}.png"), cv2.IMREAD_COLOR)
                cands = []
                for name, tpl in ((n, t) for n, t in (("own", own_tpl), ("shared", shared_tpl)) if n in templates):
                    p, info = rectify(img, tpl)
                    if info["ok"]:
                        cands.append((label_agreement(p, lab1, grid_lines), name, p, info["valid"]))
                if not cands:
                    row.update(kept=False, reason="no homography"); meta.append(row); continue
                agree, src, page, valid = max(cands, key=lambda c: c[0])
                row.update(agree_own=next((c[0] for c in cands if c[1] == "own"), np.nan),
                           agree_shared=next((c[0] for c in cands if c[1] == "shared"), np.nan))
            row.update(agree=agree, source=src)
            if agree < min_agree:
                row.update(kept=False, reason="label does not fit"); meta.append(row); continue
            ok1, jpg = cv2.imencode(".jpg", page, [cv2.IMWRITE_JPEG_QUALITY, jpeg_q])
            ok2, png = cv2.imencode(".png", valid.astype(np.uint8) * 255)
            files.append((f"{rid}-{ty}.jpg", jpg.tobytes()))
            files.append((f"{rid}-{ty}.valid.png", png.tobytes()))
            row.update(kept=True, sec=time.time() - t0)
        except Exception as e:  # noqa: BLE001
            row.update(kept=False, reason=f"{type(e).__name__}: {e}")
        meta.append(row)
    return files, meta


class ShardWriter:
    def __init__(self, out_dir, prefix="shard", per_shard=600):
        self.out_dir, self.prefix, self.per_shard = out_dir, prefix, per_shard
        self.n, self.k, self.tar = 0, 0, None

    def add(self, name, data):
        if self.tar is None or self.n >= self.per_shard:
            if self.tar is not None:
                self.tar.close()
            self.tar = tarfile.open(os.path.join(self.out_dir, f"{self.prefix}_{self.k:03d}.tar"), "w")
            self.k += 1; self.n = 0
        ti = tarfile.TarInfo(name); ti.size = len(data)
        self.tar.addfile(ti, io.BytesIO(data))
        if name.endswith(".jpg"):
            self.n += 1

    def close(self):
        if self.tar is not None:
            self.tar.close()


def build(comp_dir, record_ids, fs_of, out_dir, shared_page, grid_lines, types=TYPES_ALL,
          min_agree=0.75, jpeg_q=90, workers=4, time_budget_s=10.5 * 3600, log_every=20,
          templates=("own", "shared")):
    """templates: rectify onto the record's own clean page ('own'), the shared layout ('shared'), or
    both and keep the better fit (twice the time; 'own' won 83% of the time in the first build)."""
    import multiprocessing as mp
    os.makedirs(out_dir, exist_ok=True)
    writer, meta, t0 = ShardWriter(out_dir), [], time.time()
    cv2.setNumThreads(1)          # one process per core: OpenCV's own threads would only compete
    jobs = [(comp_dir, str(r), int(fs_of[str(r)]), types, shared_page, grid_lines, min_agree, jpeg_q, templates)
            for r in record_ids]
    with mp.get_context("fork").Pool(workers) as pool:
        for k, (files, rows) in enumerate(pool.imap(process_record, jobs), 1):
            for name, data in files:
                writer.add(name, data)
            meta += rows
            if k % log_every == 0 or k == len(jobs):
                kept = sum(r.get("kept", False) for r in meta)
                print(f"{k}/{len(jobs)} records, {kept} images kept, {time.time() - t0:.0f} s", flush=True)
                pd.DataFrame(meta).to_csv(os.path.join(out_dir, "meta.csv"), index=False)
            if time.time() - t0 > time_budget_s:
                print("time budget reached, stopping", flush=True)
                pool.terminate()
                break
    writer.close()
    df = pd.DataFrame(meta)
    df.to_csv(os.path.join(out_dir, "meta.csv"), index=False)
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump({"records": int(df.record.nunique()), "kept": int(df.kept.sum()),
                   "seconds": time.time() - t0}, f)
    return df
