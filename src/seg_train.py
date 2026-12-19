"""Training of the trace segmentation model (runs on a Kaggle GPU kernel).

Data: rectified training pages from the tar shards made by src/dataset_build.py; labels drawn on
the fly from the ground-truth CSVs (src/labels.py). Each sample is a random crop of the signal area
(page rows 550-1700) with the same geometric jitter applied to image and label, plus photometric
noise. Loss: BCE (positive weight, the trace covers ~1% of pixels) + soft Dice, both masked to the
pixels that came from inside the original image; with the sparse column labels, BCE only.
"""
import io
import math
import os
import random
import tarfile
import time

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from .labels import lead_points, render_label, render_sparse
from .seg_model import TraceUNet, to_input

SIGNAL_Y0, SIGNAL_Y1 = 550, 1700


def load_shards(paths):
    """{name: bytes} for all members of the given tar shards."""
    data = {}
    for p in paths:
        with tarfile.open(p) as t:
            for m in t.getmembers():
                data[m.name] = t.extractfile(m).read()
    return data


class TraceDataset(torch.utils.data.Dataset):
    def __init__(self, blobs, items, comp_dir, fs_of, crop=(512, 1024), length=4000, thickness=3, seed=0,
                 label_mode="line"):
        """label_mode: 'line' (drawn polyline, src/labels.render_label) or 'sparse' (signal value per
        pixel column, src/labels.render_sparse)."""
        self.blobs, self.items, self.comp_dir, self.fs_of = blobs, items, comp_dir, fs_of
        self.crop, self.length, self.thickness, self.label_mode = crop, length, thickness, label_mode
        self._labels = {}
        self.rng = random.Random(seed)

    def __len__(self):
        return self.length

    def label(self, rid):
        if rid not in self._labels:
            gt = pd.read_csv(os.path.join(self.comp_dir, "train", rid, f"{rid}.csv"))
            fs = int(self.fs_of[rid])
            self._labels[rid] = (lead_points(gt, fs) if self.label_mode == "sparse"
                                 else render_label(gt, fs, thickness=self.thickness))
            if len(self._labels) > 64:                      # bounded cache per worker
                self._labels.pop(next(iter(self._labels)))
        return self._labels[rid]

    def __getitem__(self, _):
        rid, ty = self.items[random.randrange(len(self.items))]
        img = cv2.imdecode(np.frombuffer(self.blobs[f"{rid}-{ty}.jpg"], np.uint8), cv2.IMREAD_COLOR)
        valid = cv2.imdecode(np.frombuffer(self.blobs[f"{rid}-{ty}.valid.png"], np.uint8), cv2.IMREAD_GRAYSCALE) > 0
        lab = self.label(rid)
        ch, cw = self.crop
        # small geometric jitter shared by image, label and mask: shift, scale, rotation
        s = 1 + random.uniform(-0.01, 0.01)
        a = random.uniform(-0.3, 0.3)
        y0 = random.randint(SIGNAL_Y0 - 40, SIGNAL_Y1 - ch)
        x0 = random.randint(0, img.shape[1] - cw)
        cy, cx = y0 + ch / 2, x0 + cw / 2
        M = cv2.getRotationMatrix2D((cx, cy), a, s)
        M[:, 2] += [random.uniform(-3, 3) - x0, random.uniform(-3, 3) - y0]
        warp = lambda im, interp, bv: cv2.warpAffine(im, M, (cw, ch), flags=interp, borderMode=cv2.BORDER_CONSTANT, borderValue=bv)
        im = warp(img, cv2.INTER_LINEAR, (255, 255, 255))
        if self.label_mode == "sparse":
            lb = render_sparse(lab, (ch, cw), M)              # points mapped exactly, no resampling
        else:
            lb = np.stack([warp(l, cv2.INTER_NEAREST, 0) for l in lab])
        vm = warp(valid.astype(np.uint8), cv2.INTER_NEAREST, 0)
        im = photometric(im)
        x = to_input(im, y0, x0)
        return x, torch.from_numpy(lb.astype(np.float32)), torch.from_numpy(vm.astype(np.float32))[None]


def photometric(im):
    im = im.astype(np.float32)
    im = im * random.uniform(0.75, 1.25) + random.uniform(-25, 25)              # contrast / brightness
    if random.random() < 0.3:
        im = 255 * (np.clip(im, 0, 255) / 255) ** random.uniform(0.7, 1.4)    # gamma
    if random.random() < 0.3:
        k = random.choice([3, 5])
        im = cv2.GaussianBlur(im, (k, k), 0)
    if random.random() < 0.3:
        im = im + np.random.normal(0, random.uniform(2, 8), im.shape)
    im = np.clip(im, 0, 255).astype(np.uint8)
    if random.random() < 0.3:
        ok, enc = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, random.randint(40, 90)])
        im = cv2.imdecode(enc, cv2.IMREAD_COLOR)
    return im


def seg_loss(logits, target, mask, pos_weight=5.0):
    bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none",
                                             pos_weight=torch.tensor(pos_weight, device=logits.device))
    bce = (bce * mask).sum() / (mask.sum() * logits.shape[1] + 1)
    p = torch.sigmoid(logits) * mask
    inter = (p * target).sum((2, 3))
    dice = 1 - (2 * inter + 1) / (p.sum((2, 3)) + (target * mask).sum((2, 3)) + 1)
    return bce + dice.mean()


def sparse_loss(logits, target, mask, pos_weight=20.0):
    """Masked BCE only, for the sparse column labels (soft targets 1-f / f). Dice is left out: it
    rewards overlap of whole masks, and the label here is only 1-2 px per column."""
    bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none",
                                             pos_weight=torch.tensor(pos_weight, device=logits.device))
    return (bce * mask).sum() / (mask.sum() * logits.shape[1] + 1)


def train(blobs, items, comp_dir, fs_of, out_path, minutes=300, batch=8, lr=5e-4, workers=4,
          device="cuda", log_every=100, pretrained=True, steps=None, init=None, warmup=300, label_mode="line"):
    """init: optional path of a state dict to start from (fine-tuning a trained model).
    label_mode: 'line' (BCE + Dice on the drawn trace) or 'sparse' (BCE on the column labels)."""
    model = TraceUNet(pretrained=pretrained and init is None)
    if init:
        model.load_state_dict(torch.load(init, map_location="cpu"))
    model = model.to(device)
    ds = TraceDataset(blobs, items, comp_dir, fs_of, length=10 ** 9, label_mode=label_mode)
    loss_fn = sparse_loss if label_mode == "sparse" else seg_loss
    dl = torch.utils.data.DataLoader(ds, batch_size=batch, num_workers=workers, pin_memory=True, persistent_workers=workers > 0,
                                     worker_init_fn=lambda i: (random.seed(1000 + i), np.random.seed(1000 + i)))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scaler = torch.amp.GradScaler(enabled=device == "cuda")
    t0, step, hist = time.time(), 0, []
    budget = minutes * 60
    model.train()
    for x, y, m in dl:
        x, y, m = x.to(device, non_blocking=True), y.to(device, non_blocking=True), m.to(device, non_blocking=True)
        frac = min(1.0, (time.time() - t0) / budget) if steps is None else step / steps
        for g in opt.param_groups:                                         # warmup + cosine by elapsed time
            g["lr"] = lr * min(1.0, step / warmup + 0.01) * 0.5 * (1 + math.cos(math.pi * frac))
        with torch.autocast(device_type="cuda" if device == "cuda" else "cpu", dtype=torch.float16, enabled=device == "cuda"):
            loss = loss_fn(model(x).float(), y, m)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt); scaler.update()
        hist.append(loss.item()); step += 1
        if step % log_every == 0:
            print(f"step {step}  loss {np.mean(hist[-log_every:]):.4f}  {time.time() - t0:.0f} s", flush=True)
            torch.save(model.state_dict(), out_path)
        if frac >= 1.0 or (steps is not None and step >= steps):
            break
    torch.save(model.state_dict(), out_path)
    return model, hist
