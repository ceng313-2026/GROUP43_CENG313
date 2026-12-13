"""Models and their evaluation on records with ground truth.

Assignment 1 (baselines, rule-based, nothing to train):
  * all zeros     predict 0 mV for every sample (the floor of the metric);
  * classical CV  read the trace from the image with image processing only
                  (the implementation is in baseline_cv.py).
Assignment 2 (our pipeline, bottom of this file):
  route -> rectify (rectify.py) -> read (reader.py) -> repair (physics.py) -> trust model,
  where the router and the trust model are the two small learned parts.

The evaluate_* functions score a model on a list of record ids with the
official metric, so both assignments use the same code for their numbers.
"""
import numpy as np
import pandas as pd

from .data import ROOT, extract_lead_signal, load_record_gt
from .metric import LEADS, MAX_TIME_SHIFT, align_signals, competition_score_from_linear, compute_power, record_linear_snr
from .baseline_cv import digitize_image, run_validation

IMAGE_TYPES = ("0001", "0003", "0004", "0005", "0006", "0009", "0010", "0011", "0012")


# ----------------------------------------------------------------------------
# Baseline 1: all zeros
# ----------------------------------------------------------------------------

def predict_zeros(gt: pd.DataFrame) -> dict:
    """A flat 0 mV line for every lead, as long as that lead's true series."""
    return {lead: np.zeros(len(extract_lead_signal(gt, lead))) for lead in LEADS}


def evaluate_zeros(record_ids, data_dir=ROOT / "data") -> pd.DataFrame:
    """Score the all-zeros prediction. One row per record: record, ratio (linear SNR), db."""
    fs_of = _sampling_rates(data_dir)
    rows = []
    for rec in record_ids:
        gt = load_record_gt(str(data_dir), rec)
        ratio = record_linear_snr(gt, predict_zeros(gt), fs_of[int(rec)])
        rows.append({"record": int(rec), "ratio": ratio, "db": 10 * np.log10(max(ratio, 1e-12))})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------
# Baseline 2: classical computer vision
# ----------------------------------------------------------------------------

def predict_classical_cv(img_rgb: np.ndarray, fs: int):
    """Digitize one RGB image. Returns ({lead: mV array}, status per lead),
    or (None, reason) when no grid or no signal rows are found."""
    return digitize_image(img_rgb, fs)


def evaluate_classical_cv(record_ids, image_types=IMAGE_TYPES, out_csv="cv_scores.csv",
                          verbose=False) -> pd.DataFrame:
    """Run the classical CV baseline on every available image of the records.

    One row per image: record, variant (image type), ratio (linear SNR), db, status.
    Leads that could not be read are scored as zeros. The table is also saved
    to `out_csv` in the repo root (git-ignored).
    """
    return run_validation(record_ids, variants=image_types, out_csv=out_csv, verbose=verbose)


# ----------------------------------------------------------------------------
# Shared
# ----------------------------------------------------------------------------

def score(ratios) -> float:
    """Competition score in dB from per-image linear SNR ratios (mean first, then dB)."""
    return competition_score_from_linear(ratios)


def _sampling_rates(data_dir) -> dict:
    train = pd.read_csv(f"{data_dir}/train.csv")
    return dict(zip(train.id, train.fs))


# ============================================================================
# Assignment 2: our pipeline
# ============================================================================
#   route (clean / scan / photo) -> rectify -> read -> physics repair -> trust model (keep or zeros)


ROUTE_OF_TYPE = {"0001": "clean", "0003": "scan", "0004": "scan", "0011": "scan", "0012": "scan",
                 "0005": "photo", "0006": "photo", "0009": "photo", "0010": "photo"}


# ----------------------------------------------------------------------------
# Router: which kind of capture is this image?
# ----------------------------------------------------------------------------

def image_features(rgb: np.ndarray) -> dict:
    """A few numbers that describe how an image was captured (no ECG content)."""
    import cv2
    h, w = rgb.shape[:2]
    small = cv2.resize(rgb, (400, int(400 * h / w)), interpolation=cv2.INTER_AREA).astype(np.float32)
    gray = small.mean(axis=2)
    sat = small.max(axis=2) - small.min(axis=2)
    frame = np.concatenate([rgb[:2].reshape(-1, 3), rgb[-2:].reshape(-1, 3),
                            rgb[:, :2].reshape(-1, 3), rgb[:, -2:].reshape(-1, 3)]).astype(np.float32)
    return dict(width=w, height=h, long_side=max(w, h), aspect=max(w, h) / min(w, h),
                portrait=float(h > w), frame_dark=float((frame.mean(axis=1) < 60).mean()),
                bright_share=float((gray > 200).mean()), dark_share=float((gray < 80).mean()),
                saturation=float(sat.mean()), gray_std=float(gray.std()))


def train_router(features: pd.DataFrame, routes, max_depth: int = 3):
    """Small decision tree that predicts the route from image_features()."""
    from sklearn.tree import DecisionTreeClassifier
    return DecisionTreeClassifier(max_depth=max_depth, random_state=0).fit(features, routes)


def choose_route(rgb: np.ndarray, router=None) -> str:
    """Route of one image. The 'clean' route reads the image without any mapping, so it is only
    allowed for images of exactly the template size; anything else that looks clean is rectified."""
    if router is None:
        route = "scan"
    else:
        route = router.predict(pd.DataFrame([image_features(rgb)]))[0]
    if route == "clean" and rgb.shape[:2] != (1700, 2200):
        route = "scan"
    return route


# ----------------------------------------------------------------------------
# Reading one image
# ----------------------------------------------------------------------------

def read_image(rgb: np.ndarray, fs: int, n_rows: dict, route: str):
    """Rectify (if needed) and read one image. Returns (raw predictions, reader diagnostics, info)."""
    from . import rectify, reader
    info = {}
    if route == "clean":
        page = rgb
    elif route == "scan":
        page, info = rectify.to_template(rgb)
    else:
        page, info = rectify.photo_to_template(rgb)
    preds, diags = reader.read_page(page, fs, n_rows)
    return preds, diags, info


LEAD_FEATURES = ["hidden", "ink", "max_jump_px", "edge", "limb_residual", "pred_std", "pred_absmax",
                 "angle", "sx", "sy", "scale_gap", "grid_strength", "local_grid_strength", "field_max_abs",
                 "route_clean", "route_scan", "route_photo", "lead_index", "is_strip"]


def lead_features(preds: dict, diags: dict, info: dict, route: str, fs: int) -> pd.DataFrame:
    """One row per lead with what the pipeline knows about its own reading (no ground truth)."""
    from .physics import limb_residuals
    res = limb_residuals(preds, fs)
    rows = []
    for i, lead in enumerate(LEADS):
        p = np.asarray(preds[lead], float)
        d = diags.get(lead, {})
        rows.append(dict(lead=lead, hidden=d.get("hidden", 1.0), ink=d.get("ink", 0.0),
                         max_jump_px=d.get("max_jump_px", 0.0), edge=d.get("edge", 0.0),
                         limb_residual=res.get(lead, 0.0), pred_std=float(p.std()),
                         pred_absmax=float(np.abs(p - np.median(p)).max()),
                         angle=abs(info.get("angle", 0.0)), sx=info.get("sx", 1.0), sy=info.get("sy", 1.0),
                         scale_gap=abs(info.get("sx", 1.0) - info.get("sy", 1.0)),
                         grid_strength=info.get("grid_strength", 1.0),
                         local_grid_strength=info.get("local_grid_strength", 1.0),
                         field_max_abs=info.get("field_max_abs", 0.0),
                         route_clean=float(route == "clean"), route_scan=float(route == "scan"),
                         route_photo=float(route == "photo"), lead_index=i, is_strip=float(lead == "II")))
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------
# Decision layer: keep a lead, or predict zeros for it
# ----------------------------------------------------------------------------

def lead_powers(gt: pd.DataFrame, preds: dict, fs: int) -> pd.DataFrame:
    """Per lead, with the official alignment: signal power S, noise power N of the prediction and
    noise power Z of an all-zeros prediction."""
    rows = []
    for lead in LEADS:
        label = extract_lead_signal(gt, lead)
        al = align_signals(label, np.asarray(preds[lead], float), int(fs * MAX_TIME_SHIFT))
        s, n = compute_power(label, al.copy())
        rows.append(dict(lead=lead, S=s, N=n, Z=float(((label - label.mean()) ** 2).sum())))
    return pd.DataFrame(rows)


def fold_gain(table: pd.DataFrame) -> pd.Series:
    """Change of an image's linear SNR if this one lead is replaced by zeros (positive = zeros help)."""
    tot = table.groupby("image").agg(S=("S", "sum"), N=("N", "sum"))
    S = table.image.map(tot.S)
    N = table.image.map(tot.N)
    return S / (N - table.N + table.Z) - S / N


def train_trust_model(table: pd.DataFrame, kind: str = "boosting"):
    """Classifier: should this lead be replaced by zeros? Each lead is weighted by how much the
    decision changes its image's linear SNR, so the model focuses on decisions that move the score."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    gain = fold_gain(table)
    y = (gain > 0).astype(int)
    w = gain.abs().clip(lower=1e-6)
    w = w / w.mean()
    X = table[LEAD_FEATURES]
    if kind == "logistic":
        model = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))
        model.fit(X, y, logisticregression__sample_weight=w)
    else:
        model = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=200,
                                               l2_regularization=1.0, random_state=0)
        model.fit(X, y, sample_weight=w)
    return model


def apply_folds(table: pd.DataFrame, fold) -> pd.DataFrame:
    """Score table after replacing the chosen leads by zeros: one row per image with its linear SNR."""
    N = table.N.where(~np.asarray(fold, bool), table.Z)
    g = table.assign(N_=N).groupby(["image", "record", "type"], as_index=False).agg(S=("S", "sum"), N=("N_", "sum"))
    g["ratio"] = g.S / g.N
    g["db"] = 10 * np.log10(g.ratio)
    return g


def per_type_scores(images: pd.DataFrame) -> pd.Series:
    """Competition score (dB of the mean linear SNR) for each image type, plus 'all'."""
    out = images.groupby("type").ratio.apply(lambda r: 10 * np.log10(r.mean()))
    out["all"] = 10 * np.log10(images.ratio.mean())
    return out


# ----------------------------------------------------------------------------
# Evaluation of the pipeline on records with ground truth
# ----------------------------------------------------------------------------

def _evaluate_one(args):
    rec, typ, fs, route, data_dir, local = args
    from PIL import Image
    from . import physics, reader, rectify
    gt = load_record_gt(str(data_dir), rec)
    n_rows = {lead: len(extract_lead_signal(gt, lead)) for lead in LEADS}
    rgb = np.asarray(Image.open(f"{data_dir}/train/{rec}/{rec}-{typ}.png").convert("RGB"))
    try:
        if route == "scan" and not local:
            page, info = rectify.to_template(rgb, local=False)
            raw, diags = reader.read_page(page, fs, n_rows)
        else:
            raw, diags, info = read_image(rgb, fs, n_rows, route)
        failed = False
    except Exception:                       # unreadable page: predict zeros
        raw = {lead: np.zeros(n_rows[lead]) for lead in LEADS}
        raw["II_short"] = np.zeros(n_rows["II"] // 4)
        diags, info, failed = {}, {}, True
    feats = lead_features(raw, diags, info, route, fs)
    p_raw = lead_powers(gt, raw, fs)
    p_fix = lead_powers(gt, physics.repair(raw, fs), fs)
    p_all = lead_powers(gt, physics.repair(raw, fs, agree=np.inf), fs)      # ablation: always fit
    out = feats.assign(image=f"{rec}_{typ}", record=rec, type=typ, route=route, failed=failed,
                       S=p_fix.S.values, N=p_fix.N.values, N_raw=p_raw.N.values, N_always=p_all.N.values,
                       Z=p_fix.Z.values)
    return out


def evaluate_pipeline(record_ids, image_types=IMAGE_TYPES, router=None, data_dir=ROOT / "data",
                      n_jobs: int = 2, local: bool = True) -> pd.DataFrame:
    """Run route -> rectify -> read -> repair on every image of the records.

    One row per image and lead: the self-check features of the decision layer, and the signal power S,
    the noise power N (after the physics repair), N_raw (before it), N_always (with a least-squares fit
    of the limb leads even when the readings disagree) and Z (if the lead were zeros).
    The route comes from the router when one is given, otherwise from the image type.
    """
    from concurrent.futures import ProcessPoolExecutor
    from PIL import Image
    fs_of = _sampling_rates(data_dir)
    tasks = []
    for rec in record_ids:
        for typ in image_types:
            path = f"{data_dir}/train/{rec}/{rec}-{typ}.png"
            if router is None:
                route = ROUTE_OF_TYPE[typ]
            else:
                route = choose_route(np.asarray(Image.open(path).convert("RGB")), router)
            tasks.append((int(rec), typ, int(fs_of[int(rec)]), route, data_dir, local))
    if n_jobs > 1:
        with ProcessPoolExecutor(n_jobs) as ex:
            parts = list(ex.map(_evaluate_one, tasks))
    else:
        parts = [_evaluate_one(t) for t in tasks]
    return pd.concat(parts, ignore_index=True)


# ----------------------------------------------------------------------------
# Saving the two small models, and the full pipeline for new images
# ----------------------------------------------------------------------------

def save_trust_model(model, path) -> None:
    """Store the logistic trust model as plain numbers (JSON), so it loads with any library version."""
    import json
    scaler, logreg = model.named_steps["standardscaler"], model.named_steps["logisticregression"]
    with open(path, "w") as f:
        json.dump(dict(features=LEAD_FEATURES, mean=scaler.mean_.tolist(), scale=scaler.scale_.tolist(),
                       coef=logreg.coef_[0].tolist(), intercept=float(logreg.intercept_[0])), f, indent=1)


class TrustModel:
    """Logistic trust model loaded from JSON: probability that zeros beat the reading of a lead."""

    def __init__(self, path):
        import json
        with open(path) as f:
            d = json.load(f)
        self.features = d["features"]
        self.mean, self.scale = np.array(d["mean"]), np.array(d["scale"])
        self.coef, self.intercept = np.array(d["coef"]), d["intercept"]

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        z = ((X[self.features].values - self.mean) / self.scale) @ self.coef + self.intercept
        p = 1 / (1 + np.exp(-z))
        return np.c_[1 - p, p]


def digitize(rgb: np.ndarray, fs: int, n_rows: dict, router=None, trust=None, route: str = None):
    """The whole pipeline for one image without ground truth: returns {lead: mV array} and details."""
    from .physics import repair
    if route is None:
        route = choose_route(rgb, router)
    try:
        raw, diags, info = read_image(rgb, fs, n_rows, route)
    except Exception as e:                      # unreadable page: zeros are the safe answer
        return {lead: np.zeros(n_rows[lead]) for lead in LEADS}, dict(route=route, error=repr(e))
    preds = repair(raw, fs)
    folded = []
    if trust is not None:
        feats = lead_features(raw, diags, info, route, fs)
        p_bad = trust.predict_proba(feats)[:, 1]
        for lead, p in zip(feats.lead, p_bad):
            if p > 0.5:
                preds[lead] = np.zeros(n_rows[lead])
                folded.append(lead)
    return preds, dict(route=route, folded=folded, **info)
