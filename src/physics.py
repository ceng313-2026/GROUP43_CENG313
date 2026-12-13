"""Repairs that follow from how the 12 leads are made (no image needed).

The six limb leads are computed from only two independent signals, so at every moment
    II = I + III,   aVR = -(I + II) / 2,   aVL = I - II / 2,   aVF = II - I / 2
(Einthoven and Goldberger; in our ground truth this holds to about 1 microvolt, Assignment 1 section 3.2).
On the printed page:
  * quarter 1 (0-2.5 s) shows I, II (twice: its own cell and the 10 s strip) and III;
  * quarter 2 (2.5-5 s) shows aVR, aVL, aVF and the strip of II.
Each quarter therefore has 4 readings of 2 unknown signals. Constant offsets are free in the metric,
so every reading is centred first. Then, per quarter:
  * if all readings agree with a least-squares fit of the two signals, they are replaced by the fit,
    which averages out part of the reading noise;
  * if they do not agree, but leaving out exactly one reading makes the other three agree, that one
    reading is rebuilt from the others (a lead that was read badly);
  * otherwise nothing is changed: when we cannot tell which reading is wrong, a fit would only spread
    the error to the good leads. (In quarter 1 a disagreement between I and III is such a case.)
"""
import numpy as np

# design rows: how each reading depends on the two unknown signals (I, II)
_Q1 = {'I': (1.0, 0.0), 'III': (-1.0, 1.0), 'II_short': (0.0, 1.0), 'II': (0.0, 1.0)}
_Q2 = {'aVR': (-0.5, -0.5), 'aVL': (1.0, -0.5), 'aVF': (-0.5, 1.0), 'II': (0.0, 1.0)}

AGREE = 0.35      # a reading agrees when its residual is below 35 % of its own size (RMS)


def _rms(x):
    return float(np.sqrt(np.mean(np.square(x))))


def _quarter_samples(fs, q, n):
    """Times (s) of the n samples of a 2.5 s lead in quarter q (0-3)."""
    return q * 2.5 + np.arange(n) / fs


def _fit(readings: dict, design: dict):
    """Least-squares fit of the two signals. Returns (X, means, relative residual per reading)."""
    names = list(readings)
    A = np.array([design[k] for k in names])
    M = np.vstack([readings[k] for k in names])
    means = M.mean(axis=1, keepdims=True)
    X = np.linalg.lstsq(A, M - means, rcond=None)[0]              # (2, n)
    fitted = A @ X
    rel = {k: _rms(M[i] - means[i] - fitted[i]) / max(_rms(M[i] - means[i]), _rms(fitted[i]), 1e-3)
           for i, k in enumerate(names)}
    return X, dict(zip(names, means.ravel())), rel


def consistent_fit(readings: dict, design: dict, agree: float = AGREE):
    """Fitted readings when the evidence is clear, else None. Also returns what was done."""
    X, means, rel = _fit(readings, design)
    if max(rel.values()) < agree:
        return {k: np.array(design[k]) @ X + means[k] for k in readings}, "fit"
    rebuilt = []
    for k in readings:
        rest = {j: v for j, v in readings.items() if j != k}
        Xr, _, rel_r = _fit(rest, design)
        if max(rel_r.values()) < agree:
            rebuilt.append((k, Xr))
    if len(rebuilt) != 1:
        return None, "unchanged"
    k, Xr = rebuilt[0]
    out = dict(readings)
    out[k] = np.array(design[k]) @ Xr + means[k]
    return out, f"rebuilt {k}"


def _quarter_readings(preds, fs, q):
    ii = np.asarray(preds['II'], float)
    t_ii = np.arange(len(ii)) / fs
    names = ('I', 'III') if q == 0 else ('aVR', 'aVL', 'aVF')
    t = _quarter_samples(fs, q, len(preds[names[0]]))
    r = {k: np.interp(t, _quarter_samples(fs, q, len(preds[k])), preds[k]) for k in names}
    r['II'] = np.interp(t, t_ii, ii)
    if q == 0 and preds.get('II_short') is not None:
        r['II_short'] = np.interp(t, _quarter_samples(fs, 0, len(preds['II_short'])), preds['II_short'])
    return t, t_ii, r


def repair(preds: dict, fs: int, agree: float = AGREE, report: list = None) -> dict:
    """Return a copy of preds (without 'II_short') with the limb leads repaired where the readings allow it."""
    out = {k: np.asarray(v, float).copy() for k, v in preds.items() if k != 'II_short'}
    for q, design in ((0, _Q1), (1, _Q2)):
        t, t_ii, r = _quarter_readings(preds, fs, q)
        fitted, action = consistent_fit(r, design, agree)
        if report is not None:
            report.append((q + 1, action))
        if fitted is None:
            continue
        for k in r:
            if k == 'II_short':
                continue
            if k == 'II':
                mask = (t_ii >= q * 2.5) & (t_ii < (q + 1) * 2.5)
                out['II'][mask] = np.interp(t_ii[mask], t, fitted['II'])
            else:
                out[k] = np.interp(_quarter_samples(fs, q, len(out[k])), t, fitted[k])
    return out


def limb_residuals(preds: dict, fs: int) -> dict:
    """How badly each limb-lead reading disagrees with the other readings of its quarter
    (relative residual of the least-squares fit). Used as a feature by the decision layer."""
    out = {}
    for q, design in ((0, _Q1), (1, _Q2)):
        _, _, r = _quarter_readings(preds, fs, q)
        _, _, rel = _fit(r, design)
        for k, v in rel.items():
            if k != 'II_short':
                out[k] = max(out.get(k, 0.0), v)
    return out
