"""Signal-level repairs applied after reading the page.

1. Limb-lead projection (Einthoven + Goldberger). The six limb leads come from only three
   electrodes, so at every instant they are fixed combinations of two numbers, e.g. (I, II):
       III = II - I,  aVR = -(I + II)/2,  aVL = I - II/2,  aVF = II - I/2.
   On the page every limb lead is read separately, with its own errors. In each 2.5 s block we have
   more readings than unknowns:
       block 0 (0-2.5 s):   I, III, short lead-II cell, first quarter of the 10 s lead-II strip
       block 1 (2.5-5 s):   aVR, aVL, aVF, second quarter of the lead-II strip
   A least-squares fit of (I, II) to these readings, re-expanded to the leads, removes the part of
   the reading error that breaks the physics. (The public notebooks we read blend only I, II, III
   with a fixed weight; using the rhythm strip as an extra reading in both blocks is our variant.)
   update_strip=True also writes the fitted lead II back into the first 5 s of the rhythm strip:
   where the strip was read badly (a phone photo), the three other readings repair it.
2. Amplitude gain: one global factor, chosen on held-out records, for a systematic scale error.
"""
import numpy as np

# rows: readings, columns: (I, II)
_A_BLOCK0 = np.array([[1, 0],      # I
                      [-1, 1],     # III
                      [0, 1],      # II, short cell
                      [0, 1]],     # II, rhythm strip (first quarter)
                     float)
_A_BLOCK1 = np.array([[-.5, -.5],  # aVR
                      [1, -.5],    # aVL
                      [-.5, 1],    # aVF
                      [0, 1]],     # II, rhythm strip (second quarter)
                     float)


def _fit(A, readings, weights):
    n = min(len(r) for r in readings)
    Y = np.stack([np.asarray(r[:n], float) for r in readings])
    W = np.diag(weights)
    X = np.linalg.solve(A.T @ W @ A, A.T @ W @ Y)        # (I, II) per sample
    return A @ X, n


def project_limb_leads(preds: dict, w_strip=1.0, w_cell=1.0, update_strip=False) -> dict:
    """Return a copy of preds with I, III, aVR, aVL, aVF replaced by their least-squares fit.
    Needs 'II' (10 s strip); uses 'II_short' when present. With update_strip the first two quarters
    of the 10 s strip (the time of blocks 0 and 1) are replaced by the fitted lead II as well."""
    out = dict(preds)
    strip_q = np.array_split(np.asarray(preds["II"], float), 4)
    has_short = "II_short" in preds
    rows = [preds["I"], preds["III"]] + ([preds["II_short"]] if has_short else []) + [strip_q[0]]
    A0 = _A_BLOCK0 if has_short else _A_BLOCK0[[0, 1, 3]]
    w0 = [1, 1] + ([w_cell] if has_short else []) + [w_strip]
    fit, n = _fit(A0, rows, w0)
    for lead, k in (("I", 0), ("III", 1)):
        out[lead] = np.concatenate([fit[k], np.asarray(preds[lead][n:], float)])
    if update_strip:
        strip_q[0] = np.concatenate([fit[-1], strip_q[0][n:]])
    fit, n = _fit(_A_BLOCK1, [preds["aVR"], preds["aVL"], preds["aVF"], strip_q[1]], [1, 1, 1, w_strip])
    for lead, k in (("aVR", 0), ("aVL", 1), ("aVF", 2)):
        out[lead] = np.concatenate([fit[k], np.asarray(preds[lead][n:], float)])
    if update_strip:
        strip_q[1] = np.concatenate([fit[-1], strip_q[1][n:]])
        out["II"] = np.concatenate(strip_q)
    return out


def apply_gain(preds: dict, gain: float) -> dict:
    return {k: np.asarray(v, float) * gain for k, v in preds.items()}


def fuse_lead_ii(preds: dict, w_short: float = 1.35) -> dict:
    """Lead II is printed twice: the short cell (row 2, first 2.5 s) and the 10 s rhythm strip. Average
    the first 2.5 s of the strip with the short cell, weights w_short : 1. Needs 'II_short' (read_page).
    Idea adapted from: the 1st-3rd place solutions of the PhysioNet ECG digitization competition
    (1st place weights 1.35 : 1)."""
    if "II_short" not in preds or "II" not in preds:
        return preds
    out = dict(preds)
    short, strip = np.asarray(preds["II_short"], float), np.asarray(preds["II"], float).copy()
    n = min(len(short), len(strip))
    strip[:n] = (w_short * short[:n] + strip[:n]) / (w_short + 1)
    out["II"] = strip
    return out


def average_signals(reads: list) -> dict:
    """Lead-wise mean of several readings of the same page (e.g. of test-time shifted predictions).
    Averaging the signals beat averaging the logits in our tests (idea adapted from the 3rd place solution)."""
    return {lead: np.mean([np.asarray(r[lead], float) for r in reads], axis=0) for lead in reads[0]}
