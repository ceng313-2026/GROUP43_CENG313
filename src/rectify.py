"""Map a scanned page onto the clean 2200 x 1700 page template.

Every page carries the same printed grid (1 mm small squares, 5 mm big squares), and the grid is
printed together with the trace. So the grid tells us where the template is on the page:

  1. rotation: turn the page until the grid lines are straight (sharpest line profiles);
  2. scale: the grid pitch, separately in x and y, from a harmonic comb fit over the whole page;
  3. shift: the grid phase gives the position modulo one big square, and the calibration pulses
     and the four trace rows pick the right square;
  4. local correction: the grid is measured again in small windows of the warped page, and a
     smooth displacement field locks the page onto the template grid (scans are not perfectly
     linear, the right edge is often off by 5-10 px).

The result is an image in template coordinates, so the clean-page reader (reader.py) can be used
on it unchanged.
"""
import cv2
import numpy as np
from scipy import ndimage

from .layout import (BIG_SQUARE, GRID_X0, GRID_Y0, PULSE_X, TEMPLATE_H, TEMPLATE_W, ZERO_Y)


# ----------------------------------------------------------------------------
# Grid signal
# ----------------------------------------------------------------------------

def is_colour(rgb: np.ndarray) -> bool:
    """True when the page has a coloured (red) grid, False for black-and-white pages."""
    im = rgb.astype(np.int16)
    red = im[..., 0] - np.maximum(im[..., 1], im[..., 2])
    return bool(np.percentile(red, 95) > 20)


def grid_map(rgb: np.ndarray) -> np.ndarray:
    """Float map where the printed grid is bright: redness on colour pages, darkness on B/W pages."""
    im = rgb.astype(np.float32)
    if is_colour(rgb):
        return np.clip(im[..., 0] - 0.5 * (im[..., 1] + im[..., 2]), 0, None)
    return 255.0 - im.mean(axis=2)


# ----------------------------------------------------------------------------
# Global estimates: rotation, pitch, phase
# ----------------------------------------------------------------------------

def _rotate(img, deg):
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), deg, 1.0)
    return cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderValue=0)


def _sharpness(profile):
    d = np.diff(profile)
    return float((d * d).sum())


def estimate_rotation(g: np.ndarray, max_deg: float = 3.0) -> float:
    """Angle (degrees, OpenCV convention) that makes the grid lines horizontal and vertical."""
    small = cv2.resize(g, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)

    def score(a):
        r = _rotate(small, a)
        return _sharpness(r.sum(0)) + _sharpness(r.sum(1))

    best = max(np.arange(-max_deg, max_deg + 1e-9, 0.1), key=score)
    return float(max(np.arange(best - 0.1, best + 0.1 + 1e-9, 0.01), key=score))


def _highpass(profile):
    p = np.asarray(profile, np.float32)
    return p - cv2.blur(p.reshape(1, -1), (101, 1)).ravel()


def _dtft_mag(p, freqs):
    x = np.arange(len(p))
    return np.abs(np.exp(-2j * np.pi * np.outer(freqs, x)) @ p)


def estimate_pitch(profile: np.ndarray, lo: float, hi: float, harmonics: int = 10) -> float:
    """Big-square pitch (px) of a line profile: the period whose harmonics carry the most energy.

    Using ten harmonics over the whole page makes the estimate precise to about 0.01 %, which matters
    because a 1 % error in the time scale costs more than a 10 % error in amplitude.
    """
    p = _highpass(profile) * np.hanning(len(profile))

    def comb(pitches):
        pitches = np.asarray(pitches)
        return sum(_dtft_mag(p, h / pitches) ** 2 for h in range(1, harmonics + 1))

    grid = np.linspace(lo, hi, 400)
    best = grid[np.argmax(comb(grid))]
    step = grid[1] - grid[0]
    for _ in range(3):
        fine = np.linspace(best - 2 * step, best + 2 * step, 41)
        best = fine[np.argmax(comb(fine))]
        step = fine[1] - fine[0]
    return float(best)


def _phase(profile, period):
    """Position of a line comb with this period (lines at phase + k*period) and its strength."""
    p = profile - np.mean(profile)
    x = np.arange(len(p))
    z = (p * np.exp(-2j * np.pi * x / period)).sum()
    return float((-np.angle(z) / (2 * np.pi) * period) % period), float(abs(z) / (np.abs(p).sum() + 1e-9))


def _wrap(d, period):
    return (d + period / 2) % period - period / 2


# ----------------------------------------------------------------------------
# Global affine map
# ----------------------------------------------------------------------------

def _coarse_ink(rgb):
    """Rough trace ink (0..1) used only to choose the right big square: dark and not red."""
    im = rgb.astype(np.float32)
    gray = im.mean(axis=2)
    red = im[..., 0] - np.maximum(im[..., 1], im[..., 2])
    med, low = np.percentile(gray, 50), np.percentile(gray, 3)
    w = np.clip((med - gray) / max(1.0, med - low), 0, 1)
    w[red > 40] = 0
    return w


def warp_to_template(rgb: np.ndarray, M: np.ndarray) -> np.ndarray:
    """Resample an image into template coordinates; M maps template (u, v) to image (x, y)."""
    return cv2.warpAffine(rgb, M, (TEMPLATE_W, TEMPLATE_H), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                          borderValue=(255, 255, 255))


def affine_to_template(rgb: np.ndarray, max_deg: float = 3.0, search: int = 3):
    """2 x 3 matrix mapping template (u, v) to image (x, y), plus diagnostics."""
    g = grid_map(rgb)
    H, W = g.shape
    angle = estimate_rotation(g, max_deg)
    R = cv2.getRotationMatrix2D((W / 2, H / 2), angle, 1.0)          # image -> deskewed
    gd = cv2.warpAffine(g, R, (W, H), flags=cv2.INTER_LINEAR, borderValue=0)
    prof_x = gd[int(H * .05):int(H * .95)].sum(0)
    prof_y = gd[:, int(W * .05):int(W * .95)].sum(1)
    px = estimate_pitch(prof_x, 0.80 * BIG_SQUARE, 1.10 * BIG_SQUARE)
    py = estimate_pitch(prof_y, 0.80 * BIG_SQUARE, 1.10 * BIG_SQUARE)
    phx, cfx = _phase(_highpass(prof_x), px)
    phy, cfy = _phase(_highpass(prof_y), py)
    sx, sy = px / BIG_SQUARE, py / BIG_SQUARE
    Rinv = np.vstack([cv2.invertAffineTransform(R), [0, 0, 1]])      # deskewed -> image

    def compose(m, n):
        A = np.array([[sx, 0, phx - sx * GRID_X0 + m * px],
                      [0, sy, phy - sy * GRID_Y0 + n * py],
                      [0, 0, 1]])
        return (Rinv @ A)[:2]

    # the grid fixes the position up to whole big squares: find them from the content
    ink = _coarse_ink(warp_to_template(rgb, compose(0, 0)))
    rows_profile = ink[:, 150:2080].sum(1)
    best, bm, bn = -1.0, 0, 0
    for n in range(-search, search + 1):
        sc_y = sum(rows_profile[int(round(z + n * BIG_SQUARE)) - 4:int(round(z + n * BIG_SQUARE)) + 5].sum()
                   for z in ZERO_Y if 4 < z + n * BIG_SQUARE < TEMPLATE_H - 5)
        for m in range(-search, search + 1):
            sc_x = 0.0
            for z in ZERO_Y:
                zz = int(round(z + n * BIG_SQUARE))
                if not 90 < zz < TEMPLATE_H:
                    continue
                band = ink[zz - 78:zz - 2]
                for x in PULSE_X:
                    xx = int(round(x + m * BIG_SQUARE))
                    if 2 < xx < TEMPLATE_W - 3:
                        sc_x += band[:, xx - 2:xx + 3].max(axis=1).sum()
            if sc_y + 3 * sc_x > best:
                best, bm, bn = sc_y + 3 * sc_x, m, n
    info = dict(angle=angle, sx=sx, sy=sy, grid_strength=min(cfx, cfy), shift_squares=(bm, bn),
                content_score=float(best))
    return compose(bm, bn), info


# ----------------------------------------------------------------------------
# Local correction
# ----------------------------------------------------------------------------

def local_grid_field(g: np.ndarray, win: int = 200, step: int = 100):
    """Where the printed grid really is, window by window, in a page already in template coordinates.

    Returns (DX, DY, CF, cxs, cys): the grid line expected at template x = u is found at u + DX
    (same for y), measured in windows centred on cxs x cys; CF is the grid strength per window.
    The big-square phase gives a coarse offset, the small-square phase refines it.
    """
    H, W = g.shape
    cys = np.arange(win // 2, H - win // 2 + 1, step)
    cxs = np.arange(win // 2, W - win // 2 + 1, step)
    DX = np.full((len(cys), len(cxs)), np.nan)
    DY = DX.copy()
    CF = np.zeros_like(DX)
    small = BIG_SQUARE / 5
    for i, yc in enumerate(cys):
        for j, xc in enumerate(cxs):
            y0, x0 = yc - win // 2, xc - win // 2
            patch = g[y0:y0 + win, x0:x0 + win]
            res = []
            for prof, origin, start in ((np.median(patch, axis=0), GRID_X0, x0),
                                        (np.median(patch, axis=1), GRID_Y0, y0)):
                ph1, c1 = _phase(prof, BIG_SQUARE)
                ph5, c5 = _phase(prof, small)
                d1 = _wrap(ph1 - (origin - start), BIG_SQUARE)
                d5 = _wrap(ph5 - (origin - start), small)
                res.append((d5 + np.round((d1 - d5) / small) * small, min(c1, c5)))
            DX[i, j], DY[i, j] = res[0][0], res[1][0]
            CF[i, j] = min(res[0][1], res[1][1])
    return DX, DY, CF, cxs, cys


def _smooth_field(F, CF, cxs, cys, W, H, min_conf=0.05):
    G = np.where(CF >= min_conf, F, np.nan)
    G = np.where(np.isfinite(G), G, np.nanmedian(G) if np.isfinite(G).any() else 0.0)
    G = ndimage.median_filter(G, size=3, mode='nearest')
    G = ndimage.gaussian_filter(G, 0.8, mode='nearest')
    yi = np.interp(np.arange(H), cys, np.arange(len(cys)))
    xi = np.interp(np.arange(W), cxs, np.arange(len(cxs)))
    return ndimage.map_coordinates(G, np.meshgrid(yi, xi, indexing='ij'), order=1, mode='nearest').astype(np.float32)


def refine_with_grid(rgb_t: np.ndarray, win: int = 200, step: int = 100):
    """Second pass: lock a page in template coordinates exactly onto the template grid."""
    g = grid_map(rgb_t)
    H, W = g.shape
    DX, DY, CF, cxs, cys = local_grid_field(g, win, step)
    dx = _smooth_field(DX, CF, cxs, cys, W, H)
    dy = _smooth_field(DY, CF, cxs, cys, W, H)
    uu, vv = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    out = cv2.remap(rgb_t, uu + dx, vv + dy, cv2.INTER_LINEAR, borderValue=(255, 255, 255))
    info = dict(field_median_abs=float(np.nanmedian(np.abs(np.r_[DX.ravel(), DY.ravel()]))),
                field_max_abs=float(np.nanmax(np.abs(np.r_[DX.ravel(), DY.ravel()]))),
                local_grid_strength=float(np.median(CF)))
    return out, info


def to_template(rgb: np.ndarray, local: bool = True):
    """Full rectification of a scan: global affine map, then (optionally) the local grid correction."""
    M, info = affine_to_template(rgb)
    out = warp_to_template(rgb, M)
    if local:
        out, linfo = refine_with_grid(out)
        info.update(linfo)
    return out, info


# ----------------------------------------------------------------------------
# Photos: find the sheet of paper first
# ----------------------------------------------------------------------------

def page_quad(rgb: np.ndarray, work: int = 1000):
    """Corners (top-left, top-right, bottom-right, bottom-left) of the largest bright, low-colour
    region of a photo, i.e. the sheet of paper. Returns None when no region is found."""
    H, W = rgb.shape[:2]
    s = work / max(H, W)
    small = cv2.resize(rgb, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_RGB2HSV).astype(np.float32)
    score = cv2.GaussianBlur(hsv[..., 2] - 0.6 * hsv[..., 1], (0, 0), 3)
    score8 = np.clip(score, 0, 255).astype(np.uint8)
    thr, _ = cv2.threshold(score8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = cv2.morphologyEx((score > thr).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask)
    if n < 2:
        return None
    k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    cnts, _ = cv2.findContours((lab == k).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    hull = cv2.convexHull(max(cnts, key=cv2.contourArea))
    peri = cv2.arcLength(hull, True)
    quad = None
    for eps in np.linspace(0.01, 0.08, 15):
        ap = cv2.approxPolyDP(hull, eps * peri, True)
        if len(ap) == 4:
            quad = ap.reshape(4, 2).astype(np.float32)
            break
    if quad is None:
        quad = cv2.boxPoints(cv2.minAreaRect(hull)).astype(np.float32)
    ssum, diff = quad.sum(1), np.diff(quad, axis=1).ravel()
    ordered = np.array([quad[np.argmin(ssum)], quad[np.argmin(diff)], quad[np.argmax(ssum)], quad[np.argmax(diff)]])
    return ordered / s


def photo_to_template(rgb: np.ndarray):
    """Photo of a page: turn it to landscape, flatten the sheet with a perspective warp, then treat it
    like a scan (to_template). Works on some photos only; the decision layer catches the rest."""
    im = rgb if rgb.shape[1] >= rgb.shape[0] else np.ascontiguousarray(np.rot90(rgb, 1))
    quad = page_quad(im)
    if quad is None:
        raise ValueError('no page found')
    dst = np.array([[0, 0], [TEMPLATE_W - 1, 0], [TEMPLATE_W - 1, TEMPLATE_H - 1], [0, TEMPLATE_H - 1]], np.float32)
    Hm = cv2.getPerspectiveTransform(quad.astype(np.float32), dst)
    page = cv2.warpPerspective(im, Hm, (TEMPLATE_W, TEMPLATE_H), flags=cv2.INTER_AREA, borderValue=(255, 255, 255))
    return to_template(page)
