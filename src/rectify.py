"""Rectification: map a scanned or photographed ECG page onto the clean page layout.

Every ECG image in this competition is a print of the same page layout (type 0001, 2200 x 1700 px):
the grid, the lead labels, the calibration pulses and the header text sit at the same pixels on
every record. Only the traces differ. So any photo or scan can be brought back onto that layout,
without training anything, in two steps:

1. Global step. SIFT keypoints of the image are matched to a *layout template* (the pixel-wise
   median of a few clean pages: the record-specific traces vanish in the median, the shared layout
   stays). A homography is fitted to the matches with MAGSAC (robust to wrong matches), and the image
   is warped into the template frame.
2. Local step. Paper is not flat and scanners/printers stretch the page a little, so a homography
   leaves a few pixels of error that grow towards the page edges. The red grid is identical on every
   page, so for small overlapping tiles we measure the remaining shift between the image's grid and
   the template grid (phase correlation), smooth these shifts into a displacement field, and resample.

After rectify(), the layout constants of src/layout.py (px per second, px per mV, row baselines)
hold for the returned image.
"""
from pathlib import Path

import cv2
import numpy as np

PAGE_W, PAGE_H = 2200, 1700
MATCH_SIDE = 1600          # images are matched at this longest side (speed); warps use full resolution


# ----------------------------------------------------------------------------
# Layout template
# ----------------------------------------------------------------------------

class LayoutTemplate:
    """The shared page layout and everything precomputed from it."""

    def __init__(self, page_bgr: np.ndarray):
        assert page_bgr.shape[:2] == (PAGE_H, PAGE_W), page_bgr.shape
        self.page = page_bgr
        self.sift = cv2.SIFT_create(nfeatures=12000)
        small, self.scale = _resize_longest(cv2.cvtColor(page_bgr, cv2.COLOR_BGR2GRAY), MATCH_SIDE)
        self.kp, self.desc = self.sift.detectAndCompute(small, None)
        self.grid = grid_map(page_bgr)

    @classmethod
    def from_clean_pages(cls, paths):
        """Median of several clean (type 0001) pages: traces and patient text vanish, the layout stays."""
        pages = [cv2.imread(str(p), cv2.IMREAD_COLOR) for p in paths]
        pages = [p for p in pages if p is not None and p.shape[:2] == (PAGE_H, PAGE_W)]
        if not pages:
            raise ValueError("no readable clean pages")
        return cls(np.median(np.stack(pages), axis=0).astype(np.uint8))

    def save(self, path):
        cv2.imwrite(str(path), self.page)

    @classmethod
    def load(cls, path):
        return cls(cv2.imread(str(path), cv2.IMREAD_COLOR))


def default_template_paths(train_dir, record_ids):
    return [Path(train_dir) / str(r) / f"{r}-0001.png" for r in record_ids]


# ----------------------------------------------------------------------------
# Step 1: global homography
# ----------------------------------------------------------------------------

def _resize_longest(img, side):
    s = side / max(img.shape[:2])
    return cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), s


def plausible_homography(H, img_shape, min_area=0.08, max_area=1.2) -> bool:
    """Reject degenerate fits (e.g. the whole image collapsed onto one point, which RANSAC can
    accept when many matches come from the repetitive grid). The page outline, mapped back into
    the image, must be a convex quadrilateral covering a sensible share of the image."""
    if H is None or not np.all(np.isfinite(H)):
        return False
    try:
        Hinv = np.linalg.inv(H)
    except np.linalg.LinAlgError:
        return False
    page = np.float32([[0, 0], [PAGE_W, 0], [PAGE_W, PAGE_H], [0, PAGE_H]]).reshape(-1, 1, 2)
    quad = cv2.perspectiveTransform(page, Hinv).reshape(-1, 2)
    if not np.all(np.isfinite(quad)) or not cv2.isContourConvex(quad.astype(np.float32)):
        return False
    area = cv2.contourArea(quad.astype(np.float32)) / float(img_shape[0] * img_shape[1])
    return min_area <= area <= max_area


# (ratio test, RANSAC variant, reprojection threshold in px): tried in order until one fit is plausible
_ATTEMPTS = ((0.8, cv2.USAC_MAGSAC, 6.0), (0.75, cv2.USAC_MAGSAC, 4.0), (0.8, cv2.RANSAC, 8.0),
             (0.7, cv2.USAC_ACCURATE, 5.0))


def global_homography(img_bgr: np.ndarray, tpl: LayoutTemplate):
    """Homography image -> template frame, or (None, 0) if no plausible one can be found."""
    small, s = _resize_longest(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY), MATCH_SIDE)
    kp, desc = tpl.sift.detectAndCompute(small, None)
    if desc is None or len(kp) < 20:
        return None, 0
    pairs = cv2.BFMatcher().knnMatch(desc, tpl.desc, k=2)
    for ratio, method, thresh_px in _ATTEMPTS:
        good = [p[0] for p in pairs if len(p) == 2 and p[0].distance < ratio * p[1].distance]
        # one-to-one: keep only the best match per template keypoint. Without this, many image
        # keypoints on the repetitive grid match the same template keypoint, and a homography that
        # collapses the whole image onto that point counts all of them as inliers.
        best = {}
        for m in good:
            if m.trainIdx not in best or m.distance < best[m.trainIdx].distance:
                best[m.trainIdx] = m
        good = list(best.values())
        if len(good) < 12:
            continue
        src = np.float32([kp[m.queryIdx].pt for m in good]) / s
        dst = np.float32([tpl.kp[m.trainIdx].pt for m in good]) / tpl.scale
        H, mask = cv2.findHomography(src, dst, method, thresh_px)
        if plausible_homography(H, img_bgr.shape):
            return H, int(mask.sum())
    return None, 0


# ----------------------------------------------------------------------------
# Step 2: local refinement on the grid
# ----------------------------------------------------------------------------

def grid_map(img_bgr: np.ndarray) -> np.ndarray:
    """Float map that is high on grid lines.

    Colour pages: redness (red minus the larger of green/blue). Black-and-white pages have no red,
    so there we use darkness relative to the local background. Very dark pixels (the trace, text)
    are capped so that the periodic grid dominates the correlation."""
    b, g, r = [c.astype(np.float32) for c in cv2.split(img_bgr)]
    red = np.clip(r - np.maximum(g, b), 0, None)
    if np.percentile(red, 99) > 25:                        # colour page
        m = red
    else:                                                  # black-and-white page
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        bg = cv2.medianBlur(gray.astype(np.uint8), 21).astype(np.float32)
        m = np.clip(bg - gray, 0, None)
    cap = np.percentile(m[m > 0], 90) if np.any(m > 0) else 1.0
    return np.minimum(m, cap) / (cap + 1e-6)


def phase_correlate(a: np.ndarray, b: np.ndarray, win: np.ndarray):
    """Shift (dx, dy) such that b(x, y) ~ a(x - dx, y - dy), and the peak response in [0, 1].

    Our own numpy version of cv2.phaseCorrelate: the OpenCV function changed between versions
    (OpenCV 4.x on Kaggle gave unusable shifts/responses where 5.x works), so the result must not
    depend on the installed OpenCV. Normalised cross-power spectrum -> inverse FFT -> peak, refined
    to sub-pixel by the weighted centroid of its 5 x 5 neighbourhood; the response is the sum of that
    neighbourhood (1.0 for a perfect match)."""
    A = np.fft.rfft2(a * win)
    B = np.fft.rfft2(b * win)
    R = np.conj(A) * B
    R /= np.abs(R) + 1e-9
    c = np.fft.fftshift(np.fft.irfft2(R, s=a.shape))
    h, w = c.shape
    py, px = np.unravel_index(int(np.argmax(c)), c.shape)
    ys, xs = np.arange(py - 2, py + 3), np.arange(px - 2, px + 3)
    nb = c[np.ix_(ys % h, xs % w)]
    wts = np.clip(nb, 0, None)
    tot = float(wts.sum())
    if tot <= 0:
        return (0.0, 0.0), 0.0
    cy = float((wts.sum(1) * ys).sum() / tot)
    cx = float((wts.sum(0) * xs).sum() / tot)
    return (cx - w // 2, cy - h // 2), float(nb.sum())


def local_shift_field(img_grid, tpl_grid, tile=192, step=96, max_shift=12.0, min_resp=0.08):
    """Per-tile (dx, dy) such that img(x + dx, y + dy) matches tpl(x, y). Returns a coarse field."""
    H, W = tpl_grid.shape
    ys = list(range(0, H - tile + 1, step))
    xs = list(range(0, W - tile + 1, step))
    win = np.outer(np.hanning(tile), np.hanning(tile)).astype(np.float32)
    dx = np.full((len(ys), len(xs)), np.nan, np.float32)
    dy = np.full_like(dx, np.nan)
    for i, y in enumerate(ys):
        for j, x in enumerate(xs):
            a = tpl_grid[y:y + tile, x:x + tile]
            b = img_grid[y:y + tile, x:x + tile]
            if b.mean() < 0.01:                             # nothing there (outside the paper)
                continue
            (sx, sy), resp = phase_correlate(a, b, win)
            if resp >= min_resp and abs(sx) <= max_shift and abs(sy) <= max_shift:
                dx[i, j], dy[i, j] = sx, sy
    return dx, dy, ys, xs, tile


def _fill_and_smooth(f):
    """Fill missing tiles from their valid neighbours (repeated 3x3 averaging, so a rejected tile
    near a curled page edge takes the shift of the tiles next to it rather than the page median),
    then remove outliers and smooth."""
    if np.all(np.isnan(f)):
        return np.zeros_like(f)
    f = f.astype(np.float32).copy()
    k = np.ones((3, 3), np.float32)
    while np.isnan(f).any():
        valid = (~np.isnan(f)).astype(np.float32)
        s = cv2.filter2D(np.nan_to_num(f), -1, k, borderType=cv2.BORDER_CONSTANT)
        n = cv2.filter2D(valid, -1, k, borderType=cv2.BORDER_CONSTANT)
        fill = np.isnan(f) & (n > 0)
        f[fill] = s[fill] / n[fill]
    f = cv2.medianBlur(f, 3) if min(f.shape) >= 3 else f
    return cv2.GaussianBlur(f, (0, 0), 1.0)


def dense_field(dx, dy, ys, xs, tile, shape):
    """Upsample the per-tile shifts (measured at tile centres) to a per-pixel field."""
    H, W = shape
    dx, dy = _fill_and_smooth(dx), _fill_and_smooth(dy)
    cy = np.array(ys) + tile / 2
    cx = np.array(xs) + tile / 2
    gy, gx = np.mgrid[0:H, 0:W].astype(np.float32)
    # bilinear interpolation on the tile-centre lattice, clamped at the borders
    fy = np.clip(np.interp(gy[:, 0], cy, np.arange(len(cy))), 0, len(cy) - 1)
    fx = np.clip(np.interp(gx[0], cx, np.arange(len(cx))), 0, len(cx) - 1)
    map_x = cv2.remap(dx, np.tile(fx, (H, 1)).astype(np.float32), np.tile(fy[:, None], (1, W)).astype(np.float32),
                      cv2.INTER_LINEAR)
    map_y = cv2.remap(dy, np.tile(fx, (H, 1)).astype(np.float32), np.tile(fy[:, None], (1, W)).astype(np.float32),
                      cv2.INTER_LINEAR)
    return gx + map_x, gy + map_y


# ----------------------------------------------------------------------------
# Public entry point
# ----------------------------------------------------------------------------

# coarse to fine: (tile px, step px, largest accepted shift px). The coarse pass catches the larger
# displacements of curled page edges; shifts stay below half the major-grid period (39.4 px) so the
# periodic grid cannot lock onto the wrong line.
LOCAL_SCHEDULE = ((384, 192, 18.0), (192, 96, 10.0), (192, 96, 6.0))


def rectify(img_bgr: np.ndarray, tpl: LayoutTemplate, local: bool = True, local_iters: int = 3):
    """Warp an ECG image into the template frame.

    Returns (rectified_bgr, info). info['ok'] is False when no homography was found; the image is
    then only resized to the page size, which is the best guess left. info['valid'] is a boolean
    mask of the page pixels that come from inside the original image (the rest is white fill)."""
    info = {"ok": False, "inliers": 0, "local_shift_px": 0.0, "valid": np.ones((PAGE_H, PAGE_W), bool)}
    H, inliers = global_homography(img_bgr, tpl)
    if H is None:
        return cv2.resize(img_bgr, (PAGE_W, PAGE_H), interpolation=cv2.INTER_AREA), info
    info.update(ok=True, inliers=inliers, H=H)
    out = cv2.warpPerspective(img_bgr, H, (PAGE_W, PAGE_H), flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255))
    valid = cv2.warpPerspective(np.full(img_bgr.shape[:2], 255, np.uint8), H, (PAGE_W, PAGE_H),
                                flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    if local:
        for tile, step, max_shift in LOCAL_SCHEDULE[:local_iters]:
            dx, dy, ys, xs, tile = local_shift_field(grid_map(out), tpl.grid, tile, step, max_shift)
            if np.all(np.isnan(dx)):
                break
            info["local_shift_px"] = float(np.nanmedian(np.hypot(dx, dy)))
            mx, my = dense_field(dx, dy, ys, xs, tile, out.shape[:2])
            out = cv2.remap(out, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255))
            valid = cv2.remap(valid, mx, my, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    info["valid"] = valid > 0
    return out, info
