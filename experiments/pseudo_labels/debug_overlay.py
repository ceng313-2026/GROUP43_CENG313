import sys, os, numpy as np, pandas as pd, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from align_feasibility import gray_small, gt_points, ROOT, train
rid, t, out = sys.argv[1], sys.argv[2], sys.argv[3]
sift = cv2.SIFT_create(nfeatures=12000)
ref = cv2.imread(f'{ROOT}/data/train/{rid}/{rid}-0001.png'); gr, sr = gray_small(ref); kr, dr = sift.detectAndCompute(gr, None)
img = cv2.imread(f'{ROOT}/data/train/{rid}/{rid}-{t}.png'); gi, si = gray_small(img); ki, di = sift.detectAndCompute(gi, None)
m = [a for a, b in cv2.BFMatcher().knnMatch(di, dr, k=2) if a.distance < 0.8 * b.distance]
src = np.float32([ki[a.queryIdx].pt for a in m]) / si; dst = np.float32([kr[a.trainIdx].pt for a in m]) / sr
H, mask = cv2.findHomography(src, dst, cv2.USAC_MAGSAC, 6.0)
w = cv2.warpPerspective(img, H, ref.shape[1::-1], borderValue=(255, 255, 255))
x, y = gt_points(rid, int(train.loc[int(rid), 'fs']))
o = w.copy()
for a, b in zip(x.astype(int), y.astype(int)):
    if 0 <= b < o.shape[0] and 0 <= a < o.shape[1]: o[b, a] = (0, 200, 0)
crops = [o[620:820, 100:700], o[620:820, 1500:2100], o[1430:1640, 100:700], o[1430:1640, 1500:2100]]
cv2.imwrite(out, np.vstack([np.hstack(crops[:2]), np.hstack(crops[2:])]))
print('inliers', int(mask.sum()), 'H', np.round(H, 4).tolist())
