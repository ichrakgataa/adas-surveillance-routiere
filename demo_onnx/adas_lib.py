"""Functions copied unchanged from projet_cv401.ipynb (M2 lanes, traffic-light colour v2, brake lights)."""


import cv2


import numpy as np


ROI_SUJET = {'top_y': 0.6, 'top_l': 0.43, 'top_r': 0.57, 'bot_l': 0.02, 'bot_r': 0.98}


ROI_NOUS = {'top_y': 0.5, 'top_l': 0.42, 'top_r': 0.58, 'bot_l': 0.0, 'bot_r': 1.0}


ROI_FR = ROI_NOUS


HOUGH_SUJET = dict(threshold=40, minLineLength=50, maxLineGap=100)


HOUGH_NOUS = dict(threshold=20, minLineLength=20, maxLineGap=120)


def roi_vertices(W, H, r=ROI_FR):
    return np.array([[(r['bot_l'] * W, H - 1), (r['top_l'] * W, r['top_y'] * H), (r['top_r'] * W, r['top_y'] * H), (r['bot_r'] * W, H - 1)]], np.int32)


def apply_roi_mask(img, vertices):
    mask = np.zeros_like(img)
    cv2.fillPoly(mask, vertices, 255 if img.ndim == 2 else (255,) * img.shape[2])
    return cv2.bitwise_and(img, mask)


def lane_color_mask(img):
    hls = cv2.cvtColor(img, cv2.COLOR_BGR2HLS)
    L = hls[..., 1]
    W = img.shape[1]
    kw = max(15, int(W / 30)) | 1
    tophat = cv2.morphologyEx(L, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (kw, 1)))
    white = (tophat > 25).astype(np.uint8) * 255
    yellow = cv2.inRange(hls, (15, 60, 70), (35, 255, 255))
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    return cv2.dilate(white | yellow, k)


def lane_edges(frame, use_color=True):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 50, 150)
    if use_color:
        edges = cv2.bitwise_and(edges, lane_color_mask(frame))
    return edges


def ego_segments(segs, H, W, side, y_top):
    if not segs:
        return []
    S = np.array(segs, float)
    a = (S[:, 2] - S[:, 0]) / (S[:, 3] - S[:, 1])
    xb = S[:, 0] + a * (H - 1 - S[:, 1])
    xt = S[:, 0] + a * (y_top - S[:, 1])
    length = np.hypot(S[:, 2] - S[:, 0], S[:, 3] - S[:, 1])
    ok = (xb < 0.55 * W) & (xb > -0.4 * W) if side == 'gauche' else (xb > 0.45 * W) & (xb < 1.4 * W)
    if not ok.any():
        return []
    gap = 0.05 * W
    near = (np.abs(xb[:, None] - xb[None]) < gap) & (np.abs(xt[:, None] - xt[None]) < gap)
    score = (near * length[None]).sum(axis=1) * ok
    best = int(np.argmax(score))
    if score[best] < 40:
        return []
    return [segs[i] for i in np.where(near[best] & ok)[0]]


def fit_lane(segs, y_bottom, y_top):
    if not segs:
        return None
    ys, xs, ws = ([], [], [])
    for x1, y1, x2, y2 in segs:
        L = np.hypot(x2 - x1, y2 - y1)
        ys += [y1, y2]
        xs += [x1, x2]
        ws += [L, L]
    a, b = np.polyfit(ys, xs, 1, w=np.sqrt(ws))
    return (int(a * y_bottom + b), int(y_bottom), int(a * y_top + b), int(y_top))


def lane_x(lane, y):
    xb, yb, xt, yt = lane
    return xb + (xt - xb) * (y - yb) / (yt - yb)


def draw_lanes(image, lanes, alpha=0.4):
    out = image.copy()
    over = image.copy()
    L, R = (lanes.get('gauche'), lanes.get('droite'))
    if L and R:
        cv2.fillPoly(over, [np.array([L[:2], L[2:], R[2:], R[:2]], np.int32)], (0, 200, 0))
    for ln in (L, R):
        if ln:
            cv2.line(over, ln[:2], ln[2:], (0, 255, 0), 10)
    return cv2.addWeighted(over, alpha, out, 1 - alpha, 0) if L or R else out


def detect_lanes(image, use_color=True, return_debug=False):
    H, W = image.shape[:2]
    roi = ROI_NOUS if use_color else ROI_SUJET
    verts = roi_vertices(W, H, roi)
    edges = lane_edges(image, use_color)
    roi_edges = apply_roi_mask(edges, verts)
    lines = cv2.HoughLinesP(roi_edges, 1, np.pi / 180, **HOUGH_NOUS if use_color else HOUGH_SUJET)
    left, right = ([], [])
    min_slope = 0.5 if use_color else 0.4
    for x1, y1, x2, y2 in lines.reshape(-1, 4) if lines is not None else []:
        if x2 == x1 or y2 == y1:
            continue
        slope = (y2 - y1) / (x2 - x1)
        if abs(slope) < min_slope:
            continue
        xm = (x1 + x2) / 2
        if slope < 0 and xm < 0.6 * W:
            left.append((int(x1), int(y1), int(x2), int(y2)))
        elif slope > 0 and xm > 0.4 * W:
            right.append((int(x1), int(y1), int(x2), int(y2)))
    if use_color:
        y_top = int(roi['top_y'] * H)
        left, right = (ego_segments(left, H, W, 'gauche', y_top), ego_segments(right, H, W, 'droite', y_top))
    y_top = int(roi['top_y'] * H)
    lanes = {'gauche': fit_lane(left, H - 1, y_top), 'droite': fit_lane(right, H - 1, y_top)}
    L, R = (lanes['gauche'], lanes['droite'])
    if L and R:
        if L[0] >= R[0]:
            lanes = {'gauche': None, 'droite': None}
        elif use_color and L[2] > R[2] - 10:
            y_cross = L[1] + (R[0] - L[0]) * (L[3] - L[1]) / (R[0] - L[0] - (R[2] - L[2]))
            y_new = int(y_cross + 0.04 * H)
            if y_new < 0.9 * H:
                lanes = {k: (v[0], v[1], int(lane_x(v, y_new)), y_new) for k, v in lanes.items()}
            else:
                lanes = {'gauche': None, 'droite': None}
        elif not use_color and L[2] > R[2] + 20:
            lanes = {'gauche': None, 'droite': None}
    annotated = draw_lanes(image, lanes)
    if return_debug:
        return (annotated, lanes, {'edges': edges, 'roi_edges': roi_edges, 'segments': left + right, 'verts': verts})
    return (annotated, lanes)


def lane_offset(lanes, W, H):
    if not (lanes.get('gauche') and lanes.get('droite')):
        return None
    y = 0.95 * H
    xl, xr = (lane_x(lanes['gauche'], y), lane_x(lanes['droite'], y))
    return float((W / 2 - (xl + xr) / 2) / max(xr - xl, 1))


def classify_tl_v2(crop, max_lit_frac=0.3, hard_pos=True, min_frac=0.03):
    if crop is None or crop.size == 0:
        return ('eteint', 0.0, {})
    h, w = crop.shape[:2]
    vertical = h >= w
    crop = cv2.resize(crop, (24, 48) if vertical else (48, 24), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    v_thr = min(240, max(150, float(np.median(hsv[..., 2])) + 40))
    lit = (hsv[..., 1] > 90) & (hsv[..., 2] > v_thr)
    if lit.mean() > max_lit_frac:
        lit &= hsv[..., 2] >= np.percentile(hsv[..., 2], 100 * (1 - max_lit_frac))
    hue = hsv[..., 0]
    masks = {'rouge': lit & ((hue <= 10) | (hue >= 160)), 'orange': lit & (hue > 10) & (hue <= 35), 'vert': lit & (hue >= 40) & (hue <= 100)}
    k = np.ones((2, 2), np.uint8)
    counts = {c: int(cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, k).sum()) for c, m in masks.items()}
    best = max(counts, key=counts.get)
    if counts[best] < min_frac * crop.shape[0] * crop.shape[1]:
        return ('eteint', 0.0, counts)
    ys, xs = np.nonzero(masks[best])
    pos = ys.mean() / crop.shape[0] if vertical else xs.mean() / crop.shape[1]
    expected = {'rouge': (0.0, 0.45), 'orange': (0.25, 0.75), 'vert': (0.55, 1.0)}[best]
    coherent = expected[0] <= pos <= expected[1]
    if hard_pos and (not coherent):
        best = 'rouge' if pos < 1 / 3 else 'orange' if pos < 2 / 3 else 'vert'
    conf = counts[best] / max(1, sum(counts.values()))
    return (best, round(conf, 3), {**counts, 'position': round(pos, 2), 'coherent': coherent})


BRAKE_STATES = ['freinage', 'freinage probable', 'feux allumes', 'pas de feux']


BRAKE_COLORS = {'freinage': (0, 0, 255), 'freinage probable': (0, 120, 255), 'feux allumes': (0, 215, 255), 'pas de feux': (180, 180, 180)}


def red_blobs(crop):
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    h, s, v = (hsv[..., 0], hsv[..., 1], hsv[..., 2])
    mask = (((h <= 8) | (h >= 165)) & (s > 110) & (v > 140)).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    n, lab, stats, cent = cv2.connectedComponentsWithStats(mask)
    H, W = crop.shape[:2]
    blobs = []
    for i in range(1, n):
        area = stats[i, cv2.CC_STAT_AREA]
        if area >= 0.002 * H * W:
            vals = v[lab == i]
            blobs.append({'cx': cent[i][0] / W, 'cy': cent[i][1] / H, 'area': area, 'v': float(vals.mean()), 'v95': float(np.percentile(vals, 95))})
    return blobs


def brake_state(car_crop, scene_brightness):
    if car_crop is None or car_crop.size == 0:
        return ('pas de feux', {})
    H, W = car_crop.shape[:2]
    crop = cv2.resize(car_crop, (160, max(40, int(160 * H / W))), interpolation=cv2.INTER_AREA)
    blobs = red_blobs(crop)
    left = [b for b in blobs if b['cx'] < 0.45 and 0.2 < b['cy'] < 0.9]
    right = [b for b in blobs if b['cx'] > 0.55 and 0.2 < b['cy'] < 0.9]
    pair = None
    for a in left:
        for b in right:
            sym = abs((a['cx'] + b['cx']) / 2 - 0.5) < 0.12
            same_h = abs(a['cy'] - b['cy']) < 0.12
            similar = max(a['area'], b['area']) / max(1, min(a['area'], b['area'])) < 3
            if sym and same_h and similar and (pair is None or a['area'] + b['area'] > pair[0]['area'] + pair[1]['area']):
                pair = (a, b)
    third = any((0.4 < b['cx'] < 0.6 and b['cy'] < 0.35 and (b['v95'] >= 230) for b in blobs))
    night = scene_brightness < 70
    info = {'paire': pair is not None, '3e_feu': third, 'nuit': night, 'luminosite_paire': round((pair[0]['v'] + pair[1]['v']) / 2) if pair else None, 'coeur_paire': round(min(pair[0]['v95'], pair[1]['v95'])) if pair else None}
    if pair is None:
        return ('pas de feux', info)
    if third:
        return ('freinage', info)
    if not night:
        return ('freinage probable', info) if info['coeur_paire'] >= 245 else ('pas de feux', info)
    return ('feux allumes', info)


# ---- copied from the notebook (cell 90): Kalman filter on the feet point of a box
def box_to_z(b):
    x, y, w, h = b
    return np.array([x + w / 2, y + h, w, h], float)


def z_to_box(z):
    u, v, w, h = z[:4]
    return np.array([u - w / 2, v - h, w, h], float)


class KalmanCV:
    F = np.eye(8)
    F[:4, 4:] = np.eye(4)
    Hm = np.eye(4, 8)

    def __init__(self, z):
        self.x = np.r_[z, np.zeros(4)]
        h = z[3]
        self.P = np.diag(np.r_[[h / 10] * 4, [h / 6] * 4]) ** 2

    def predict(self):
        h = max(self.x[3], 1.0)
        Q = np.diag(np.r_[[h / 20] * 4, [h / 160] * 4]) ** 2
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + Q
        return self.x[:4]

    def update(self, z):
        R = np.diag([z[3] / 20] * 4) ** 2
        S = self.Hm @ self.P @ self.Hm.T + R
        K = self.P @ self.Hm.T @ np.linalg.inv(S)
        self.x = self.x + K @ (z - self.Hm @ self.x)
        self.P = (np.eye(8) - K @ self.Hm) @ self.P

    def future(self, n):
        return self.x[:2] + n * self.x[4:6]

