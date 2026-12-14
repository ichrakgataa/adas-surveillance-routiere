import os, json, time, math, numpy as np, cv2, pandas as pd, joblib

SEED=42
from collections import deque, Counter
from scipy.optimize import linear_sum_assignment
import unicodedata
IMG = 64
def clahe_bgr(img, clip=2.0, tiles=(8, 8)):
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=clip, tileGridSize=tiles).apply(l)
    return cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)
def ascii_txt(s):
    return unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()
def iou(a, b):
    ax2, ay2, bx2, by2 = a[0]+a[2], a[1]+a[3], b[0]+b[2], b[1]+b[3]
    iw, ih = max(0, min(ax2, bx2) - max(a[0], b[0])), max(0, min(ay2, by2) - max(a[1], b[1]))
    inter = iw * ih
    return inter / (a[2]*a[3] + b[2]*b[3] - inter + 1e-9)


rng_c = np.random.default_rng(SEED)

hog = cv2.HOGDescriptor((64, 64), (16, 16), (8, 8), (8, 8), 9)

_hog_one = lambda g: hog.compute(g).ravel()

def hog_features(X):
    return np.array([_hog_one(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)) for im in X], dtype=np.float32)

_SC = json.load(open('/home/claude/repo/models/sign_classes.json'))

SIGN_CLASSES = _SC if isinstance(_SC, list) else [_SC[str(k)] if str(k) in _SC else _SC[k] for k in sorted(_SC, key=lambda z:int(z))]

svm = joblib.load('/home/claude/repo/models/sign_hog_svm.joblib')['svm']

def predict_svm_one(img):
    return svm.predict(hog_features([img]))[0]



# ---- cell 6
def estimate_noise(gray):
    M = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float32)
    conv = cv2.filter2D(gray.astype(np.float32), -1, M)[1:-1, 1:-1]
    H, W = gray.shape
    return float(np.sqrt(np.pi / 2) * np.abs(conv).sum() / (6 * (W - 2) * (H - 2)))

def impulse_ratio(gray):
    med = cv2.medianBlur(gray, 3)
    extreme = (gray <= 15) | (gray >= 240)
    return float(np.mean(extreme & (np.abs(gray.astype(np.int16) - med.astype(np.int16)) > 60)))

NOISE_CFG = {'sigma_low': 4.0, 'sigma_high': 10.0, 'impulse': 0.003}

def denoise_adaptive(img, cfg=None):
    cfg = cfg or NOISE_CFG
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    imp = impulse_ratio(gray)
    if imp > cfg['impulse']:
        k = 3 if imp < 0.2 else 5
        return (cv2.medianBlur(img, k), {'bruit': 'impulsionnel', 'sigma': None, 'impulse': imp, 'filtre': f'médian {k}x{k}'})
    sigma = estimate_noise(gray)
    if sigma < cfg['sigma_low']:
        return (img.copy(), {'bruit': 'faible', 'sigma': sigma, 'impulse': imp, 'filtre': 'aucun'})
    k = 3 if sigma < cfg['sigma_high'] else 5
    return (cv2.GaussianBlur(img, (k, k), 0), {'bruit': 'gaussien', 'sigma': sigma, 'impulse': imp, 'filtre': f'gaussien {k}x{k}'})

def preprocess_frame(image, return_info=False):
    den, info = denoise_adaptive(image)
    out = clahe_bgr(den, clip=2.0, tiles=(8, 8))
    return (out, info) if return_info else out

def psnr(ref, img):
    mse = np.mean((ref.astype(np.float64) - img.astype(np.float64)) ** 2)
    return 99.0 if mse == 0 else float(10 * np.log10(255 ** 2 / mse))

def entropy(gray):
    p = np.bincount(gray.ravel(), minlength=256) / gray.size
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())

def add_gaussian(img, s, rng):
    return np.clip(img.astype(np.float32) + rng.normal(0, s, img.shape), 0, 255).astype(np.uint8)

def add_salt_pepper(img, p, rng):
    out = img.copy()
    r = rng.random(img.shape[:2])
    out[r < p / 2] = 0
    out[r > 1 - p / 2] = 255
    return out

def load_small(p, width=1280):
    img = cv2.imread(p)
    if img is not None and img.shape[1] > width:
        img = cv2.resize(img, (width, int(img.shape[0] * width / img.shape[1])))
    return img

# ---- cell 12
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

# ---- cell 30
def sign_candidates(img_bgr, min_side=16, max_frac=0.3):
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    red = cv2.inRange(hsv, (0, 90, 60), (10, 255, 255)) | cv2.inRange(hsv, (165, 90, 60), (180, 255, 255))
    blue = cv2.inRange(hsv, (100, 120, 50), (130, 255, 255))
    H, W = img_bgr.shape[:2]
    boxes = []
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    for mask in (red, blue):
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in cnts:
            x, y, w, h = cv2.boundingRect(c)
            if w < min_side or h < min_side or w > max_frac * W or (h > max_frac * H):
                continue
            if not 0.6 < w / h < 1.6:
                continue
            if cv2.contourArea(c) / (w * h) < 0.3:
                continue
            m = int(0.1 * max(w, h))
            boxes.append((max(0, x - m), max(0, y - m), min(W, x + w + m) - max(0, x - m), min(H, y + h + m) - max(0, y - m)))
    return boxes

def nms(boxes, scores, iou_thr=0.3):
    if len(boxes) == 0:
        return []
    b = np.array(boxes, dtype=np.float32)
    s = np.array(scores)
    x1, y1, x2, y2 = (b[:, 0], b[:, 1], b[:, 0] + b[:, 2], b[:, 1] + b[:, 3])
    areas = (x2 - x1) * (y2 - y1)
    order = s.argsort()[::-1]
    keep = []
    while order.size:
        i = order[0]
        keep.append(int(i))
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-09)
        order = order[1:][iou < iou_thr]
    return keep

def detect_signs(image, model, class_names=SIGN_CLASSES, conf_thr=0.8):
    out = image.copy()
    boxes = sign_candidates(image)
    if not boxes:
        return (out, [])
    crops = np.array([cv2.resize(clahe_bgr(image[y:y + h, x:x + w]), (IMG, IMG)) for x, y, w, h in boxes])
    probs = model.predict(crops[..., ::-1].astype(np.float32), verbose=0)
    cls, conf = (probs.argmax(1), probs.max(1))
    sel = [i for i in range(len(boxes)) if conf[i] >= conf_thr]
    keep = [sel[k] for k in nms([boxes[i] for i in sel], conf[sel])] if sel else []
    signs = []
    for i in keep:
        x, y, w, h = boxes[i]
        signs.append({'label': class_names[cls[i]], 'class_id': int(cls[i]), 'confidence': float(conf[i]), 'box': (int(x), int(y), int(w), int(h))})
        cv2.rectangle(out, (x, y), (x + w, y + h), (0, 215, 255), 2)
        cv2.putText(out, ascii_txt(f'{class_names[cls[i]]} {conf[i]:.0%}'), (x, max(12, y - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 215, 255), 2)
    return (out, signs)

# ---- cell 67
def cond_night(img):
    out = np.power(img / 255.0, 2.2) * 255 * 0.7 + rng_c.normal(0, 6, img.shape)
    return np.clip(out, 0, 255).astype(np.uint8)

def cond_rain(img):
    H, W = img.shape[:2]
    layer = np.zeros((H, W), np.uint8)
    n, length = (int(H * W / 1500), max(4, H // 30))
    for _ in range(n):
        x, y = (int(rng_c.integers(0, W)), int(rng_c.integers(0, H)))
        cv2.line(layer, (x, y), (x + length // 4, y + length), 200, 1)
    layer = cv2.blur(layer, (3, 3))
    base = cv2.GaussianBlur(img, (3, 3), 0) * 0.85
    return np.clip(base + layer[..., None] * 0.35, 0, 255).astype(np.uint8)

def cond_fog(img):
    H, W = img.shape[:2]
    t = np.linspace(0.35, 0.75, H)[:, None, None]
    return np.clip(img * t + 200 * (1 - t), 0, 255).astype(np.uint8)

def cond_blur(img):
    k = np.zeros((9, 9), np.float32)
    k[4, :] = 1 / 9
    return cv2.filter2D(img, -1, k)

def mean_L(p):
    im = cv2.imread(p)
    return 255 if im is None else cv2.cvtColor(im, cv2.COLOR_BGR2LAB)[..., 0].mean()

N_COND = 150

# ---- cell 78
TL_STATES = ['rouge', 'orange', 'vert', 'eteint']

TL_COLORS = {'rouge': (0, 0, 255), 'orange': (0, 165, 255), 'vert': (0, 200, 0), 'eteint': (160, 160, 160)}

def classify_traffic_light(crop, min_frac=0.03):
    if crop is None or crop.size == 0:
        return ('eteint', 0.0, {})
    h, w = crop.shape[:2]
    vertical = h >= w
    crop = cv2.resize(crop, (24, 48) if vertical else (48, 24), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    v_thr = min(240, max(150, float(np.median(hsv[..., 2])) + 40))
    lit = (hsv[..., 1] > 90) & (hsv[..., 2] > v_thr)
    hue = hsv[..., 0]
    masks = {'rouge': lit & ((hue <= 10) | (hue >= 160)), 'orange': lit & (hue > 10) & (hue <= 35), 'vert': lit & (hue >= 40) & (hue <= 100)}
    k = np.ones((2, 2), np.uint8)
    counts = {c: int(cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, k).sum()) for c, m in masks.items()}
    total = sum(counts.values())
    best = max(counts, key=counts.get)
    if counts[best] < min_frac * crop.shape[0] * crop.shape[1]:
        return ('eteint', 0.0, counts)
    ys, xs = np.nonzero(masks[best])
    pos = ys.mean() / crop.shape[0] if vertical else xs.mean() / crop.shape[1]
    expected = {'rouge': (0.0, 0.45), 'orange': (0.25, 0.75), 'vert': (0.55, 1.0)}[best]
    coherent = expected[0] <= pos <= expected[1]
    conf = counts[best] / max(1, total)
    return (best, round(conf * (1.0 if coherent else 0.7), 3), {**counts, 'position': round(pos, 2), 'coherent': coherent})

def tl_label_path(p):
    return os.path.splitext(p.replace(f'{os.sep}images{os.sep}', f'{os.sep}labels{os.sep}'))[0] + '.txt'

def tl_boxes(img_path, W, H, min_h=16):
    out = []
    lp = tl_label_path(img_path)
    if not os.path.exists(lp):
        return out
    for line in open(lp):
        q = line.split()
        if len(q) < 5 or int(q[0]) not in TL_IDS:
            continue
        c, cx, cy, w, h = (int(q[0]), *map(float, q[1:5]))
        x, y, bw, bh = (int((cx - w / 2) * W), int((cy - h / 2) * H), int(w * W), int(h * H))
        if max(bw, bh) >= min_h:
            out.append((c, max(0, x), max(0, y), bw, bh))
    return out

def read_traffic_lights(image, boxes):
    out, lights = (image.copy(), [])
    for x, y, w, h in boxes:
        state, conf, _ = classify_traffic_light(image[y:y + h, x:x + w])
        lights.append({'state': state, 'confidence': conf, 'box': (x, y, w, h)})
        cv2.rectangle(out, (x, y), (x + w, y + h), TL_COLORS[state], 2)
        cv2.putText(out, state, (x, max(12, y - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, TL_COLORS[state], 2)
    return (out, lights)

# ---- cell 80
TL_MAP = {'red': 'rouge', 'yellow': 'orange', 'green': 'vert', 'none': 'eteint'}

classify_traffic_light_v1 = classify_traffic_light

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

def macro_f1(y, p):
    from sklearn.metrics import f1_score
    return f1_score(y, p, labels=TL_STATES, average='macro', zero_division=0)

# ---- cell 84
FIG_DIR = '/kaggle/working/figures'

BDD_DIR = '/kaggle/input/datasets/a7madmostafa/bdd100k-yolo'

BR_ROOT = BDD_DIR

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

def br_label_path(p):
    return os.path.splitext(p.replace(f'{os.sep}images{os.sep}', f'{os.sep}labels{os.sep}'))[0] + '.txt'

def vehicles_ahead(img_path, W, H, min_w=70):
    out = []
    lp = br_label_path(img_path)
    if not os.path.exists(lp):
        return out
    for line in open(lp):
        q = line.split()
        if len(q) < 5 or int(q[0]) not in VEH_IDS:
            continue
        cx, cy, w, h = map(float, q[1:5])
        if 0.25 < cx < 0.75 and w * W >= min_w:
            out.append((max(0, int((cx - w / 2) * W)), max(0, int((cy - h / 2) * H)), int(w * W), int(h * H)))
    return out

def read_brake_lights(image, boxes):
    out, res = (image.copy(), [])
    lum = float(cv2.cvtColor(image, cv2.COLOR_BGR2HSV)[..., 2].mean())
    for x, y, w, h in boxes:
        state, info = brake_state(image[y:y + h, x:x + w], lum)
        res.append({'state': state, 'box': (x, y, w, h), **info})
        cv2.rectangle(out, (x, y), (x + w, y + h), BRAKE_COLORS[state], 3)
        cv2.putText(out, state, (x, max(14, y - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, BRAKE_COLORS[state], 2)
    return (out, res)

# ---- cell 90
def read_mot(path, gt=False):
    cols = ['frame', 'id', 'x', 'y', 'w', 'h', 'conf', 'cls', 'vis']
    df = pd.read_csv(path, header=None).iloc[:, :9]
    df.columns = cols[:df.shape[1]]
    if gt:
        df = df[(df['cls'] == 1) & (df['conf'] == 1)]
    return df

def box_to_z(b):
    x, y, w, h = b
    return np.array([x + w / 2, y + h, w, h], float)

def z_to_box(z):
    u, v, w, h = z[:4]
    return np.array([u - w / 2, v - h, w, h], float)

def iou_matrix(A, B):
    if len(A) == 0 or len(B) == 0:
        return np.zeros((len(A), len(B)))
    A, B = (np.asarray(A, float), np.asarray(B, float))
    ax2, ay2 = (A[:, 0] + A[:, 2], A[:, 1] + A[:, 3])
    bx2, by2 = (B[:, 0] + B[:, 2], B[:, 1] + B[:, 3])
    iw = np.clip(np.minimum(ax2[:, None], bx2[None]) - np.maximum(A[:, 0][:, None], B[:, 0][None]), 0, None)
    ih = np.clip(np.minimum(ay2[:, None], by2[None]) - np.maximum(A[:, 1][:, None], B[:, 1][None]), 0, None)
    inter = iw * ih
    union = (A[:, 2] * A[:, 3])[:, None] + (B[:, 2] * B[:, 3])[None] - inter
    return inter / np.maximum(union, 1e-09)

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

class Track:
    _next = 1

    def __init__(self, z, frame):
        self.kf = KalmanCV(z)
        self.id = Track._next
        Track._next += 1
        self.hits, self.miss, self.first = (1, 0, frame)
        self.hist = [(frame, z[0], z[1])]

class SimpleSORT:

    def __init__(self, fps, iou_min=0.3, min_hits=3):
        self.iou_min, self.min_hits = (iou_min, min_hits)
        self.max_age = max(3, int(round(fps / 3)))
        self.tracks = []

    def step(self, dets, frame):
        preds = np.array([z_to_box(t.kf.predict()) for t in self.tracks]).reshape(-1, 4)
        iou = iou_matrix(preds, dets)
        matched_t, matched_d = (set(), set())
        if iou.size:
            rows, cols = linear_sum_assignment(-iou)
            for r, c in zip(rows, cols):
                if iou[r, c] >= self.iou_min:
                    t = self.tracks[r]
                    z = box_to_z(dets[c])
                    t.kf.update(z)
                    t.hits += 1
                    t.miss = 0
                    t.hist.append((frame, z[0], z[1]))
                    matched_t.add(r)
                    matched_d.add(c)
        for r, t in enumerate(self.tracks):
            if r not in matched_t:
                t.miss += 1
        for c in range(len(dets)):
            if c not in matched_d:
                self.tracks.append(Track(box_to_z(dets[c]), frame))
        self.tracks = [t for t in self.tracks if t.miss <= self.max_age]
        return [t for t in self.tracks if t.miss == 0 and t.hits >= self.min_hits]

    def warp(self, A):
        for t in self.tracks:
            warp_kf(t.kf, A)
            t.hist = [(ff,) + tuple(A[:, :2] @ np.array([u, v]) + A[:, 2]) for ff, u, v in t.hist]

def warp_kf(kf, A):
    M, tr = (A[:, :2], A[:, 2])
    s_ = float(np.sqrt(abs(np.linalg.det(M))))
    T = np.zeros((8, 8))
    T[0:2, 0:2] = M
    T[2:4, 2:4] = s_ * np.eye(2)
    T[4:6, 4:6] = M
    T[6:8, 6:8] = s_ * np.eye(2)
    kf.x = T @ kf.x
    kf.x[0:2] += tr
    kf.P = T @ kf.P @ T.T

def corridor(W, H):
    return np.array([[0.3 * W, H], [0.7 * W, H], [0.56 * W, 0.55 * H], [0.44 * W, 0.55 * H]], np.float32)

def inside(poly, p):
    return cv2.pointPolygonTest(poly, (float(p[0]), float(p[1])), False) >= 0

def risk_level(poly, now, futures):
    if inside(poly, now):
        return 'DANS LE COULOIR'
    if any((inside(poly, f) for f in futures)):
        return 'RISQUE CROISEMENT'
    return 'OK'

RISK_COLORS = {'OK': (0, 200, 0), 'RISQUE CROISEMENT': (0, 165, 255), 'DANS LE COULOIR': (0, 0, 255)}

HORIZONS = [0.5, 1.0, 2.0]

# ---- cell 94
def eval_prediction(seq, step=5):
    gt = read_mot(f"{seq['dir']}/gt/gt.txt", gt=True)
    fps = seq['fps']
    warm = max(2, int(round(fps / 2)))
    nH = {H: int(round(H * fps)) for H in HORIZONS}
    poly = corridor(seq['W'], seq['H'])
    rows, alerts = ([], [])
    for pid, g in gt.groupby('id'):
        g = g.sort_values('frame')
        boxes = {int(r.frame): (r.x, r.y, r.w, r.h) for r in g.itertuples()}
        f0, f1 = (min(boxes), max(boxes))
        kf, n_obs, feet = (None, 0, {})
        for f in range(f0, f1 + 1):
            if kf is not None:
                kf.predict()
            if f in boxes:
                z = box_to_z(boxes[f])
                feet[f] = z[:2]
                if kf is None:
                    kf = KalmanCV(z)
                else:
                    kf.update(z)
                n_obs += 1
            if n_obs < warm or f not in boxes or (f - f0) % step:
                continue
            now, h_now = (feet[f], boxes[f][3])
            past = feet.get(f - warm)
            v_raw = (now - past) / warm if past is not None else None
            for H, n in nH.items():
                if f + n not in boxes:
                    continue
                true = box_to_z(boxes[f + n])[:2]
                preds = {'immobile': now, 'Kalman': kf.future(n)}
                if v_raw is not None:
                    preds['vitesse brute'] = now + n * v_raw
                for name, p in preds.items():
                    e = float(np.linalg.norm(p - true))
                    rows.append({'seq': seq['name'], 'camera': seq['camera'], 'horizon_s': H, 'methode': name, 'err_px': e, 'err_hauteurs': e / max(h_now, 1)})
            if not inside(poly, now) and f + nH[2.0] <= f1:
                real = any((inside(poly, box_to_z(boxes[ff])[:2]) for ff in range(f + 1, f + nH[2.0] + 1) if ff in boxes))
                rec = {'seq': seq['name'], 'reel': real}
                rec['Kalman'] = any((inside(poly, kf.future(nH[H])) for H in HORIZONS))
                rec['vitesse brute'] = v_raw is not None and any((inside(poly, now + nH[H] * v_raw) for H in HORIZONS))
                alerts.append(rec)
    return (pd.DataFrame(rows), pd.DataFrame(alerts))

# ---- cell 104
def step_confirm(trk, dets, frame, k, n, A=None, coast=0):
    if A is not None:
        trk.warp(A)
    trk.step(dets, frame)
    out = []
    for t in trk.tracks:
        if not hasattr(t, 'recent'):
            t.recent = deque(maxlen=n)
        t.recent.append(t.miss == 0)
        if t.miss <= coast and sum(t.recent) >= k:
            out.append(z_to_box(t.kf.x))
    return np.array(out, float).reshape(-1, 4)

def yolo_on_mot(seq):
    out = {}
    for f in range(1, seq['n'] + 1):
        img = cv2.imread(f"{seq['dir']}/{seq['imdir']}/{f:06d}{seq['ext']}")
        if img is None:
            continue
        _, users = detect_users_yolo(yolo_input(img), conf=0.05)
        out[f] = np.array([list(u['box']) + [u['confidence']] for u in users], float).reshape(-1, 5)
    return out

def eval_confirm(seq, dets_by_f, conf, k, n, coast=0):
    gt = read_mot(f"{seq['dir']}/gt/gt.txt")
    ev_mask = (gt['cls'] == 1) & (gt['conf'] == 1)
    ev_by = {f: g[['x', 'y', 'w', 'h']].values for f, g in gt[ev_mask].groupby('frame')}
    ig_by = {f: g[['x', 'y', 'w', 'h']].values for f, g in gt[~ev_mask].groupby('frame')}
    Track._next = 1
    trk = SimpleSORT(seq['fps'], min_hits=1)
    cmc = CMC.get(seq['name']) if 'CMC' in globals() else None
    tp = fp = fn = 0
    for f in range(1, seq['n'] + 1):
        d = dets_by_f.get(f, np.zeros((0, 5)))
        d = d[d[:, 4] >= conf][:, :4]
        A = cmc[f] if cmc is not None and f > 1 and (f in cmc) else None
        out = step_confirm(trk, d, f, k, n, A, coast)
        g = ev_by.get(f, np.zeros((0, 4)))
        m = []
        iou = iou_matrix(g, out)
        if iou.size:
            r, c = linear_sum_assignment(-iou)
            m = [(i, j) for i, j in zip(r, c) if iou[i, j] >= 0.5]
        tp += len(m)
        fn += len(g) - len(m)
        un = [j for j in range(len(out)) if j not in {jj for _, jj in m}]
        ig = ig_by.get(f)
        if un and ig is not None and len(ig):
            fp += int((iou_matrix(out[un], ig).max(axis=1) < 0.5).sum())
        else:
            fp += len(un)
    P, R = (tp / max(tp + fp, 1), tp / max(tp + fn, 1))
    return {'VP': tp, 'FP': fp, 'FN': fn, 'images': seq['n'], 'précision': P, 'rappel': R, 'F1': 2 * P * R / max(P + R, 1e-09), 'coût': COST_FN * fn + COST_FP * fp}

class AlertConfirmer:

    def __init__(self, fps, rule=None):
        self.k, self.n, self.coast = rule or ALERT_RULE
        self.trk = SimpleSORT(fps, min_hits=1)
        self.f = 0
        self.raw = 0
        self.kept = 0

    def filter(self, users):
        self.f += 1
        boxes = np.array([u['box'] for u in users], float).reshape(-1, 4)
        ok = step_confirm(self.trk, boxes, self.f, self.k, self.n)
        keep = [u for u in users if len(ok) and iou_matrix(np.array([u['box']], float), ok).max() >= 0.5]
        self.raw += len(users)
        self.kept += len(keep)
        return keep

# ---- cell 108
SPEED_CLASSES = {0: 20, 1: 30, 2: 50, 3: 60, 4: 70, 5: 80, 7: 100, 8: 120}

END_CLASSES = {6, 32}

class ISA:

    def __init__(self, conf_thr=0.9, votes=2, window=5):
        self.conf_thr, self.votes = (conf_thr, votes)
        self.hist = deque(maxlen=window)
        self.limit = None

    def update(self, signs):
        seen = [SPEED_CLASSES[c] for c, p in signs if c in SPEED_CLASSES and p >= self.conf_thr]
        ends = [c for c, p in signs if c in END_CLASSES and p >= self.conf_thr]
        self.hist.append(seen[0] if seen else 'fin' if ends else None)
        counts = Counter((h for h in self.hist if h is not None))
        if counts:
            best, n = counts.most_common(1)[0]
            if n >= self.votes:
                self.limit = None if best == 'fin' else best
        return self.limit

    def alert(self, speed):
        if self.limit is None:
            return 'limite inconnue'
        if speed > self.limit + 10:
            return 'DEPASSEMENT'
        if speed > self.limit + 3:
            return 'ATTENTION'
        return 'OK'

# ---- cell 51 (copied)
def match_users(users, gts, thr=0.3):
    used, fp = set(), 0
    for u in sorted(users, key=lambda u: -u["confidence"]):
        j = max(range(len(gts)), key=lambda j: iou(u["box"], gts[j]), default=None)
        if j is not None and j not in used and iou(u["box"], gts[j]) >= thr:
            used.add(j)
        else:
            fp += 1
    return used, fp
