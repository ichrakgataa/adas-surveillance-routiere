from nbfuncs import *

import nbfuncs as _N
import time

PED  = {'person', 'persons', 'people', 'pedestrian', 'pedestrians', 'persona', 'pessoa'}

CYC  = {'cyclist', 'rider'}

BIKE = {'bicycle', 'bike'}

YOLO_DEVICE='cpu'
COLORS = {'pieton': (0, 140, 255), 'cycliste': (255, 120, 0)}
LANE_ALERT = 0.30
USERS_THR = 0.5

YOLO_CONF=0.10

YOLO_IMGSZ=1280

M1_FOR_YOLO={'jour': False, 'nuit': False}

def overlap_ratio(a, b):
    iw = max(0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
    ih = max(0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    return iw * ih / (b[2] * b[3] + 1e-09)

def detect_users_yolo(scene, model=None, conf=None, imgsz=None, augment=False):
    model = model or yolo_model
    conf = YOLO_CONF if conf is None else conf
    imgsz = YOLO_IMGSZ if imgsz is None else imgsz
    r = model.predict(scene, imgsz=imgsz, conf=conf, augment=augment, device=YOLO_DEVICE, verbose=False)[0]
    xyxy = r.boxes.xyxy.cpu().numpy()
    cls = r.boxes.cls.cpu().numpy().astype(int)
    sc = r.boxes.conf.cpu().numpy()
    nm = [str(model.names[c]).strip().lower() for c in cls]
    to_box = lambda b: (int(b[0]), int(b[1]), int(b[2] - b[0]), int(b[3] - b[1]))
    bikes = [to_box(b) for b, n in zip(xyxy, nm) if n in BIKE or n in ('motor', 'motorcycle')]
    out, users = (scene.copy(), [])
    for b, n, s in zip(xyxy, nm, sc):
        if n in PED or n in CYC:
            box = to_box(b)
            lab = 'cycliste' if n in CYC or any((overlap_ratio(box, k) > 0.3 for k in bikes)) else 'pieton'
            users.append({'label': lab, 'confidence': float(s), 'box': box})
            cv2.rectangle(out, box[:2], (box[0] + box[2], box[1] + box[3]), COLORS[lab], 2)
            cv2.putText(out, f'{lab} {s:.0%}', (box[0], max(12, box[1] - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLORS[lab], 2)
    return (out, users)

def lum(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2LAB)[..., 0].mean()

def yolo_input(img):
    g = 'nuit' if lum(img) < 50 else 'jour'
    return preprocess_frame(img) if M1_FOR_YOLO.get(g) else img

def lane_polygon(lanes):
    L, R = (lanes.get('gauche'), lanes.get('droite'))
    return None if not (L and R) else np.array([L[:2], L[2:], R[2:], R[:2]], np.float32)

def overlay_all(clean, lanes, signs, users):
    out = draw_lanes(clean, lanes)
    for s in signs:
        x, y, w, h = s['box']
        cv2.rectangle(out, (x, y), (x + w, y + h), (0, 215, 255), 2)
        cv2.putText(out, ascii_txt(f"{s['label']} {s['confidence']:.0%}"), (x, max(14, y - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 215, 255), 2)
    for u in users:
        x, y, w, h = u['box']
        col = (0, 0, 255) if u.get('dans_voie') else COLORS[u['label']]
        cv2.rectangle(out, (x, y), (x + w, y + h), col, 3 if u.get('dans_voie') else 2)
        cv2.putText(out, ascii_txt(f"{u['label']} {u['confidence']:.0%}"), (x, max(14, y - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2)
    return out

def generate_report(lanes, signs, users, times, shape):
    H, W = shape[:2]
    off = lane_offset(lanes, W, H)
    alerts = []
    if off is not None and abs(off) > LANE_ALERT:
        alerts.append(f"écart de voie ({('à droite' if off > 0 else 'à gauche')})")
    n_in = sum((bool(u.get('dans_voie')) for u in users))
    if n_in:
        alerts.append(f'{n_in} usager(s) dans la voie')
    return {'voies': sum((v is not None for v in lanes.values())), 'position voie': None if off is None else round(off, 2), 'panneaux': len(signs), 'types de panneaux': ', '.join(sorted({s['label'] for s in signs})) or '-', 'piétons': sum((u['label'] == 'pieton' for u in users)), 'cyclistes': sum((u['label'] == 'cycliste' for u in users)), 'alertes': '; '.join(alerts) or 'RAS', **{f't {k} (ms)': round(v, 1) for k, v in times.items()}, 't total (ms)': round(sum(times.values()), 1)}

class LaneSmoother:

    def __init__(self, alpha=0.3, max_missing=8):
        self.alpha, self.max_missing = (alpha, max_missing)
        self.state = {'gauche': None, 'droite': None}
        self.missing = {'gauche': 0, 'droite': 0}

    def update(self, lanes):
        out = {}
        for side in ('gauche', 'droite'):
            new, old = (lanes.get(side), self.state[side])
            if new is not None:
                self.state[side] = np.array(new, float) if old is None else self.alpha * np.array(new, float) + (1 - self.alpha) * old
                self.missing[side] = 0
            else:
                self.missing[side] += 1
                if self.missing[side] > self.max_missing:
                    self.state[side] = None
            out[side] = None if self.state[side] is None else tuple((int(v) for v in self.state[side]))
        return out

def draw_hud(img, rep, fps):
    lines = [f"Voies : {rep['voies']}   Position : {(rep['position voie'] if rep['position voie'] is not None else '-')}", f"Panneaux : {rep['panneaux']}   Pietons : {rep['piétons']}   Cyclistes : {rep['cyclistes']}", f"Alertes : {ascii_txt(rep['alertes'])}", f'{fps:.1f} img/s']
    over = img.copy()
    cv2.rectangle(over, (10, 10), (560, 30 + 28 * len(lines)), (20, 20, 20), -1)
    img = cv2.addWeighted(over, 0.6, img, 0.4, 0)
    for k, l in enumerate(lines):
        col = (0, 0, 255) if l.startswith('Alertes') and 'RAS' not in l else (255, 255, 255)
        cv2.putText(img, ascii_txt(l), (20, 40 + 28 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.65, col, 2)
    return img

def adas_video_step(frame, smoother, confirmer=None):
    times = {}
    t = time.perf_counter()
    clean = preprocess_frame(frame)
    times['M1'] = (time.perf_counter() - t) * 1000
    t = time.perf_counter()
    _, raw_lanes = detect_lanes(clean)
    lanes = smoother.update(raw_lanes)
    times['M2'] = (time.perf_counter() - t) * 1000
    t = time.perf_counter()
    _, signs = detect_signs(clean, cnn)
    times['M3'] = (time.perf_counter() - t) * 1000
    t = time.perf_counter()
    if 'yolo_model' in globals() and yolo_model is not None:
        _, users = detect_users_yolo(yolo_input(frame), conf=CONFIRM_CONF)
        if confirmer is not None:
            users = confirmer.filter(users)
    else:
        _, users = detect_vulnerable_users(clean, users_model, thr=USERS_THR)
    times['M4'] = (time.perf_counter() - t) * 1000
    t = time.perf_counter()
    poly = lane_polygon(lanes)
    for u in users:
        x, y, w, h = u['box']
        u['dans_voie'] = poly is not None and cv2.pointPolygonTest(poly, (x + w / 2, y + h), False) >= 0
    result = overlay_all(clean, lanes, signs, users)
    times['fusion'] = (time.perf_counter() - t) * 1000
    return (result, generate_report(lanes, signs, users, times, frame.shape), raw_lanes, lanes)