"""M3 v2: compare the notebook's sign localisation with corrected variants on the Gazebo ground truth.

Variants
  A  notebook  : close 5x5 + open 5x5 (as in projet_cv401.ipynb, cell 30)
  B  no-open   : close 5x5 only
  C  small-open: close 3x3 + open 3x3
  B + contexte : no opening, plus rejection of candidates whose centre lies inside a YOLO box of a person, rider, vehicle or traffic light (conf >= 0.3)
Classifier: the notebook CNN (sign_cnn.keras), conf >= 0.8, NMS, unchanged.
Timing: Keras model.predict() (notebook) vs a direct model call (model(x, training=False)).
"""
import glob, json, re, sys, time
import cv2, numpy as np, pandas as pd

sys.path.insert(0, "/home/claude/repo"); sys.path.insert(0, "/home/claude/fulltest")
import demo, nbfuncs as N
from ultralytics import YOLO
import keras

RUN = "/home/claude/sim/run_full3"
OUT = "/home/claude/fulltest/out_m3v2"
import os; os.makedirs(OUT, exist_ok=True)
yolo = YOLO("/home/claude/repo/models/users_yolo11n.pt")
cnn = keras.models.load_model("/home/claude/v12r/models/sign_cnn.keras")
VEH = {"car", "bus", "truck", "train", "person", "rider", "bike", "motor", "traffic light"}   # objects that are never a sign

def candidates(img, k_close=5, k_open=5, min_side=16, max_frac=0.3):
    """Same as the notebook's sign_candidates, with the morphology sizes as parameters (k_open=0: no opening)."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    red = cv2.inRange(hsv, (0, 90, 60), (10, 255, 255)) | cv2.inRange(hsv, (165, 90, 60), (180, 255, 255))
    blue = cv2.inRange(hsv, (100, 120, 50), (130, 255, 255))
    H, W = img.shape[:2]; boxes = []
    kc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_close, k_close))
    ko = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_open, k_open)) if k_open else None
    for mask in (red, blue):
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kc)
        if ko is not None:
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, ko)
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in cnts:
            x, y, w, h = cv2.boundingRect(c)
            if w < min_side or h < min_side or w > max_frac * W or h > max_frac * H: continue
            if not 0.6 < w / h < 1.6: continue
            if cv2.contourArea(c) / (w * h) < 0.3: continue
            m = int(0.1 * max(w, h))
            boxes.append((max(0, x - m), max(0, y - m), min(W, x + w + m) - max(0, x - m), min(H, y + h + m) - max(0, y - m)))
    return boxes

def vehicle_boxes(img, conf=0.3):
    r = yolo.predict(img, imgsz=1280, conf=conf, verbose=False)[0]
    return [(int(x1), int(y1), int(x2 - x1), int(y2 - y1)) for (x1, y1, x2, y2), c in zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist())
            if str(yolo.names[int(c)]).lower() in VEH]

def in_vehicle(b, vboxes):
    cx, cy = b[0] + b[2] / 2, b[1] + b[3] / 2
    return any(vx <= cx <= vx + vw and vy <= cy <= vy + vh for vx, vy, vw, vh in vboxes)

def classify(img, boxes, direct=True, conf_thr=0.8):
    if not boxes: return [], 0.0
    crops = np.array([cv2.resize(N.clahe_bgr(img[y:y + h, x:x + w]), (N.IMG, N.IMG)) for x, y, w, h in boxes])
    x = crops[..., ::-1].astype(np.float32)
    t0 = time.perf_counter()
    probs = np.asarray(cnn(x, training=False)) if direct else cnn.predict(x, verbose=0)
    dt = (time.perf_counter() - t0) * 1e3
    cls, conf = probs.argmax(1), probs.max(1)
    sel = [i for i in range(len(boxes)) if conf[i] >= conf_thr]
    keep = [sel[k] for k in N.nms([boxes[i] for i in sel], conf[sel])] if sel else []
    return [dict(box=boxes[i], class_id=int(cls[i]), label=N.SIGN_CLASSES[cls[i]], confidence=float(conf[i])) for i in keep], dt

VARIANTS = {"A notebook (ouverture 5x5)": (5, 5, False), "B sans ouverture": (5, 0, False), "C ouverture 3x3": (3, 3, False),
            "B + contexte YOLO": (5, 0, True)}

def run_bench():
    GT = json.load(open(f"{RUN}/gt.json"))
    def gt_for(t):
        k = min(GT, key=lambda s: abs(float(s) - t))
        return [(int(l), x1, y1, x2 - x1, y2 - y1) for l, x1, y1, x2, y2 in GT[k]] if abs(float(k) - t) < 0.05 else []
    frames = sorted(glob.glob(f"{RUN}/*.ppm"))
    rows, fp_rows, isa_rows, t_rows = [], [], [], []
    isas = {v: N.ISA() for v in VARIANTS}
    for i, f in enumerate(frames):
        t = float(re.search(r"_t([\d.]+)\.ppm", f).group(1)); img = cv2.imread(f); g = gt_for(t)
        vboxes = vehicle_boxes(img)
        gs = [b for b in g if b[0] in (5, 6) and b[4] >= 8]
        for v, (kc, ko, vf) in VARIANTS.items():
            t0 = time.perf_counter(); boxes = candidates(img, kc, ko); t_c = (time.perf_counter() - t0) * 1e3
            if vf: boxes = [b for b in boxes if not in_vehicle(b, vboxes)]
            signs, t_cls = classify(img, boxes, direct=True)
            for b in gs:
                hit = [s for s in signs if N.iou(s["box"], b[1:]) > 0.2]
                rows.append(dict(variante=v, t=t, h=b[4], vrai=5 if b[0] == 5 else 6, detecte=bool(hit),
                                 juste=bool(hit) and hit[0]["label"] == ("Limite 50" if b[0] == 5 else "Limite 30")))
            fp_rows.append(dict(variante=v, t=t, faux=sum(not any(N.iou(s["box"], b[1:]) > 0.2 for b in gs) for s in signs)))
            isa_rows.append(dict(variante=v, t=t, limite=isas[v].update([(s["class_id"], s["confidence"]) for s in signs])))
            if v == "A notebook (ouverture 5x5)":
                boxesA = boxes
        # timing: same candidates, notebook predict() vs direct call
        _, t_pred = classify(img, boxesA, direct=False); _, t_dir = classify(img, boxesA, direct=True)
        t_rows.append(dict(t=t, n=len(boxesA), predict_ms=t_pred, appel_direct_ms=t_dir))
        if i % 50 == 0: print(i, flush=True)
    R, F, I, T = map(pd.DataFrame, (rows, fp_rows, isa_rows, t_rows))
    for n, d in dict(panneaux=R, faux=F, isa=I, temps=T).items(): d.to_csv(f"{OUT}/{n}.csv", index=False)
    R["taille"] = pd.cut(R.h, [0, 15, 25, 1e9], right=False, labels=["< 15 px", "15-25 px", ">= 25 px"])
    S = R.groupby(["variante", "taille"], observed=True).agg(n=("detecte", "size"), detectes=("detecte", "mean"), justes=("juste", "mean")).round(3)
    S.to_csv(f"{OUT}/resume_tailles.csv"); print(S)
    print(F.groupby("variante").faux.agg(["sum", "mean"]).round(3))
    print(I.groupby("variante").apply(lambda d: d[["t", "limite"]].drop_duplicates("limite").to_dict("records"), include_groups=False))
    print(T[T.n > 0][["predict_ms", "appel_direct_ms"]].median().round(1), "frames with candidates:", (T.n > 0).sum())

if __name__ == "__main__":
    run_bench()
