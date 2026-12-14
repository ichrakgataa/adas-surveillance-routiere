"""Final demo: the full system BEFORE (defence version) and AFTER (improvements), side by side on the 3D bench,
with the simulator's exact boxes as ground truth. Same YOLO, same extensions; only M3 (signs) and the traffic-light
classifier differ.

AVANT : M3 of the notebook (5x5 opening, no context filter), traffic lights by HSV rules (classify_tl_v2)
APRES : M3 v2 (no opening + YOLO-context filter), traffic lights by the learned CNN (models/feux_cnn.keras)
"""
import glob, json, re, sys, time, os
import cv2, numpy as np, pandas as pd
sys.path.insert(0, "/home/claude/colab2")
import core_loader as C, core_pipeline as P
from ultralytics import YOLO
import keras

RUN = "/home/claude/sim/run_full3"
OUT = "/home/claude/final_demo/out"; os.makedirs(OUT, exist_ok=True)
N, _, _ = C.load_notebook_functions("/home/claude/repo/projet_cv401.ipynb")
yolo = YOLO("/home/claude/repo/models/users_yolo11n.pt")
sign_cnn = keras.models.load_model("/home/claude/v12r/models/sign_cnn.keras")
tl_cnn = keras.models.load_model("/home/claude/kres2/feux_cnn.keras")
classes = json.load(open("/home/claude/repo/models/sign_classes.json"))
base = dict(imgsz=1280, conf=0.10, device="cpu", device_name="CPU", lanes=True, signs=True, svm_margin=1.0,
            camera_motion_compensation=True, track_min_hits=3, horizon_s=1.0, trail_len=15, brake_max_vehicles=4,
            aeb_confirm_s=0.2, aeb_hold_s=0.6, aeb_near_frac=0.12, panel_width=380, target_fps=0, start_s=0, max_seconds=0,
            part_seconds=60, resume=False, max_width=1280)
pipes = {"AVANT": P.ADASVideo(N, yolo, {**base, "signs_v2": False, "tl_cnn": False}, sign_classes=classes, cnn=sign_cnn, tl_cnn=None),
         "APRES": P.ADASVideo(N, yolo, {**base, "signs_v2": True, "tl_cnn": True}, sign_classes=classes, cnn=sign_cnn, tl_cnn=tl_cnn)}
GT = json.load(open(f"{RUN}/gt.json"))
def gt_for(t):
    k = min(GT, key=lambda s: abs(float(s) - t))
    return [(int(l), x1, y1, x2 - x1, y2 - y1) for l, x1, y1, x2, y2 in GT[k]] if abs(float(k) - t) < 0.05 else []
iou = P.iou
frames = sorted(glob.glob(f"{RUN}/*.ppm"))
for p in pipes.values(): p.reset(5.0)
rows = {k: [] for k in pipes}; writer = None
for i, f in enumerate(frames):
    t = float(re.search(r"_t([\d.]+)\.ppm", f).group(1)); img = cv2.imread(f); g = gt_for(t)
    gs = [b for b in g if b[0] in (5, 6) and b[4] >= 8]; gl = [b for b in g if b[0] in (3, 4) and b[4] >= 6]
    views = []
    for name, pipe in pipes.items():
        t0 = time.perf_counter(); R = pipe.process(img); dt = time.perf_counter() - t0
        for b in gs:
            hit = [s for s in R["signs"] if iou(s["box"], b[1:]) > 0.2]
            rows[name].append(dict(kind="panneau", t=t, h=b[4], ok=bool(hit) and hit[0]["label"] == ("Limite 50" if b[0] == 5 else "Limite 30"), found=bool(hit)))
        rows[name].append(dict(kind="faux_panneaux", t=t, n=sum(not any(iou(s["box"], b[1:]) > 0.2 for b in gs) for s in R["signs"])))
        for b in gl:
            m = [d for d in R["lights"] if iou(d["box"], b[1:]) >= 0.3]
            if m:
                rows[name].append(dict(kind="feu", t=t, vrai="rouge" if b[0] == 3 else "vert", predit=m[0]["state"]))
        rows[name].append(dict(kind="isa", t=t, limite=R["limit"], aeb=R["aeb"]))
        rows[name].append(dict(kind="temps", t=t, total=dt * 1e3, **{f"t_{k}": v for k, v in R["t"].items()}))
        v = pipe.draw(img, R, 1 / max(dt, 1e-6))
        bar = np.full((44, v.shape[1], 3), (30, 30, 30), np.uint8)
        label = "AVANT : version de la soutenance" if name == "AVANT" else "APRES : panneaux M3 v2 + feux CNN"
        cv2.putText(bar, label, (14, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (90, 200, 255) if name == "APRES" else (200, 200, 200), 2, cv2.LINE_AA)
        views.append(np.vstack([bar, v]))
    frame = np.hstack([views[0], np.full((views[0].shape[0], 8, 3), 255, np.uint8), views[1]])
    frame = cv2.resize(frame, (1920, int(frame.shape[0] * 1920 / frame.shape[1])) if frame.shape[1] > 1920 else frame.shape[1::-1], interpolation=cv2.INTER_AREA)
    frame = frame[: frame.shape[0] // 2 * 2, : frame.shape[1] // 2 * 2]
    if writer is None:
        writer = cv2.VideoWriter(f"{OUT}/raw.mp4", cv2.VideoWriter_fourcc(*"mp4v"), 5.0, frame.shape[1::-1])
    writer.write(frame)
    if i % 50 == 0: print(i, flush=True)
writer.release()
for k, r in rows.items(): pd.DataFrame(r).to_csv(f"{OUT}/mesures_{k}.csv", index=False)
print("done")
