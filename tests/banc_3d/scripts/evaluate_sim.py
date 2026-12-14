"""Evaluate the ADAS project's modules on the Gazebo scenario, using the simulator's ground-truth 2D boxes.
Labels: 1 pedestrian, 2 lead car (brake lights ON), 3 traffic light red, 4 traffic light green,
        5 speed-limit 50, 6 speed-limit 30, 7 parked car (lights OFF)."""
import glob, json, os, re, sys, time
import cv2, numpy as np, pandas as pd

RUN = sys.argv[1] if len(sys.argv) > 1 else "/home/claude/sim/run_full"
OUT = sys.argv[2] if len(sys.argv) > 2 else "/home/claude/fulltest/out"
os.makedirs(OUT, exist_ok=True)
sys.path.insert(0, "/home/claude/repo"); sys.path.insert(0, "/home/claude/fulltest")
import demo, nbfuncs as N
from ultralytics import YOLO
import keras
yolo = YOLO("/home/claude/repo/models/users_yolo11n.pt")
cnn = keras.models.load_model("/home/claude/v12r/models/sign_cnn.keras")
IMGSZ, CONF = 1280, 0.10
EGO_SPEED_KMH = 4 * 3.6

frames = sorted(glob.glob(f"{RUN}/*.ppm"))
GT = json.load(open(f"{RUN}/gt.json"))
def t_of(f): return float(re.search(r"_t([\d.]+)\.ppm", f).group(1))
def gt_for(t):
    k = min(GT, key=lambda s: abs(float(s) - t))
    return [(int(l), x1, y1, x2 - x1, y2 - y1) for l, x1, y1, x2, y2 in GT[k]] if abs(float(k) - t) < 0.05 else []
W, H = 960, 540
S = H / 720.0                                     # notebook thresholds are for 720p images
BINS = [("éloigné", 0, 50 * S), ("intermédiaire", 50 * S, 100 * S), ("proche", 100 * S, 1e9)]
MIN_H = 20 * S                                    # notebook keeps GT people with h >= 20 px (720p)
def dbin(h): return next(n for n, lo, hi in BINS if lo <= h < hi)
poly = demo.corridor(W, H)
def in_corr(b): return cv2.pointPolygonTest(poly, (b[0] + b[2] / 2, b[1] + b[3]), False) >= 0

# --- M2 ground truth: lane lines are at +1.75 m (centre dashes) and -1.80 m (edge line) from the camera axis
F = 480 / np.tan(1.3962634 / 2); CX, CY = 480, 270; HC, TH = 1.23, 0.035
def lane_gt_u(v, lateral):
    dv = v - CY
    X = HC * (F * np.cos(TH) - dv * np.sin(TH)) / (dv * np.cos(TH) + F * np.sin(TH))
    zc = X * np.cos(TH) + HC * np.sin(TH)
    return CX + F * (-lateral) / zc

conds = {"jour": lambda im: im, "nuit (simulée)": N.cond_night, "pluie (simulée)": N.cond_rain, "brouillard (simulé)": N.cond_fog}
ped_rows, lane_rows, sign_rows, tl_rows, br_rows, alert_rows, times = [], [], [], [], [], [], []
isa, isa_rows = N.ISA(), []
for i, f in enumerate(frames):
    t = t_of(f); img = cv2.imread(f); g = gt_for(t)
    peds = [b[1:] for b in g if b[0] == 1 and b[4] >= MIN_H and b[3] > 0]
    # M1: noise estimate on a clean synthetic frame (sanity check)
    t0 = time.perf_counter(); sigma = N.estimate_noise(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)); t_m1 = (time.perf_counter() - t0) * 1e3
    # M2 lanes, with analytic ground truth at two image rows
    t0 = time.perf_counter(); _, lanes = N.detect_lanes(img); t_m2 = (time.perf_counter() - t0) * 1e3
    for v in (int(0.80 * H), int(0.95 * H)):
        for side, lat in (("gauche", 1.75), ("droite", -1.80)):
            fit = lanes[side]
            lane_rows.append(dict(t=t, ligne=side, rang=v, trouvee=fit is not None,
                                  err_px=abs(N.lane_x(fit, v) - lane_gt_u(v, lat)) if fit is not None else np.nan))
    # pedestrians under each condition
    for cname, fn in conds.items():
        im = fn(img)
        t0 = time.perf_counter(); users = demo.detect_users(yolo, im, IMGSZ, CONF); t_y = (time.perf_counter() - t0) * 1e3
        used, fp = N.match_users(users, peds) if peds else (set(), len(users))
        for j, b in enumerate(peds):
            ped_rows.append(dict(t=t, cond=cname, tranche=dbin(b[3]), h=b[3], detecte=j in used))
        ped_rows.append(dict(t=t, cond=cname, tranche="_fp", h=0, detecte=False, fp=fp))
        if cname == "jour":
            times.append(dict(m1=t_m1, m2=t_m2, yolo=t_y))
            alert_rows.append(dict(t=t, gt_alerte=any(in_corr(b) for b in peds), alerte=any(in_corr(u["box"]) for u in users)))
            day_users = users
    # M3 signs (CNN, as in the notebook) + ISA
    t0 = time.perf_counter(); _, signs = N.detect_signs(img, cnn); t_m3 = (time.perf_counter() - t0) * 1e3
    times[-1]["m3"] = t_m3
    gs = [b for b in g if b[0] in (5, 6) and b[4] >= 8]
    for b in gs:
        want = "Limite 50" if b[0] == 5 else "Limite 30"
        hit = [s for s in signs if N.iou(s["box"], b[1:]) > 0.2]
        sign_rows.append(dict(t=t, panneau=want, h=b[4], detecte=bool(hit), classe=hit[0]["label"] if hit else None,
                              conf=hit[0]["confidence"] if hit else None))
    fps_signs = [s for s in signs if not any(N.iou(s["box"], b[1:]) > 0.2 for b in gs)]
    lim = isa.update([(s["class_id"], s["confidence"]) for s in signs])
    isa_rows.append(dict(t=t, limite=lim, alerte=isa.alert(EGO_SPEED_KMH), faux_panneaux=len(fps_signs),
                         vus=";".join(f"{s['label']} {s['confidence']:.2f}" for s in signs)))
    # traffic lights: classifier on the ground-truth crop (the detector itself is not tested)
    for b in g:
        if b[0] in (3, 4) and b[4] >= 6:
            x, y, w, h = map(int, b[1:]); crop = img[y:y + h + 1, x:x + w + 1]
            pred = N.classify_tl_v2(crop)[0]
            tl_rows.append(dict(t=t, vrai="rouge" if b[0] == 3 else "vert", h=h, predit=pred))
    # brake lights: lead car (ON) and parked car (OFF), on ground-truth crops
    L = float(cv2.cvtColor(img, cv2.COLOR_BGR2LAB)[..., 0].mean())
    for b in g:
        if b[0] in (2, 7) and b[3] >= 20:
            x, y, w, h = map(int, b[1:]); crop = img[y:y + h + 1, x:x + w + 1]
            br_rows.append(dict(t=t, vehicule="devant, feux stop allumés" if b[0] == 2 else "garé, feux éteints",
                                w=w, etat=N.brake_state(crop, L)[0]))
    if i % 25 == 0:
        print(f"{i}/{len(frames)} t={t:.1f}", flush=True)

P = pd.DataFrame(ped_rows); A = pd.DataFrame(alert_rows); Ln = pd.DataFrame(lane_rows)
Sg = pd.DataFrame(sign_rows); TL = pd.DataFrame(tl_rows); BR = pd.DataFrame(br_rows); IS = pd.DataFrame(isa_rows); T = pd.DataFrame(times)
for n, d in dict(pietons=P, alertes=A, lignes=Ln, panneaux=Sg, feux=TL, feux_stop=BR, isa=IS, temps=T).items():
    d.to_csv(f"{OUT}/{n}.csv", index=False)
print("saved")
