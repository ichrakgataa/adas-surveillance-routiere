"""Far pedestrians: does an extra pass on a zoomed region help? Gazebo ground truth, same matching as the notebook (IoU >= 0.3).

  base    : YOLO11n on the full image, 1280 px, conf 0.10 (the project's setting)
  +zoom   : base + one extra pass on the horizon band (centre 50 % of the width, 30-65 % of the height), upscaled to 1280 px
  +tiles  : base + 2 x 2 overlapping tiles (each 60 % of the image), 1280 px each
Detections are mapped back to the full image and merged with NMS (IoU 0.5).
"""
import glob, json, re, sys, time
import cv2, numpy as np, pandas as pd
sys.path.insert(0, "/home/claude/repo"); sys.path.insert(0, "/home/claude/fulltest")
import demo, nbfuncs as N
from ultralytics import YOLO

RUN, OUT = "/home/claude/sim/run_full3", "/home/claude/fulltest/out_tiling"
import os; os.makedirs(OUT, exist_ok=True)
yolo = YOLO("/home/claude/repo/models/users_yolo11n.pt")
IMGSZ, CONF = 1280, 0.10
W, H = 960, 540; S = H / 720.0
BINS = [("éloigné", 0, 50 * S), ("intermédiaire", 50 * S, 100 * S), ("proche", 100 * S, 1e9)]
MIN_H = 20 * S
def dbin(h): return next(n for n, lo, hi in BINS if lo <= h < hi)

def run_region(img, x0, y0, x1, y1):
    users = demo.detect_users(yolo, img[y0:y1, x0:x1], IMGSZ, CONF)
    for u in users:
        x, y, w, h = u["box"]; u["box"] = (x + x0, y + y0, w, h)
    return users

def merge(users, iou_thr=0.5):
    if not users: return []
    keep = N.nms([u["box"] for u in users], np.array([u["confidence"] for u in users]), iou_thr)
    return [users[i] for i in keep]

def detect(img, mode):
    h, w = img.shape[:2]
    out = demo.detect_users(yolo, img, IMGSZ, CONF)
    if mode == "+zoom":
        out += run_region(img, int(0.25 * w), int(0.30 * h), int(0.75 * w), int(0.65 * h))
    elif mode == "+tiles":
        tw, th = int(0.6 * w), int(0.6 * h)
        for x0 in (0, w - tw):
            for y0 in (0, h - th):
                out += run_region(img, x0, y0, x0 + tw, y0 + th)
    return merge(out) if mode != "base" else out

GT = json.load(open(f"{RUN}/gt.json"))
def gt_for(t):
    k = min(GT, key=lambda s: abs(float(s) - t))
    return [(int(l), x1, y1, x2 - x1, y2 - y1) for l, x1, y1, x2, y2 in GT[k]] if abs(float(k) - t) < 0.05 else []

rows, fps, times = [], [], []
frames = sorted(glob.glob(f"{RUN}/*.ppm"))
for i, f in enumerate(frames):
    t = float(re.search(r"_t([\d.]+)\.ppm", f).group(1)); img = cv2.imread(f)
    peds = [b[1:] for b in gt_for(t) if b[0] == 1 and b[4] >= MIN_H and b[3] > 0]
    for mode in ("base", "+zoom", "+tiles"):
        t0 = time.perf_counter(); users = detect(img, mode); dt = (time.perf_counter() - t0) * 1e3
        used, fp = N.match_users(users, peds) if peds else (set(), len(users))
        for j, b in enumerate(peds):
            rows.append(dict(mode=mode, t=t, tranche=dbin(b[3]), detecte=j in used))
        fps.append(dict(mode=mode, t=t, fp=fp, tp=len(used))); times.append(dict(mode=mode, ms=dt))
    if i % 50 == 0: print(i, flush=True)

R, F, T = pd.DataFrame(rows), pd.DataFrame(fps), pd.DataFrame(times)
for n, d in dict(pietons=R, fp=F, temps=T).items(): d.to_csv(f"{OUT}/{n}.csv", index=False)
rec = R.groupby(["mode", "tranche"]).detecte.agg(["size", "mean"]).round(3)
tot = R.groupby("mode").detecte.mean().round(3)
prec = (F.groupby("mode").tp.sum() / (F.groupby("mode").tp.sum() + F.groupby("mode").fp.sum())).round(3)
print(rec); print("rappel", tot.to_dict()); print("précision", prec.to_dict()); print("ms", T.groupby("mode").ms.median().round(0).to_dict())
