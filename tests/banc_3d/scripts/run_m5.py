"""Integrated pipeline M5 of the notebook (M1 -> M2 smoothed -> M3 CNN -> YOLO11n + SORT confirmation -> fusion + HUD)
on the Gazebo frames. Writes an H.264 video and a per-frame CSV."""
import glob, re, sys, time, subprocess, os
import cv2, numpy as np, pandas as pd
sys.path.insert(0, "/home/claude/fulltest")
import nbfuncs as N
N.ALERT_RULE = (3, 5, 2)                      # default rule of the notebook (k of n frames, hold)
import m5
from ultralytics import YOLO
import keras
m5.yolo_model = YOLO("/home/claude/repo/models/users_yolo11n.pt")
m5.cnn = keras.models.load_model("/home/claude/v12r/models/sign_cnn.keras")
m5.CONFIRM_CONF = m5.YOLO_CONF
for k in ("detect_users_yolo", "yolo_input", "lane_polygon", "overlay_all", "generate_report", "draw_hud"):
    pass
RUN, OUT = sys.argv[1], sys.argv[2]; os.makedirs(OUT, exist_ok=True)
frames = sorted(glob.glob(f"{RUN}/*.ppm")); fps = 5
sm, conf = m5.LaneSmoother(max_missing=int(0.3 * fps)), N.AlertConfirmer(fps)
vw, rows = None, []
for i, f in enumerate(frames):
    fr = cv2.imread(f)
    res, rep, raw_l, smooth_l = m5.adas_video_step(fr, sm, conf)
    hud = m5.draw_hud(res, rep, 1000 / rep["t total (ms)"])
    if vw is None:
        vw = cv2.VideoWriter(f"{OUT}/tmp.mp4", cv2.VideoWriter_fourcc(*"mp4v"), fps, hud.shape[1::-1])
    vw.write(hud)
    rows.append({"t": float(re.search(r"_t([\d.]+)\.ppm", f).group(1)), **{k: v for k, v in rep.items() if k != "types de panneaux"}})
    if i % 50 == 0: print(i, flush=True)
vw.release()
subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", f"{OUT}/tmp.mp4", "-vcodec", "libx264", "-pix_fmt", "yuv420p", f"{OUT}/pipeline_m5_gazebo.mp4"], check=True)
os.remove(f"{OUT}/tmp.mp4")
pd.DataFrame(rows).to_csv(f"{OUT}/pipeline_m5.csv", index=False)
print(f"{len(rows)} images ; usagers confirmés {conf.kept} / détections brutes {conf.raw}")
