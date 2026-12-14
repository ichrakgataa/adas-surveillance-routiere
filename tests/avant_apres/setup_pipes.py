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
