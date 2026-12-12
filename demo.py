"""ADAS demo: pedestrians and cyclists with the fine-tuned YOLO11n (module M4-bis).

One command:
    python demo.py --source path/to/video.mp4      # or an image, or 0 for the webcam

The full pipeline (M1 to M5, extensions, MLOps) lives in projet_cv401.ipynb and runs on Kaggle.
This script reproduces the part that runs in real time on a laptop: detection, labels, counters,
an alert when someone is in the corridor in front of the car, and the frame rate.
"""
import argparse
import json
import os
import time

import cv2
import numpy as np
from ultralytics import YOLO

COLORS = {"pieton": (0, 140, 255), "cycliste": (255, 120, 0)}
PEDESTRIAN = {"person", "pedestrian"}
RIDER = {"rider", "cyclist"}
TWO_WHEELS = {"bike", "bicycle", "motor", "motorcycle"}


def load_config(path):
    # Image size and confidence threshold chosen on the validation set by the notebook
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return {"imgsz": 1280, "conf": 0.10}


def overlap_ratio(a, b):
    # Share of box b covered by box a (boxes as x, y, w, h)
    iw = max(0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
    ih = max(0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    return iw * ih / (b[2] * b[3] + 1e-9)


def corridor(w, h):
    # Trapezoid in front of the car, as in the notebook (Extension 3)
    return np.array([[0.30 * w, h], [0.70 * w, h], [0.56 * w, 0.55 * h], [0.44 * w, 0.55 * h]], np.float32)


def detect_users(model, frame, imgsz, conf):
    r = model.predict(frame, imgsz=imgsz, conf=conf, verbose=False)[0]
    names = [str(model.names[int(c)]).lower() for c in r.boxes.cls.tolist()]
    boxes = [(int(x1), int(y1), int(x2 - x1), int(y2 - y1)) for x1, y1, x2, y2 in r.boxes.xyxy.tolist()]
    scores = r.boxes.conf.tolist()
    wheels = [b for b, n in zip(boxes, names) if n in TWO_WHEELS]
    users = []
    for b, n, s in zip(boxes, names, scores):
        if n in PEDESTRIAN or n in RIDER:
            # A person on a bicycle is a cyclist, even if the detector says "person"
            label = "cycliste" if n in RIDER or any(overlap_ratio(b, k) > 0.3 for k in wheels) else "pieton"
            users.append({"label": label, "confidence": s, "box": b})
    return users


def draw(frame, users, fps):
    h, w = frame.shape[:2]
    poly = corridor(w, h)
    overlay = frame.copy()
    cv2.fillPoly(overlay, [poly.astype(np.int32)], (255, 120, 0))
    out = cv2.addWeighted(overlay, 0.15, frame, 0.85, 0)
    in_lane = 0
    for u in users:
        x, y, bw, bh = u["box"]
        inside = cv2.pointPolygonTest(poly, (x + bw / 2, y + bh), False) >= 0
        in_lane += inside
        color = (0, 0, 255) if inside else COLORS[u["label"]]
        cv2.rectangle(out, (x, y), (x + bw, y + bh), color, 2)
        cv2.putText(out, f"{u['label']} {u['confidence']:.0%}", (x, max(14, y - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    n_ped = sum(u["label"] == "pieton" for u in users)
    n_cyc = len(users) - n_ped
    lines = [f"pietons : {n_ped}   cyclistes : {n_cyc}", f"{fps:.1f} img/s"]
    if in_lane:
        lines.append(f"ALERTE : {in_lane} usager(s) dans la voie")
    for i, text in enumerate(lines):
        color = (0, 0, 255) if text.startswith("ALERTE") else (255, 255, 255)
        cv2.putText(out, text, (12, 28 + 26 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
        cv2.putText(out, text, (12, 28 + 26 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", required=True, help="image, video file, or webcam index (0)")
    p.add_argument("--weights", default="models/users_yolo11n.pt")
    p.add_argument("--config", default="models/config.json")
    p.add_argument("--out", default="demo_output", help="folder for the annotated result")
    p.add_argument("--show", action="store_true", help="also display the result in a window")
    args = p.parse_args()

    cfg = load_config(args.config)
    model = YOLO(args.weights)
    os.makedirs(args.out, exist_ok=True)
    src = int(args.source) if args.source.isdigit() else args.source

    if isinstance(src, str) and src.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
        frame = cv2.imread(src)
        t0 = time.perf_counter()
        users = detect_users(model, frame, cfg["imgsz"], cfg["conf"])
        out = draw(frame, users, 1 / (time.perf_counter() - t0))
        path = os.path.join(args.out, os.path.basename(src))
        cv2.imwrite(path, out)
        print(f"{len(users)} usager(s) -> {path}")
        if args.show:
            cv2.imshow("ADAS", out); cv2.waitKey(0)
        return

    cap = cv2.VideoCapture(src)
    fps_in = cap.get(cv2.CAP_PROP_FPS) or 25
    writer, n, fps = None, 0, 0.0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t0 = time.perf_counter()
        users = detect_users(model, frame, cfg["imgsz"], cfg["conf"])
        fps = 0.9 * fps + 0.1 / (time.perf_counter() - t0) if n else 1 / (time.perf_counter() - t0)
        out = draw(frame, users, fps)
        if writer is None:
            writer = cv2.VideoWriter(os.path.join(args.out, "demo.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps_in, out.shape[1::-1])
        writer.write(out)
        n += 1
        if args.show:
            cv2.imshow("ADAS", out)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    cap.release()
    if writer is not None:
        writer.release()
    print(f"{n} images traitees, {fps:.1f} img/s -> {os.path.join(args.out, 'demo.mp4')}")


if __name__ == "__main__":
    main()
