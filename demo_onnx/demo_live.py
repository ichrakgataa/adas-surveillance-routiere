"""Live ADAS demo without PyTorch: the fine-tuned YOLO11n (M4-bis) exported to ONNX, run with onnxruntime on the CPU.

    python demo_live.py --source 0                  # webcam: walk in front of the camera
    python demo_live.py --source route.mp4          # a road video
    python demo_live.py --source photo.jpg          # one image (result saved in demo_output/)

Keys in the window: q quit · l lanes (M2) · f traffic lights · v vehicles · p tracking + 1 s prediction · s screenshot · space pause

What it shows (same rules as the notebook and demo.py):
- pedestrians and cyclists (a person overlapping a bike/motorbike is a cyclist), red box + ALERTE when the feet are in
  the corridor in front of the car;
- vehicles, with the brake-light state of the notebook (Extension 2) for the closest ones;
- traffic lights, coloured by the notebook's classifier v2 (Extension 1);
- lanes from M2 (Hough), only meaningful on road images;
- tracking + 1-second prediction of each pedestrian's feet with the notebook's Kalman filter (no camera-motion compensation):
  an orange ATTENTION when someone is predicted to enter the corridor.
"""
import argparse
import os
import time

import cv2
import numpy as np
import onnxruntime as ort

import adas_lib as A

NAMES = {0: "person", 1: "rider", 2: "car", 3: "bus", 4: "truck", 5: "bike", 6: "motor", 7: "traffic light", 8: "traffic sign", 9: "train"}
VEHICLES = {"car", "bus", "truck", "train"}
TWO_WHEELS = {"bike", "motor"}
COLORS = {"pieton": (0, 140, 255), "cycliste": (255, 120, 0), "vehicule": (190, 190, 190)}
TL_BGR = {"rouge": (0, 0, 255), "orange": (0, 165, 255), "vert": (0, 200, 0), "eteint": (150, 150, 150)}


class Detector:
    def __init__(self, path):
        so = ort.SessionOptions(); so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.sess = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
        self.inp = self.sess.get_inputs()[0].name
        self.size = self.sess.get_inputs()[0].shape[2]

    def __call__(self, frame, conf):
        # letterbox exactly like Ultralytics: keep the ratio, pad with grey 114, centred
        h, w = frame.shape[:2]; s = self.size; r = min(s / h, s / w)
        nh, nw = int(round(h * r)), int(round(w * r))
        top, left = (s - nh) // 2, (s - nw) // 2
        img = np.full((s, s, 3), 114, np.uint8)
        img[top:top + nh, left:left + nw] = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_LINEAR)
        x = img[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0
        out = self.sess.run(None, {self.inp: np.ascontiguousarray(x)})[0][0]      # (300, 6): x1 y1 x2 y2 score class, NMS included
        dets = []
        for x1, y1, x2, y2, sc, c in out:
            if sc < conf:
                continue
            x1, x2 = (np.array([x1, x2]) - left) / r; y1, y2 = (np.array([y1, y2]) - top) / r
            x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w - 1, x2), min(h - 1, y2)
            if x2 - x1 < 2 or y2 - y1 < 2:
                continue
            dets.append({"name": NAMES.get(int(c), str(int(c))), "confidence": float(sc), "box": (int(x1), int(y1), int(x2 - x1), int(y2 - y1))})
        return dets


def overlap_ratio(a, b):
    iw = max(0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
    ih = max(0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    return iw * ih / (b[2] * b[3] + 1e-9)


def corridor(w, h):
    return np.array([[0.30 * w, h], [0.70 * w, h], [0.56 * w, 0.55 * h], [0.44 * w, 0.55 * h]], np.float32)


class Tracker:
    """Greedy IoU association + the notebook's constant-velocity Kalman filter (feet point). No ego-motion compensation."""
    def __init__(self, max_age=5):
        self.tracks, self.next_id, self.max_age = [], 1, max_age

    @staticmethod
    def _iou(a, b):
        ix = max(0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])); iy = max(0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
        i = ix * iy; return i / (a[2] * a[3] + b[2] * b[3] - i + 1e-9)

    def step(self, users):
        for t in self.tracks:
            t["kf"].predict(); t["miss"] += 1
        pairs = sorted(((self._iou(tuple(A.z_to_box(t["kf"].x)), u["box"]), ti, ui) for ti, t in enumerate(self.tracks) for ui, u in enumerate(users)), reverse=True)
        used_t, used_u = set(), set()
        for iou, ti, ui in pairs:
            if iou < 0.2 or ti in used_t or ui in used_u:
                continue
            t = self.tracks[ti]; t["kf"].update(A.box_to_z(users[ui]["box"])); t["miss"] = 0; t["hits"] += 1
            users[ui]["track"] = t; used_t.add(ti); used_u.add(ui)
        for ui, u in enumerate(users):
            if ui not in used_u:
                t = {"id": self.next_id, "kf": A.KalmanCV(A.box_to_z(u["box"])), "miss": 0, "hits": 1}; self.next_id += 1
                self.tracks.append(t); u["track"] = t
        self.tracks = [t for t in self.tracks if t["miss"] <= self.max_age]
        return users


def users_from(dets):
    wheels = [d["box"] for d in dets if d["name"] in TWO_WHEELS]
    users = []
    for d in dets:
        if d["name"] in ("person", "rider"):
            lab = "cycliste" if d["name"] == "rider" or any(overlap_ratio(d["box"], k) > 0.3 for k in wheels) else "pieton"
            users.append({**d, "label": lab})
    return users


def text(img, s, org, color=(255, 255, 255), scale=0.6, outline=True):
    if outline:                                   # label on a filled tag in the box colour, white text
        (tw, th), _ = cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
        x, y = org
        cv2.rectangle(img, (x, y - th - 4), (x + tw + 4, y + 2), color, -1)
        cv2.putText(img, s, (x + 2, y - 1), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 1, cv2.LINE_AA)
        return
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def process(frame, det, conf, show_lanes, show_tl, show_veh, tracker=None, horizon=0):
    h, w = frame.shape[:2]
    t0 = time.perf_counter(); dets = det(frame, conf); t_det = (time.perf_counter() - t0) * 1000
    out = frame.copy()
    t0 = time.perf_counter(); lanes = A.detect_lanes(frame)[1] if show_lanes else {"gauche": None, "droite": None}
    if show_lanes and (lanes["gauche"] or lanes["droite"]):
        out = A.draw_lanes(out, lanes)
    t_lane = (time.perf_counter() - t0) * 1000
    poly = corridor(w, h)
    ov = out.copy(); cv2.fillPoly(ov, [poly.astype(np.int32)], (255, 120, 0)); out = cv2.addWeighted(ov, 0.15, out, 0.85, 0)
    L = float(cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)[..., 0].mean())
    n_tl, n_veh, brakes = 0, 0, 0
    if show_veh:
        for d in sorted((d for d in dets if d["name"] in VEHICLES), key=lambda d: -d["box"][3])[:6]:
            x, y, bw, bh = d["box"]; n_veh += 1
            state = A.brake_state(frame[y:y + bh, x:x + bw], L)[0] if bw >= 40 else ""
            brakes += state in ("freinage", "freinage probable")
            col = (0, 0, 255) if state in ("freinage", "freinage probable") else COLORS["vehicule"]
            cv2.rectangle(out, (x, y), (x + bw, y + bh), col, 1)
            text(out, f"{d['name']} {d['confidence']:.0%}" + (f" | {state}" if state else ""), (x, max(12, y - 4)), col, 0.45)
    if show_tl:
        for d in (d for d in dets if d["name"] == "traffic light"):
            x, y, bw, bh = d["box"]; n_tl += 1
            colour = A.classify_tl_v2(frame[y:y + bh, x:x + bw])[0]
            cv2.rectangle(out, (x, y), (x + bw, y + bh), TL_BGR[colour], 2)
            text(out, f"feu {colour}", (x, max(12, y - 4)), TL_BGR[colour], 0.45)
    users = users_from(dets); in_lane = 0; soon = 0
    if tracker is not None:
        users = tracker.step(users)
    for u in users:
        x, y, bw, bh = u["box"]
        inside = cv2.pointPolygonTest(poly, (x + bw / 2, y + bh), False) >= 0; in_lane += inside
        col = (0, 0, 255) if inside else COLORS[u["label"]]
        tag = f"{u['label']} {u['confidence']:.0%}"
        t = u.get("track")
        if t is not None and horizon and t["hits"] >= 3:
            fx, fy = t["kf"].future(horizon)                     # predicted feet position in `horizon` frames
            fx, fy = float(np.clip(fx, 0, w - 1)), float(np.clip(fy, 0, h - 1))
            enters = (not inside) and cv2.pointPolygonTest(poly, (fx, fy), False) >= 0
            soon += enters
            cv2.arrowedLine(out, (int(x + bw / 2), int(y + bh)), (int(fx), int(fy)), (0, 0, 255) if enters else (255, 255, 0), 2, tipLength=0.25)
            tag = f"#{t['id']} " + tag + (" -> VOIE" if enters else "")
            if enters:
                col = (0, 120, 255)
        cv2.rectangle(out, (x, y), (x + bw, y + bh), col, 2)
        text(out, tag, (x, max(14, y - 6)), col, 0.5)
    n_ped = sum(u["label"] == "pieton" for u in users)
    info = dict(bientot=soon, pietons=n_ped, cyclistes=len(users) - n_ped, dans_voie=in_lane, vehicules=n_veh, feux=n_tl, freinages=brakes,
                ms_yolo=t_det, ms_m2=t_lane, voies=sum(v is not None for v in lanes.values()))
    return out, info


def hud(out, info, fps, size, toggles):
    lines = [f"Pietons {info['pietons']}  Cyclistes {info['cyclistes']}  Vehicules {info['vehicules']}  Feux {info['feux']}",
             f"YOLO11n ONNX {size}px : {info['ms_yolo']:.0f} ms   M2 : {info['ms_m2']:.0f} ms   {fps:.1f} img/s",
             "Touches : " + "  ".join(f"[{k}] {n} {'on' if v else 'off'}" for k, (n, v) in toggles.items())]
    ov = out.copy(); cv2.rectangle(ov, (0, 0), (out.shape[1], 30 + 24 * len(lines)), (20, 20, 20), -1)
    out = cv2.addWeighted(ov, 0.55, out, 0.45, 0)
    for i, s in enumerate(lines):
        text(out, s, (10, 24 + 24 * i), (255, 255, 255), 0.6, outline=False)
    if info.get("bientot") and not info["dans_voie"]:
        y = 34 + 24 * len(lines); cv2.rectangle(out, (0, y - 22), (470, y + 8), (0, 120, 255), -1)
        text(out, f"ATTENTION : {info['bientot']} usager(s) vers la voie (1 s)", (10, y), (255, 255, 255), 0.7, outline=False)
    if info["dans_voie"]:
        y = 34 + 24 * len(lines); cv2.rectangle(out, (0, y - 22), (430, y + 8), (0, 0, 180), -1)
        text(out, f"ALERTE : {info['dans_voie']} usager(s) dans la voie", (10, y), (255, 255, 255), 0.75, outline=False)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", required=True, help="0 for the webcam, or a video / image file")
    p.add_argument("--model", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "users_yolo11n_640.onnx"))
    p.add_argument("--conf", type=float, default=0.25, help="0.10 = notebook threshold (favours recall); 0.25 is calmer live")
    p.add_argument("--out", default="demo_output")
    p.add_argument("--no-window", action="store_true", help="no display, only the saved video")
    a = p.parse_args()
    det = Detector(a.model); os.makedirs(a.out, exist_ok=True)
    tog = {"l": ["lignes", False], "f": ["feux", True], "v": ["vehicules", True], "p": ["prediction", True]}
    src = int(a.source) if a.source.isdigit() else a.source
    if isinstance(src, str) and src.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
        frame = cv2.imread(src); tog["l"][1] = True
        out, info = process(frame, det, a.conf, True, True, True)
        out = hud(out, info, 1000 / max(info["ms_yolo"], 1), det.size, tog)
        path = os.path.join(a.out, os.path.basename(src)); cv2.imwrite(path, out); print(info, "->", path)
        if not a.no_window:
            cv2.imshow("ADAS - demo", out); cv2.waitKey(0)
        return
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise SystemExit(f"Impossible d'ouvrir {a.source}")
    if isinstance(src, str):
        tog["l"][1] = True                       # road video: lanes on by default
    writer, fps, n, paused, out = None, 0.0, 0, False, None
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 25
    tracker = Tracker(max_age=max(3, int(src_fps / 3)))
    while True:
        if not paused:
            ok, frame = cap.read()
            if not ok:
                break
            t0 = time.perf_counter()
            out, info = process(frame, det, a.conf, tog["l"][1], tog["f"][1], tog["v"][1],
                                tracker, int(round(src_fps)) if tog["p"][1] else 0)
            dt = time.perf_counter() - t0; fps = 1 / dt if n == 0 else 0.9 * fps + 0.1 / dt
            out = hud(out, info, fps, det.size, tog); n += 1
            if writer is None:
                writer = cv2.VideoWriter(os.path.join(a.out, "demo_live.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 10, out.shape[1::-1])
            writer.write(out)
        if a.no_window:
            continue
        cv2.imshow("ADAS - demo", out)
        k = cv2.waitKey(1) & 0xFF
        if k == ord("q"):
            break
        if k == ord(" "):
            paused = not paused
        if k == ord("s"):
            cv2.imwrite(os.path.join(a.out, f"capture_{n:04d}.jpg"), out); print("capture enregistrée")
        if chr(k) in tog:
            tog[chr(k)][1] = not tog[chr(k)][1]
    cap.release()
    if writer is not None:
        writer.release()
    cv2.destroyAllWindows()
    print(f"{n} images, {fps:.1f} img/s -> {os.path.join(a.out, 'demo_live.mp4')}")


if __name__ == "__main__":
    main()
