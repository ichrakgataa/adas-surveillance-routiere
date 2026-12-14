# --- The ADAS pipeline for a video: the project's modules called in the notebook's M5 order ---------------------
import os, time, json, subprocess, math
from collections import deque
import numpy as np, cv2, pandas as pd

USER_CLASSES = {"person": "pieton", "rider": "cycliste"}
TWO_WHEELS = {"bike", "motor"}
VEHICLES = {"car", "bus", "truck", "train"}
AEB_COLORS = {"NORMAL": (60, 170, 60), "WARNING": (0, 150, 255), "BRAKING": (0, 0, 230)}


def overlap_ratio(a, b):  # same rule as demo.py: share of box b covered by box a
    iw = max(0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])); ih = max(0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    return iw * ih / (b[2] * b[3] + 1e-9)


def iou(a, b):
    ix = max(0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])); iy = max(0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    i = ix * iy; return i / (a[2] * a[3] + b[2] * b[3] - i + 1e-9)


class CameraMotion:
    """Image f-1 -> f affine transform, the notebook's compute_cmc procedure (ORB + RANSAC, objects masked), frame by frame."""
    def __init__(self, width=640):
        self.width, self.prev = width, None
        self.orb = cv2.ORB_create(1500); self.bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)

    def step(self, frame, boxes):
        g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY); sc = self.width / g.shape[1]; small = cv2.resize(g, None, fx=sc, fy=sc)
        mask = np.full(small.shape, 255, np.uint8)
        for x, y, w, h in boxes:
            cv2.rectangle(mask, (int(x * sc), int(y * sc)), (int((x + w) * sc), int((y + h) * sc)), 0, -1)
        kp, des = self.orb.detectAndCompute(small, mask); A = np.eye(2, 3)
        if self.prev is not None and des is not None and self.prev[1] is not None and len(kp) >= 10:
            m = self.bf.match(self.prev[1], des)
            if len(m) >= 10:
                p0 = np.float32([self.prev[0][q.queryIdx].pt for q in m]); p1 = np.float32([kp[q.trainIdx].pt for q in m])
                M, _ = cv2.estimateAffinePartial2D(p0, p1, method=cv2.RANSAC, ransacReprojThreshold=3.0)
                if M is not None:
                    M[:, 2] /= sc; A = M
        self.prev = (kp, des)
        return A


class VirtualAEB:
    """DEMO RULE (not in the notebook): NORMAL / WARNING / BRAKING from the notebook's risk levels. Display only."""
    def __init__(self, fps, confirm_s=0.2, hold_s=0.6, near_frac=0.12):
        self.k = max(1, int(round(confirm_s * fps))); self.hold = max(1, int(round(hold_s * fps))); self.near = near_frac
        self.streak, self.state, self.left = 0, "NORMAL", 0

    def step(self, risks, H):
        in_lane = [h for r, h in risks if r == "DANS LE COULOIR"]
        near = any(h >= self.near * H for h in in_lane)
        self.streak = self.streak + 1 if in_lane else 0
        want = "BRAKING" if (near and self.streak >= self.k) else ("WARNING" if (in_lane or any(r == "RISQUE CROISEMENT" for r, _ in risks)) else "NORMAL")
        order = {"NORMAL": 0, "WARNING": 1, "BRAKING": 2}
        if order[want] >= order[self.state]:
            self.state, self.left = want, self.hold
        else:
            self.left -= 1
            if self.left <= 0:
                self.state, self.left = want, self.hold
        return self.state


class ADASVideo:
    def __init__(self, N, yolo, cfg, svm=None, sign_classes=None, cnn=None, tl_cnn=None):
        self.N, self.yolo, self.cfg, self.svm, self.sign_classes, self.cnn = N, yolo, cfg, svm, sign_classes, cnn
        self.tl_cnn = tl_cnn      # traffic-light CNN (after the defence): 79.6 % vs 67.9 % for the HSV rules, BDD100K half B
        if svm is not None:
            self.hog = cv2.HOGDescriptor((64, 64), (16, 16), (8, 8), (8, 8), 9)   # same parameters as the notebook (cell 21)

    # ---- per-video state
    def reset(self, fps):
        self.fps = fps
        self.tracker = self.N.SimpleSORT(fps, min_hits=self.cfg["track_min_hits"])
        self.cmc = CameraMotion() if self.cfg["camera_motion_compensation"] else None
        self.aeb = VirtualAEB(fps, self.cfg["aeb_confirm_s"], self.cfg["aeb_hold_s"], self.cfg["aeb_near_frac"])
        self.isa = self.N.ISA() if self.cfg["signs"] else None
        self.trails = {}
        self.f = 0

    # ---- M3 v2 (after the defence; measured on the 3D bench, see ameliorations/m3_v2.py):
    #  1. no 5x5 opening: it erased the thin red ring of small signs (0 of 86 signs found on the bench);
    #  2. a candidate whose centre lies in a YOLO box of a person, vehicle or traffic light is rejected (clothes and red lamps are not signs);
    #  3. all crops of an image are classified in ONE direct model call (Keras predict() has a fixed cost per call).
    NEVER_SIGN = {"person", "rider", "car", "bus", "truck", "train", "bike", "motor", "traffic light"}

    def sign_boxes_v2(self, img, dets, min_side=16, max_frac=0.3):
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        red = cv2.inRange(hsv, (0, 90, 60), (10, 255, 255)) | cv2.inRange(hsv, (165, 90, 60), (180, 255, 255))
        blue = cv2.inRange(hsv, (100, 120, 50), (130, 255, 255))
        H, W = img.shape[:2]; k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)); boxes = []
        ctx = [d["box"] for d in dets if d["name"] in self.NEVER_SIGN and d["conf"] >= 0.3]
        for mask in (red, blue):
            cnts, _ = cv2.findContours(cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for c in cnts:
                x, y, w, h = cv2.boundingRect(c)
                if w < min_side or h < min_side or w > max_frac * W or h > max_frac * H or not 0.6 < w / h < 1.6:
                    continue
                if cv2.contourArea(c) / (w * h) < 0.3:
                    continue
                cx, cy = x + w / 2, y + h / 2
                if any(bx <= cx <= bx + bw and by <= cy <= by + bh for bx, by, bw, bh in ctx):
                    continue
                m = int(0.1 * max(w, h))
                boxes.append((max(0, x - m), max(0, y - m), min(W, x + w + m) - max(0, x - m), min(H, y + h + m) - max(0, y - m)))
        return boxes

    # ---- traffic lights with the learned CNN (ameliorations/ADAS_ameliorations_kaggle.ipynb): same input as in training
    TL_CLASSES = ["rouge", "orange", "vert", "eteint"]

    def classify_tl_cnn(self, crops):
        X = []
        for c in crops:
            if c is None or c.size == 0:
                X.append(np.zeros((48, 24, 3), np.float32)); continue
            if c.shape[1] > c.shape[0]:
                c = cv2.rotate(c, cv2.ROTATE_90_CLOCKWISE)
            X.append(cv2.resize(c, (24, 48), interpolation=cv2.INTER_AREA)[..., ::-1].astype(np.float32) / 255.0)
        P = np.asarray(self.tl_cnn(np.stack(X), training=False))
        return [self.TL_CLASSES[i] for i in P.argmax(1)]

    def read_signs(self, clean, dets):
        boxes = self.sign_boxes_v2(clean, dets) if self.cfg.get("signs_v2", True) else self.N.sign_candidates(clean)
        boxes = boxes[:20]
        if not boxes:
            return []
        out = []
        if self.cnn is not None:
            crops = np.stack([cv2.resize(self.N.clahe_bgr(clean[y:y + h, x:x + w]), (64, 64)) for x, y, w, h in boxes])
            P = np.asarray(self.cnn(crops[..., ::-1].astype(np.float32), training=False))
            for (x, y, w, h), p in zip(boxes, P):
                c, s = int(p.argmax()), float(p.max())
                if s >= 0.80:
                    out.append({"class_id": c, "label": self.sign_classes[c], "score": s, "box": (x, y, w, h)})
        else:
            for x, y, w, h in boxes:
                crop = cv2.resize(self.N.clahe_bgr(clean[y:y + h, x:x + w]), (64, 64))
                feat = self.hog.compute(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)).ravel()[None]
                d = self.svm.decision_function(feat)[0]; c = int(np.argmax(d)); s = float(np.max(d))
                if s >= self.cfg["svm_margin"]:
                    out.append({"class_id": c, "label": self.sign_classes[c], "score": s, "box": (x, y, w, h)})
        return out

    def process(self, frame):
        cfg, N, H, W = self.cfg, self.N, frame.shape[0], frame.shape[1]
        t = {}; self.f += 1
        # M1 : preprocessing (noise estimate + adaptive filter + CLAHE) -- for M2 and M3 only, as in the notebook's M5
        t0 = time.perf_counter(); clean, m1 = N.preprocess_frame(frame, return_info=True); t["M1"] = (time.perf_counter() - t0) * 1e3
        # YOLO11n (M4-bis), on the RAW image (the notebook measured that M1 lowers YOLO's F1)
        t0 = time.perf_counter()
        r = self.yolo.predict(frame, imgsz=cfg["imgsz"], conf=cfg["conf"], device=cfg["device"], verbose=False)[0]
        t["YOLO"] = (time.perf_counter() - t0) * 1e3
        names = [str(self.yolo.names[int(c)]).lower() for c in r.boxes.cls.tolist()]
        boxes = [(int(a), int(b), int(c - a), int(d - b)) for a, b, c, d in r.boxes.xyxy.tolist()]
        scores = r.boxes.conf.tolist()
        dets = [{"name": n, "conf": s, "box": b} for n, s, b in zip(names, scores, boxes) if b[2] > 1 and b[3] > 1]
        wheels = [d["box"] for d in dets if d["name"] in TWO_WHEELS]
        users = []
        for d in dets:
            if d["name"] in USER_CLASSES:
                lab = "cycliste" if d["name"] == "rider" or any(overlap_ratio(d["box"], k) > 0.3 for k in wheels) else "pieton"
                users.append({**d, "label": lab})
        # M2 : lanes
        t0 = time.perf_counter()
        lanes = N.detect_lanes(clean)[1] if cfg["lanes"] else {"gauche": None, "droite": None}
        offset = N.lane_offset(lanes, W, H) if cfg["lanes"] else None
        t["M2"] = (time.perf_counter() - t0) * 1e3
        # M3 : signs (optional; GTSRB = German signs)
        t0 = time.perf_counter(); signs = self.read_signs(clean, dets) if cfg["signs"] else []; t["M3"] = (time.perf_counter() - t0) * 1e3
        limit = self.isa.update([(s["class_id"], 0.95) for s in signs]) if self.isa is not None else None
        # Tracking (SimpleSORT) + camera-motion compensation + Kalman prediction
        t0 = time.perf_counter()
        if self.cmc is not None:
            A = self.cmc.step(frame, [d["box"] for d in dets])
            self.tracker.warp(A)
            for tid in list(self.trails):
                self.trails[tid] = deque(((A[:, :2] @ np.array(p) + A[:, 2]).tolist() for p in self.trails[tid]), maxlen=cfg["trail_len"])
        ub = np.array([u["box"] for u in users], float).reshape(-1, 4)
        tracks = self.tracker.step(ub, self.f)
        n_h = max(1, int(round(cfg["horizon_s"] * self.fps)))
        poly = N.corridor(W, H)
        for u in users:
            u["track"], u["risk"], u["future"] = None, None, None
        for tr in tracks:
            tb = N.z_to_box(tr.kf.x)
            j = max(range(len(users)), key=lambda j: iou(users[j]["box"], tb), default=None)
            if j is None or iou(users[j]["box"], tb) < 0.3:
                continue
            u = users[j]; u["track"] = tr.id
            feet = (u["box"][0] + u["box"][2] / 2, u["box"][1] + u["box"][3])
            fut = [tr.kf.future(int(round(h * self.fps))) for h in (0.5, cfg["horizon_s"])]
            u["future"] = tuple(map(float, tr.kf.future(n_h)))
            u["risk"] = N.risk_level(poly, feet, fut)
            self.trails.setdefault(tr.id, deque(maxlen=cfg["trail_len"])).append(feet)
        alive = {tr.id for tr in self.tracker.tracks}
        self.trails = {k: v for k, v in self.trails.items() if k in alive}
        for u in users:
            if u["risk"] is None:   # not (yet) confirmed by the tracker: position-only risk, no prediction
                feet = (u["box"][0] + u["box"][2] / 2, u["box"][1] + u["box"][3])
                u["risk"] = "DANS LE COULOIR" if N.inside(poly, feet) else "OK"
        t["Suivi"] = (time.perf_counter() - t0) * 1e3
        # Traffic lights (YOLO box + learned CNN if loaded, else the HSV classifier v2) and brake lights of vehicles ahead (Extension 2)
        t0 = time.perf_counter()
        L = float(cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)[..., 0].mean())
        lights = [d for d in dets if d["name"] == "traffic light"]
        crops = [frame[d["box"][1]:d["box"][1] + d["box"][3], d["box"][0]:d["box"][0] + d["box"][2]] for d in lights]
        if lights and self.tl_cnn is not None and cfg.get("tl_cnn", True):
            states = self.classify_tl_cnn(crops)
        else:
            states = [N.classify_tl_v2(c)[0] for c in crops]
        lights = [{**d, "state": s} for d, s in zip(lights, states)]
        vehicles = sorted((d for d in dets if d["name"] in VEHICLES), key=lambda d: -d["box"][3])
        for i, d in enumerate(vehicles):
            x, y, w, h = d["box"]
            d["brake"] = N.brake_state(frame[y:y + h, x:x + w], L)[0] if (i < cfg["brake_max_vehicles"] and w >= 40) else ""
        t["Feux"] = (time.perf_counter() - t0) * 1e3
        aeb = self.aeb.step([(u["risk"], u["box"][3]) for u in users], H)
        return dict(users=users, vehicles=vehicles, lights=lights, signs=signs, lanes=lanes, offset=offset, m1=m1,
                    t=t, aeb=aeb, limit=limit, poly=poly, others=[d for d in dets if d["name"] not in USER_CLASSES and d["name"] not in VEHICLES and d["name"] != "traffic light"])

    # ---- drawing: road view + side panel
    def draw(self, frame, R, fps_now):
        N, cfg = self.N, self.cfg
        H, W = frame.shape[:2]
        out = frame.copy()
        if cfg["lanes"] and (R["lanes"]["gauche"] or R["lanes"]["droite"]):
            out = N.draw_lanes(out, R["lanes"])
        ov = out.copy(); cv2.fillPoly(ov, [R["poly"].astype(np.int32)], (255, 140, 0)); out = cv2.addWeighted(ov, 0.12, out, 0.88, 0)
        cv2.polylines(out, [R["poly"].astype(np.int32)], True, (255, 160, 40), 1, cv2.LINE_AA)
        tag = lambda img, s, x, y, col: (cv2.rectangle(img, (x, y - 16), (x + 7 * len(s) + 6, y + 3), col, -1),
                                         cv2.putText(img, s, (x + 3, y - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA))
        for d in R["vehicles"]:
            x, y, w, h = d["box"]; col = (0, 0, 220) if d.get("brake") in ("freinage", "freinage probable") else (170, 170, 170)
            cv2.rectangle(out, (x, y), (x + w, y + h), col, 1); tag(out, f"{d['name']} {d['conf']:.2f}" + (f" | {d['brake']}" if d.get("brake") else ""), x, max(16, y), col)
        for d in R["lights"]:
            x, y, w, h = d["box"]; col = N.TL_COLORS.get(d["state"], (150, 150, 150)) if hasattr(N, "TL_COLORS") else (150, 150, 150)
            cv2.rectangle(out, (x, y), (x + w, y + h), col, 2); tag(out, f"feu {N.ascii_txt(d['state'])}", x, max(16, y), col)
        for s in R["signs"]:
            x, y, w, h = s["box"]; cv2.rectangle(out, (x, y), (x + w, y + h), (0, 215, 255), 2); tag(out, N.ascii_txt(s["label"]) + " (GTSRB)", x, max(16, y), (0, 160, 200))
        for u in R["users"]:                          # past positions (feet) of the pedestrians tracked in this image
            pts = self.trails.get(u["track"]) if u["track"] else None
            if pts is not None and len(pts) > 1:
                cv2.polylines(out, [np.array(pts, np.int32)], False, (255, 255, 0), 1, cv2.LINE_AA)
        for u in R["users"]:
            x, y, w, h = u["box"]; risk = u["risk"]
            col = N.RISK_COLORS.get(risk, (0, 200, 0))
            cv2.rectangle(out, (x, y), (x + w, y + h), col, 2)
            if u["future"] is not None:
                fx, fy = np.clip(u["future"][0], 0, W - 1), np.clip(u["future"][1], 0, H - 1)
                cv2.arrowedLine(out, (int(x + w / 2), int(y + h)), (int(fx), int(fy)), col, 2, cv2.LINE_AA, tipLength=0.25)
            tag(out, (f"#{u['track']} " if u["track"] else "") + f"{u['label']} {u['conf']:.2f}", x, max(16, y), col)
        # side panel
        P = cfg["panel_width"]; panel = np.full((H, P, 3), (32, 26, 22), np.uint8)
        y = [28]
        def line(s, col=(235, 235, 235), sc=0.55, th=1, dy=24):
            cv2.putText(panel, s, (14, y[0]), cv2.FONT_HERSHEY_SIMPLEX, sc, col, th, cv2.LINE_AA); y[0] += dy
        line("ADAS - etat des modules", (255, 200, 120), 0.6, 2, 30)
        a = R["aeb"]; cv2.rectangle(panel, (10, y[0] - 20), (P - 10, y[0] + 22), AEB_COLORS[a], -1)
        cv2.putText(panel, f"AEB virtuel : {a}", (18, y[0] + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA); y[0] += 46
        line("(regle de demo, video seulement)", (170, 170, 170), 0.42, 1, 26)
        n_in = sum(u["risk"] == "DANS LE COULOIR" for u in R["users"]); n_x = sum(u["risk"] == "RISQUE CROISEMENT" for u in R["users"])
        line(f"Pietons {sum(u['label']=='pieton' for u in R['users'])}  Cyclistes {sum(u['label']=='cycliste' for u in R['users'])}")
        line(f"Dans le couloir : {n_in}   Croisement : {n_x}", (0, 0, 255) if n_in else ((0, 165, 255) if n_x else (235, 235, 235)))
        line(f"Vehicules {len(R['vehicles'])}  dont freinage {sum(d.get('brake') in ('freinage','freinage probable') for d in R['vehicles'])}")
        line("Feux : " + (", ".join(N.ascii_txt(d["state"]) for d in R["lights"][:4]) or "-"))
        if cfg["lanes"]:
            line(f"Voies (M2) : {sum(v is not None for v in R['lanes'].values())}/2" + (f"  ecart {100*R['offset']:+.0f} %" if R["offset"] is not None else ""))
        if cfg["signs"]:
            line(f"Panneaux (M3, GTSRB) : {len(R['signs'])}" + (f"  ISA {R['limit']}" if R["limit"] else ""), (0, 215, 255))
        elif cfg.get("signs_note"):
            line(cfg["signs_note"], (150, 150, 150), 0.45)
        sig = R["m1"].get("sigma"); line(f"M1 bruit : {R['m1'].get('bruit')}" + (f" (sigma {sig:.1f})" if sig else ""))
        y[0] += 6; line("Temps (ms)", (255, 200, 120), 0.55, 1, 24)
        for k, v in R["t"].items():
            line(f"  {k:<6} {v:6.1f}", (210, 210, 210), 0.5, 1, 21)
        y[0] += 6; line(f"{fps_now:.1f} img/s  |  {cfg['device_name']}", (255, 255, 255), 0.5, 1, 22)
        line(f"YOLO11n {cfg['imgsz']} px, seuil {cfg['conf']}", (170, 170, 170), 0.45, 1, 20)
        line("Demonstration qualitative : pas de verite terrain", (170, 170, 170), 0.42, 1, 20)
        return np.hstack([out, panel])

    def rows(self, R, frame_id, ts):
        out = []
        base = dict(timestamp_s=round(ts, 3), frame_id=frame_id, aeb_state=R["aeb"], yolo_ms=round(R["t"]["YOLO"], 1), total_ms=round(sum(R["t"].values()), 1))
        for u in R["users"]:
            x, y, w, h = u["box"]; out.append({**base, "classe": u["label"], "confidence": round(u["conf"], 3), "track_id": u["track"], "x": x, "y": y, "w": w, "h": h, "risque": u["risk"]})
        for d in R["vehicles"]:
            x, y, w, h = d["box"]; out.append({**base, "classe": d["name"], "confidence": round(d["conf"], 3), "track_id": None, "x": x, "y": y, "w": w, "h": h, "risque": d.get("brake") or ""})
        for d in R["lights"]:
            x, y, w, h = d["box"]; out.append({**base, "classe": "feu " + d["state"], "confidence": round(d["conf"], 3), "track_id": None, "x": x, "y": y, "w": w, "h": h, "risque": ""})
        for s in R["signs"]:
            x, y, w, h = s["box"]; out.append({**base, "classe": "panneau " + s["label"], "confidence": round(s["score"], 3), "track_id": None, "x": x, "y": y, "w": w, "h": h, "risque": ""})
        if not out:
            out.append({**base, "classe": "", "confidence": None, "track_id": None, "x": None, "y": None, "w": None, "h": None, "risque": ""})
        return out


def run_video(pipe, video_path, out_dir, cfg, log=print):
    """Process the video in parts (progressive saving + resume), then join the parts."""
    os.makedirs(f"{out_dir}/parts", exist_ok=True)
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise SystemExit(f"Impossible d'ouvrir la vidéo : {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0; n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    stride = max(1, int(round(fps / cfg["target_fps"]))) if cfg["target_fps"] else 1
    fps_eff = fps / stride
    start_f = int(cfg["start_s"] * fps); end_f = min(n_total, int((cfg["start_s"] + cfg["max_seconds"]) * fps)) if cfg["max_seconds"] else n_total
    part_len = int(cfg["part_seconds"] * fps)
    state_path = f"{out_dir}/progress.json"
    done = json.load(open(state_path)) if (cfg["resume"] and os.path.exists(state_path)) else {"parts": []}
    if not cfg["resume"]:
        for f in os.listdir(f"{out_dir}/parts"):
            os.remove(f"{out_dir}/parts/{f}")
    pipe.reset(fps_eff)
    log(f"Vidéo : {n_total} images à {fps:.1f} img/s ; traitement de {start_f / fps:.1f} s à {end_f / fps:.1f} s, 1 image sur {stride} ({fps_eff:.1f} img/s)")
    part_starts = list(range(start_f, end_f, part_len))
    for pi, ps in enumerate(part_starts):
        name = f"part_{pi:04d}"
        if name in done["parts"] and os.path.exists(f"{out_dir}/parts/{name}.mp4"):
            log(f"{name} déjà traitée, on passe"); pipe.reset(fps_eff); continue
        pe = min(end_f, ps + part_len); cap.set(cv2.CAP_PROP_POS_FRAMES, ps)
        writer, rows, t_part = None, [], time.time()
        try:
            for fi in range(ps, pe):
                ok, frame = cap.read()
                if not ok:
                    break
                if (fi - start_f) % stride:
                    continue
                if cfg["max_width"] and frame.shape[1] > cfg["max_width"]:
                    s = cfg["max_width"] / frame.shape[1]; frame = cv2.resize(frame, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
                t0 = time.perf_counter(); R = pipe.process(frame); dt = time.perf_counter() - t0
                img = pipe.draw(frame, R, 1 / max(dt, 1e-6))
                if writer is None:
                    writer = cv2.VideoWriter(f"{out_dir}/parts/{name}_raw.mp4", cv2.VideoWriter_fourcc(*"mp4v"), fps_eff, img.shape[1::-1])
                writer.write(img); rows += pipe.rows(R, fi, fi / fps)
        finally:
            if writer is not None:
                writer.release()
        if writer is None:
            break
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", f"{out_dir}/parts/{name}_raw.mp4", "-c:v", "libx264", "-preset", "veryfast",
                        "-crf", "23", "-pix_fmt", "yuv420p", f"{out_dir}/parts/{name}.mp4"], check=True)
        os.remove(f"{out_dir}/parts/{name}_raw.mp4")
        pd.DataFrame(rows).to_csv(f"{out_dir}/parts/{name}.csv", index=False)
        done["parts"].append(name); json.dump(done, open(state_path, "w"))
        log(f"{name} : {(pe - ps) / fps:.0f} s de vidéo traitées en {time.time() - t_part:.0f} s")
    cap.release()
    return finalize(out_dir, cfg, fps_eff)


def finalize(out_dir, cfg, fps_eff):
    parts = sorted(f for f in os.listdir(f"{out_dir}/parts") if f.endswith(".mp4"))
    with open(f"{out_dir}/parts/list.txt", "w") as f:
        for p in parts:
            f.write(f"file '{p}'\n")
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "concat", "-safe", "0", "-i", f"{out_dir}/parts/list.txt", "-c", "copy",
                    f"{out_dir}/adas_demo.mp4"], check=True)
    df = pd.concat([pd.read_csv(f"{out_dir}/parts/{p[:-4]}.csv") for p in parts], ignore_index=True)
    df.to_csv(f"{out_dir}/detection_log.csv", index=False)
    per_frame = df.drop_duplicates("frame_id")
    counts = df[df.classe.astype(str) != ""].classe.value_counts()
    aeb = per_frame.aeb_state.value_counts()
    lines = ["Résumé des performances (démonstration QUALITATIVE : la vidéo n'a pas de vérité terrain,",
             "donc ni précision, ni rappel, ni F1, ni mAP ne sont calculés ici).", "",
             f"Images traitées : {len(per_frame)} ({len(per_frame) / fps_eff:.1f} s de vidéo à {fps_eff:.1f} img/s)",
             f"Matériel : {cfg['device_name']} | YOLO11n {cfg['imgsz']} px, seuil {cfg['conf']}",
             f"Temps YOLO par image : médiane {per_frame.yolo_ms.median():.1f} ms, 95e centile {per_frame.yolo_ms.quantile(.95):.1f} ms",
             f"Temps total par image : médiane {per_frame.total_ms.median():.1f} ms ({1000 / per_frame.total_ms.median():.1f} img/s hors dessin)",
             "", "Détections (toutes images confondues) :"] + [f"  {k} : {v}" for k, v in counts.items()] + [
             "", f"Pistes de piétons / cyclistes distinctes : {df.track_id.dropna().nunique()}",
             "", "États de l'AEB virtuel (règle de démonstration, images) :"] + [f"  {k} : {v} ({v / len(per_frame):.0%})" for k, v in aeb.items()] + [
             "", "Rappel : véhicules, feux et cyclistes sont des classes du même modèle mais ne sont pas évalués dans le rapport ;",
             "les panneaux (GTSRB, allemands) ne valent rien sur des panneaux nord-américains (vidéos d'Amérique du Nord)."]
    open(f"{out_dir}/performance_summary.txt", "w").write("\n".join(lines))
    return "\n".join(lines)
