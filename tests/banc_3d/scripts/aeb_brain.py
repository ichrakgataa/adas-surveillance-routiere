# system python: detection + braking rule. Reads frames from /dev/shm, writes the speed command.
import sys, time, json, os, numpy as np, cv2
sys.path.insert(0, "/home/claude/repo"); import demo
from ultralytics import YOLO
model = YOLO("/home/claude/repo/models/users_yolo11n.pt")
out, dur = sys.argv[1], float(sys.argv[2])
V, N_CONFIRM, RESUME = 4.0, 2, 1.5
open("/dev/shm/aeb_cmd", "w").write(str(V))
log, streak, last_danger, braking, last_t = [], 0, -1e9, False, -1.0
while True:
    try:
        t, x = map(float, open("/dev/shm/aeb_meta").read().split()); img = np.load("/dev/shm/aeb_frame.npy")[:, :, ::-1].copy()
    except Exception:
        time.sleep(0.02); continue
    if t <= last_t: time.sleep(0.01); continue
    last_t = t
    users = demo.detect_users(model, img, 640, 0.10)
    poly = demo.corridor(img.shape[1], img.shape[0])
    n_in = sum(cv2.pointPolygonTest(poly, (bx + w / 2, by + h), False) >= 0 for bx, by, w, h in (u["box"] for u in users))
    streak = streak + 1 if n_in else 0
    if n_in: last_danger = t
    if not braking and streak >= N_CONFIRM: braking = True
    if braking and t - last_danger > RESUME: braking = False
    v = 0.0 if braking else V
    open("/dev/shm/aeb_cmd.tmp", "w").write(str(v)); os.replace("/dev/shm/aeb_cmd.tmp", "/dev/shm/aeb_cmd")
    log.append(dict(t=round(t, 2), x=x, dans_voie=int(n_in), freine=int(braking)))
    if len(log) % 25 == 0: print(log[-1], flush=True)
    if t > dur: break
json.dump(log, open(out, "w"))
