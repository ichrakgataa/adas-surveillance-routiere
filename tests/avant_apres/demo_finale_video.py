"""Improved system only (M3 v2 + traffic-light CNN), on the bench frames or on a video; writes one annotated video."""
import os, sys, glob, re, cv2, numpy as np, time, importlib.util
spec = importlib.util.spec_from_file_location("s", "/home/claude/final_demo/setup_pipes.py"); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
pipe = m.pipes["APRES"]
if os.environ.get("NOSIGNS"): pipe.cfg["signs"] = False; pipe.cfg["signs_note"] = "Panneaux (M3) : off, GTSRB = panneaux europeens"   # real videos: North American signs, the GTSRB CNN does not apply
mode, out = sys.argv[1], sys.argv[2]
def frames():
    if mode == "banc":
        for f in sorted(glob.glob("/home/claude/sim/run_full3/*.ppm")): yield cv2.imread(f)
    else:
        src, start, dur = sys.argv[3], float(sys.argv[4]), float(sys.argv[5])
        cap = cv2.VideoCapture(src); fps = cap.get(cv2.CAP_PROP_FPS); stride = max(1, round(fps / 5)); cap.set(cv2.CAP_PROP_POS_FRAMES, int(start * fps))
        for i in range(int(dur * fps)):
            ok, img = cap.read()
            if not ok: break
            if i % stride == 0: yield cv2.resize(img, (1280, int(img.shape[0] * 1280 / img.shape[1])), interpolation=cv2.INTER_AREA)
pipe.reset(5.0); w = None
for img in frames():
    t0 = time.perf_counter(); R = pipe.process(img); dt = time.perf_counter() - t0
    v = pipe.draw(img, R, 1 / max(dt, 1e-6))
    bar = np.full((46, v.shape[1], 3), (30, 30, 30), np.uint8)
    cv2.putText(bar, "Systeme complet avec ameliorations", (14, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (90, 200, 255), 2, cv2.LINE_AA)
    v = np.vstack([bar, v]); v = v[: v.shape[0] // 2 * 2, : v.shape[1] // 2 * 2]
    if w is None: w = cv2.VideoWriter(out + "_raw.mp4", cv2.VideoWriter_fourcc(*"mp4v"), 5.0, v.shape[1::-1])
    w.write(v)
w.release(); print("ok")
