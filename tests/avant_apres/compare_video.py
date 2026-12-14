import sys, json, cv2, numpy as np, time
sys.path.insert(0, "/home/claude/final_demo")
src, start, dur, out = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), sys.argv[4]
import importlib.util
spec = importlib.util.spec_from_file_location("cb_setup", "/home/claude/final_demo/setup_pipes.py"); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
pipes = m.pipes
cap = cv2.VideoCapture(src); fps = cap.get(cv2.CAP_PROP_FPS); stride = max(1, round(fps / 5))
cap.set(cv2.CAP_PROP_POS_FRAMES, int(start * fps))
for p in pipes.values(): p.reset(fps / stride)
writer = None; n = 0; fi = 0; counts = {k: {} for k in pipes}
while fi < dur * fps:
    ok, img = cap.read(); fi += 1
    if not ok: break
    if (fi - 1) % stride: continue
    img = cv2.resize(img, (1280, int(img.shape[0] * 1280 / img.shape[1])), interpolation=cv2.INTER_AREA)
    views = []
    for name, pipe in pipes.items():
        t0 = time.perf_counter(); R = pipe.process(img); dt = time.perf_counter() - t0
        for d in R["lights"]: counts[name][d["state"]] = counts[name].get(d["state"], 0) + 1
        counts[name]["panneaux"] = counts[name].get("panneaux", 0) + len(R["signs"])
        v = pipe.draw(img, R, 1 / max(dt, 1e-6))
        bar = np.full((52, v.shape[1], 3), (30, 30, 30), np.uint8)
        label = "AVANT : version de la soutenance" if name == "AVANT" else "APRES : panneaux M3 v2 + feux CNN"
        cv2.putText(bar, label, (14, 36), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (90, 200, 255) if name == "APRES" else (200, 200, 200), 2, cv2.LINE_AA)
        views.append(np.vstack([bar, v]))
    frame = np.hstack([views[0], np.full((views[0].shape[0], 8, 3), 255, np.uint8), views[1]])
    frame = cv2.resize(frame, (1920, int(frame.shape[0] * 1920 / frame.shape[1]) // 2 * 2), interpolation=cv2.INTER_AREA)
    if writer is None: writer = cv2.VideoWriter(out + "_raw.mp4", cv2.VideoWriter_fourcc(*"mp4v"), fps / stride, frame.shape[1::-1])
    writer.write(frame); n += 1
writer.release(); print(n, "images", json.dumps(counts, ensure_ascii=False))
