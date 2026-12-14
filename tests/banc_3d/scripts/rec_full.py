# Record RGB frames + ground-truth 2D boxes (boundingbox camera) from Gazebo, via gz-transport.
import os, sys, time, json
from gz.transport13 import Node
from gz.msgs10.image_pb2 import Image
from gz.msgs10.annotated_axis_aligned_2d_box_v_pb2 import AnnotatedAxisAligned2DBox_V
out, dur = sys.argv[1], float(sys.argv[2]); os.makedirs(out, exist_ok=True)
st = {"n": 0, "t": 0.0}; gt = {}
def ts(h): return round(h.stamp.sec + h.stamp.nsec * 1e-9, 3)
def cam(m):
    t = ts(m.header); st["t"] = t
    if t > dur: return
    with open(os.path.join(out, f"{st['n']:05d}_t{t:08.3f}.ppm"), "wb") as f:
        f.write(f"P6 {m.width} {m.height} 255\n".encode()); f.write(m.data[: m.width * m.height * 3])
    st["n"] += 1
def box(m):
    t = ts(m.header)
    if t > dur: return
    gt[f"{t:.3f}"] = [[b.label, b.box.min_corner.x, b.box.min_corner.y, b.box.max_corner.x, b.box.max_corner.y] for b in m.annotated_box]
n = Node(); assert n.subscribe(Image, "/adas/camera", cam); assert n.subscribe(AnnotatedAxisAligned2DBox_V, "/adas/bbox", box)
t0 = time.time()
while st["t"] <= dur and time.time() - t0 < 2400:
    time.sleep(3); print(f"{time.time()-t0:5.0f} s | t_sim {st['t']:.1f} | {st['n']} images | {len(gt)} GT", flush=True)
json.dump(gt, open(os.path.join(out, "gt.json"), "w"))
