# conda python: gz-transport side. Writes newest camera frame to /dev/shm, publishes the speed read from /dev/shm/aeb_cmd.
import sys, time, os, numpy as np
from gz.transport13 import Node
from gz.msgs10.image_pb2 import Image
from gz.msgs10.twist_pb2 import Twist
from gz.msgs10.pose_v_pb2 import Pose_V
dur = float(sys.argv[1]); st = {"t": 0.0, "x": float("nan")}
def cam(m):
    t = m.header.stamp.sec + m.header.stamp.nsec * 1e-9; st["t"] = t
    a = np.frombuffer(m.data, np.uint8)[: m.width * m.height * 3].reshape(m.height, m.width, 3)
    np.save("/dev/shm/aeb_tmp.npy", a); os.replace("/dev/shm/aeb_tmp.npy", "/dev/shm/aeb_frame.npy")
    open("/dev/shm/aeb_meta.tmp", "w").write(f"{t} {st['x']}"); os.replace("/dev/shm/aeb_meta.tmp", "/dev/shm/aeb_meta")
def pose(m):
    for p in m.pose:
        if p.name == "ego": st["x"] = p.position.x
n = Node(); n.subscribe(Image, "/adas/camera", cam); n.subscribe(Pose_V, "/world/adas_rue/pose/info", pose)
pub = n.advertise("/model/ego/cmd_vel", Twist)
while st["t"] <= dur:
    try: v = float(open("/dev/shm/aeb_cmd").read().strip())
    except Exception: v = 4.0
    tw = Twist(); tw.linear.x = v; pub.publish(tw); time.sleep(0.05)
tw = Twist(); tw.linear.x = 0.0; pub.publish(tw)
