
import sys, os, json, pandas as pd
from evidently import Report
from evidently.presets import DataDriftPreset
ref = pd.read_csv(sys.argv[1]); out = sys.argv[2]; resume = {}
for path in sys.argv[3:]:
    cur = pd.read_csv(path); name = os.path.basename(path)[:-4]
    cols = [c for c in ref.columns if c in cur.columns]
    snap = Report([DataDriftPreset()]).run(cur[cols], ref[cols])
    snap.save_html(os.path.join(out, name + ".html"))
    m = snap.dict()["metrics"]
    resume[name] = {"part": m[0]["value"]["share"], "colonnes": {x["config"]["column"]: [x["config"]["method"], x["value"]] for x in m[1:] if "column" in x["config"]}}
json.dump(resume, open(os.path.join(out, "resume.json"), "w"), indent=1)
