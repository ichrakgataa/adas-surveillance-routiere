
import sys, os, json, mlflow
spec = json.load(open(sys.argv[1], encoding="utf-8"))
mlflow.set_tracking_uri("sqlite:///" + os.path.abspath(sys.argv[2]))
mlflow.set_experiment(spec["experiment"])
for r in spec["runs"]:
    with mlflow.start_run(run_name=r["name"]):
        mlflow.set_tag("module", r["module"])
        mlflow.log_params(r["params"])
        mlflow.log_metrics(r["metrics"])
        for k, pts in r["steps"].items():
            for s, v in pts:
                mlflow.log_metric(k, float(v), step=int(s))
        for a in r["artifacts"]:
            mlflow.log_artifact(a, "figures")
mlflow.search_runs(experiment_names=[spec["experiment"]]).to_csv(sys.argv[3], index=False)
