import os
import mlflow
import joblib
from model import train

mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///registry.db"))
name = "BreastCancerClassifier"
client = mlflow.MlflowClient()
model, scores = train()
with mlflow.start_run() as run:
    mlflow.log_params(dict(seed=42, dataset="Wisconsin-sklearn-1.6.1"))
    mlflow.log_metrics(scores)
    mlflow.sklearn.log_model(model, "model")
    version = mlflow.register_model(f"runs:/{run.info.run_id}/model", name).version
    print(version, scores)
    if min(scores.values()) < 0.90:
        raise SystemExit("Validation refusée")
    client.set_registered_model_alias(name, "candidate", version)
    if os.getenv("PROMOTE") == "1":
        candidate = client.get_model_version_by_alias(name, "candidate")
        if str(candidate.version) != str(version):
            raise SystemExit("Candidat modifié")
        client.set_registered_model_alias(name, "champion", version)
        validated = mlflow.sklearn.load_model(f"models:/{name}/{version}")
        joblib.dump(validated, "model.joblib")
