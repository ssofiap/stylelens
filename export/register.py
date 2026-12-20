"""Register an exported ONNX model in MLflow and point the `candidate` alias at it.

Metrics are optional: the gate measures a candidate after its index exists.
"""

import argparse
import os

import mlflow
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

p = argparse.ArgumentParser()
p.add_argument("onnx")
p.add_argument("--name", default="stylelens-clip")
p.add_argument("--arch", required=True)
p.add_argument("--pretrained", required=True, help="open_clip weights tag")
p.add_argument("--p5", type=float)
p.add_argument("--embed-p99-ms", type=float)
a = p.parse_args()

mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000"))
mlflow.set_experiment("stylelens")
client = MlflowClient()

try:
    client.get_registered_model(a.name)
except MlflowException:
    client.create_registered_model(a.name)

with mlflow.start_run(run_name=f"export-{a.arch}-{a.pretrained}") as run:
    mlflow.log_params(
        {
            "arch": a.arch,
            "pretrained": a.pretrained,
            "embedding_dim": 512,
            "runtime": "onnxruntime-cpu",
        }
    )
    metrics = {"precision_at_5": a.p5, "embed_p99_ms": a.embed_p99_ms}
    metrics = {k: v for k, v in metrics.items() if v is not None}
    if metrics:
        mlflow.log_metrics(metrics)
    mlflow.log_artifact(a.onnx, artifact_path="model")
    mv = client.create_model_version(
        a.name,
        source=f"{run.info.artifact_uri}/model",
        run_id=run.info.run_id,
        tags={"arch": a.arch, "pretrained": a.pretrained},
    )

client.set_registered_model_alias(a.name, "candidate", mv.version)
print(f"registered {a.name} v{mv.version} ({a.arch}/{a.pretrained}) -> alias 'candidate'")
