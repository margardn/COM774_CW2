import hashlib

import mlflow
import pandas as pd

mlflow.set_tracking_uri("http://127.0.0.1:5000")

experiment = mlflow.get_experiment_by_name(
    "COM774 Incident Resolution Prediction"
)

assert experiment is not None
assert experiment.experiment_id == "2"

performance = pd.read_csv(
    "reports/monitoring_performance.csv"
).iloc[0]

decision = pd.read_csv(
    "reports/retraining_decision.csv"
).iloc[0]

metrics = pd.read_csv("reports/retraining_metrics.csv")

with mlflow.start_run(
    experiment_id=experiment.experiment_id,
    run_name="Monitoring and Retraining - Challenger v1"
) as run:

    mlflow.log_params({
        "method": "chronological_historical_replay",
        "checkpoint": str(decision["checkpoint"]),
        "drift_threshold": 0.10,
        "original_training_incidents": 16958,
        "new_labelled_incidents": 1785,
        "combined_training_incidents": 18743,
        "evaluation_incidents": 2290,
        "champion_version": "1",
        "acceptance_metric": "MAE",
        "previously_evaluated_data": True
    })

    mlflow.log_metrics({
        "features_with_drift": float(
            performance["features_with_drift"]
        ),
        "monitoring_model_mae": float(
            performance["model_MAE_hours"]
        ),
        "monitoring_baseline_mae": float(
            performance["baseline_MAE_hours"]
        )
    })

    for _, row in metrics.iterrows():
        name = row["model"].lower()

        mlflow.log_metrics({
            f"{name}_mae": float(row["MAE_hours"]),
            f"{name}_rmse": float(row["RMSE_hours"]),
            f"{name}_r2": float(row["R2"])
        })

    mlflow.set_tags({
        "retraining_triggered": "true",
        "acceptance_decision": str(decision["decision"]),
        "production_promotion": "false",
        "evaluation_type": "historical simulation"
    })

    for filename in [
        "monitoring_drift.csv",
        "monitoring_performance.csv",
        "retraining_metrics.csv",
        "retraining_decision.csv"
    ]:
        mlflow.log_artifact(f"reports/{filename}", "reports")

    candidate = "models/retraining_candidate.joblib"

    with open(candidate, "rb") as f:
        mlflow.log_param(
            "candidate_sha256",
            hashlib.sha256(f.read()).hexdigest()
        )

    mlflow.log_artifact(candidate, "models")

    print("MLflow run ID:", run.info.run_id)
    print("Acceptance decision:", decision["decision"])

print("PASS: Monitoring and retraining results logged")
