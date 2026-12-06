from pathlib import Path

import joblib
import mlflow
import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.metrics import (
    mean_absolute_error,
    root_mean_squared_error,
    r2_score,
)

ROOT = Path(__file__).resolve().parents[1]

train = pd.read_csv(ROOT / "data/prepared/train_data.csv")
test = pd.read_csv(ROOT / "data/prepared/test_data.csv")

target = "resolution_hours"

features = [
    "contact_type",
    "location",
    "category",
    "subcategory",
    "u_symptom",
    "impact",
    "urgency",
    "assignment_group",
    "observation_delay_hours",
]

X_train = train[features]
y_train = train[target]

X_test = test[features]
y_test = test[target]

model = clone(
    joblib.load(ROOT / "models/decision_tree_v2.joblib")
)

mlflow.set_tracking_uri("http://127.0.0.1:5000")
mlflow.set_experiment("COM774 Incident Resolution Prediction")

with mlflow.start_run(run_name="Final model - Independent test"):

    mlflow.log_params({
        "stage": "final_test",
        "model": "Decision tree V2",
        "criterion": "absolute_error",
        "max_depth": 8,
        "min_samples_leaf": 50,
        "random_state": 42,
    })

    model.fit(X_train, y_train)

    delay = X_test["observation_delay_hours"].to_numpy()

    predictions = np.maximum(
        model.predict(X_test), delay
    )

    baseline = np.maximum(y_train.median(), delay)

    baseline_mae = mean_absolute_error(y_test, baseline)
    model_mae = mean_absolute_error(y_test, predictions)

    metrics = {
        "training_records": len(train),
        "test_records": len(test),
        "baseline_MAE_hours": baseline_mae,
        "baseline_RMSE_hours": root_mean_squared_error(
            y_test, baseline
        ),
        "baseline_R2": r2_score(y_test, baseline),
        "MAE_hours": model_mae,
        "RMSE_hours": root_mean_squared_error(
            y_test, predictions
        ),
        "R2": r2_score(y_test, predictions),
        "MAE_improvement_percent":
            100 * (baseline_mae - model_mae) / baseline_mae,
    }

    model_path = ROOT / "models/final_model.joblib"
    report_path = ROOT / "reports/final_test_metrics.csv"

    joblib.dump(model, model_path)

    pd.DataFrame([metrics]).to_csv(
        report_path, index=False
    )

    mlflow.log_metrics(metrics)
    mlflow.log_artifact(str(model_path))
    mlflow.log_artifact(str(report_path))

    print("\n--- Final independent test results ---")

    for key, value in metrics.items():
        print(f"{key}: {value:.4f}")

print("\nFinal model saved.")
print("Independent test completed.")
print("Results recorded in MLflow.")
