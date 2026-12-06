import argparse
from pathlib import Path

import joblib
import mlflow
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import (
    mean_absolute_error,
    root_mean_squared_error,
    r2_score,
)

parser = argparse.ArgumentParser()
parser.add_argument("--train-data", required=True)
parser.add_argument("--test-data", required=True)
parser.add_argument("--model-output", required=True)
args = parser.parse_args()

train = pd.read_csv(args.train_data)
test = pd.read_csv(args.test_data)

categorical = [
    "contact_type",
    "location",
    "category",
    "subcategory",
    "u_symptom",
    "impact",
    "urgency",
    "assignment_group",
]

numerical = ["observation_delay_hours"]
features = categorical + numerical
target = "resolution_hours"

preprocessor = ColumnTransformer([
    ("categorical", Pipeline([
        ("imputer", SimpleImputer(
            strategy="constant", fill_value="Missing"
        )),
        ("encoder", OneHotEncoder(
            handle_unknown="ignore"
        )),
    ]), categorical),
    ("numerical", Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ]), numerical),
], sparse_threshold=1.0)

model = Pipeline([
    ("preprocessor", preprocessor),
    ("regressor", DecisionTreeRegressor(
        criterion="absolute_error",
        max_depth=8,
        min_samples_leaf=50,
        random_state=42,
    )),
])

with mlflow.start_run():

    mlflow.log_params({
        "model": "Decision tree V2",
        "criterion": "absolute_error",
        "max_depth": 8,
        "min_samples_leaf": 50,
        "random_state": 42,
        "environment": "Azure ML",
        "data_version": 1,
    })

    model.fit(train[features], train[target])

    delay = test["observation_delay_hours"].to_numpy()

    predictions = np.maximum(
        model.predict(test[features]), delay
    )

    baseline = np.maximum(
        train[target].median(), delay
    )

    mae = mean_absolute_error(test[target], predictions)
    baseline_mae = mean_absolute_error(test[target], baseline)

    metrics = {
        "MAE_hours": mae,
        "RMSE_hours": root_mean_squared_error(
            test[target], predictions
        ),
        "R2": r2_score(test[target], predictions),
        "baseline_MAE_hours": baseline_mae,
        "MAE_improvement_percent":
            100 * (baseline_mae - mae) / baseline_mae,
    }

    mlflow.log_metrics(metrics)

    for key, value in metrics.items():
        print(f"{key}: {value:.4f}")

    if not np.isfinite(mae) or mae > baseline_mae:
        raise RuntimeError("Model quality gate FAILED")

    print("Model quality gate: PASS")

    output = Path(args.model_output)
    output.mkdir(parents=True, exist_ok=True)

    joblib.dump(model, output / "final_model.joblib")

    print("Azure model training completed.")
