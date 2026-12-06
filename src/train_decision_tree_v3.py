import mlflow
from pathlib import Path

import joblib
import pandas as pd
import numpy as np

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

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/development"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"

train = pd.read_csv(DATA / "development_train.csv")
validation = pd.read_csv(DATA / "validation.csv")

target = "resolution_hours"

categorical_features = [
    "contact_type",
    "location",
    "category",
    "subcategory",
    "u_symptom",
    "impact",
    "urgency",
    "assignment_group",
]

numerical_features = [
    "observation_delay_hours",
]

features = categorical_features + numerical_features

X_train = train[features]
y_train = train[target]

X_validation = validation[features]
y_validation = validation[target]

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(
        strategy="constant",
        fill_value="Missing",
    )),
    ("encoder", OneHotEncoder(
        handle_unknown="ignore",
    )),
])

numerical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
])

preprocessor = ColumnTransformer(
    transformers=[
        ("categorical", categorical_pipeline,
         categorical_features),
        ("numerical", numerical_pipeline,
         numerical_features),
    ],
    sparse_threshold=1.0,
)

model = Pipeline([
    ("preprocessor", preprocessor),
    ("regressor", DecisionTreeRegressor(criterion="absolute_error", max_depth=10, min_samples_leaf=50, random_state=42)),
])

mlflow.set_tracking_uri("http://127.0.0.1:5000")
mlflow.set_experiment("COM774 Incident Resolution Prediction")
mlflow.start_run(run_name="Iteration 3 - Decision tree")

mlflow.log_params({
    "iteration": 3,
    "model": "Decision tree",
    "criterion": "absolute_error",
    "max_depth": 10,
    "min_samples_leaf": 50,
    "random_state": 42,
})

model.fit(X_train, y_train)

raw_predictions = model.predict(X_validation)

# Total resolution cannot precede the observation.
predictions = np.maximum(
    raw_predictions,
    X_validation["observation_delay_hours"].to_numpy(),
)

metrics = {
    "model": "Decision tree iteration 3",
    "criterion": "absolute_error",
    "max_depth": 10,
    "min_samples_leaf": 50,
    "training_records": len(train),
    "validation_records": len(validation),
    "adjusted_predictions": int(
        np.sum(raw_predictions != predictions)
    ),
    "MAE_hours": mean_absolute_error(
        y_validation, predictions
    ),
    "RMSE_hours": root_mean_squared_error(
        y_validation, predictions
    ),
    "R2": r2_score(y_validation, predictions),
}

baseline = pd.read_csv(
    REPORTS / "baseline_metrics.csv"
).iloc[0]

metrics["MAE_improvement_percent"] = (
    100 * (
        baseline["MAE_hours"] - metrics["MAE_hours"]
    ) / baseline["MAE_hours"]
)

print("--- Decision tree regression results ---")

for name, value in metrics.items():
    if isinstance(value, float):
        print(f"{name}: {value:.4f}")
    else:
        print(f"{name}: {value}")

joblib.dump(model, MODELS / "decision_tree_v3.joblib")

pd.DataFrame([metrics]).to_csv(
    REPORTS / "decision_tree_v3_metrics.csv", index=False
)

print("\nDecision tree model and preprocessor saved.")
print("Validation metrics saved.")
print("Final test dataset not accessed.")

for key, value in metrics.items():
    if isinstance(value, (int, float)):
        mlflow.log_metric(key, value)

mlflow.log_artifact(str(MODELS / "decision_tree_v3.joblib"))
mlflow.log_artifact(str(REPORTS / "decision_tree_v3_metrics.csv"))
mlflow.end_run()

print("Iteration 3 recorded in MLflow.")
