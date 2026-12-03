from pathlib import Path

import joblib
import pandas as pd
import numpy as np

from sklearn.dummy import DummyRegressor
from sklearn.metrics import (
    mean_absolute_error,
    root_mean_squared_error,
    r2_score,
)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/development"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"

MODELS.mkdir(exist_ok=True)
REPORTS.mkdir(exist_ok=True)

train = pd.read_csv(DATA / "development_train.csv")
validation = pd.read_csv(DATA / "validation.csv")

target = "resolution_hours"

y_train = train[target]
y_validation = validation[target]

# The median baseline does not use incident features.
X_train = np.zeros((len(train), 1))
X_validation = np.zeros((len(validation), 1))

model = DummyRegressor(strategy="median")
model.fit(X_train, y_train)

predictions = model.predict(X_validation)

metrics = {
    "model": "Median baseline",
    "training_records": len(train),
    "validation_records": len(validation),
    "median_prediction_hours": float(model.constant_.item()),
    "MAE_hours": mean_absolute_error(
        y_validation, predictions
    ),
    "RMSE_hours": root_mean_squared_error(
        y_validation, predictions
    ),
    "R2": r2_score(y_validation, predictions),
}

print("--- Median baseline results ---")

for name, value in metrics.items():
    if isinstance(value, float):
        print(f"{name}: {value:.4f}")
    else:
        print(f"{name}: {value}")

joblib.dump(model, MODELS / "median_baseline.joblib")

pd.DataFrame([metrics]).to_csv(
    REPORTS / "baseline_metrics.csv", index=False
)

print("\nBaseline model saved.")
print("Validation metrics saved.")
print("Final test dataset not accessed.")
