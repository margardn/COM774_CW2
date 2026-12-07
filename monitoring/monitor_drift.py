from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

DATA = Path("data/prepared")
REPORTS = Path("reports")
THRESHOLD = 0.10

reference = pd.read_csv(DATA / "train_data.csv")
incoming = pd.read_csv(DATA / "test_data.csv")
metadata = pd.read_csv(DATA / "test_metadata.csv")

for column in ["opened_at", "observation_at", "resolved_at"]:
    metadata[column] = pd.to_datetime(metadata[column])

assert len(incoming) == len(metadata)
assert metadata["number"].is_unique

# Verify that metadata and incident records align.
delay = (
    metadata["observation_at"] - metadata["opened_at"]
).dt.total_seconds() / 3600

duration = (
    metadata["resolved_at"] - metadata["opened_at"]
).dt.total_seconds() / 3600

assert np.allclose(delay, incoming["observation_delay_hours"])
assert np.allclose(duration, incoming["resolution_hours"])

# Simulate a monitoring checkpoint halfway through the replay.
cutoff = metadata["observation_at"].sort_values().iloc[len(metadata) // 2]

early_mask = metadata["observation_at"] < cutoff
late_mask = ~early_mask

labelled_mask = early_mask & (metadata["resolved_at"] <= cutoff)

batch = incoming.loc[early_mask]

features = [
    column for column in reference.columns
    if column != "resolution_hours"
]

results = []

for feature in features:
    if feature == "observation_delay_hours":
        statistic = ks_2samp(
            reference[feature],
            batch[feature]
        ).statistic
        method = "KS"
    else:
        ref_dist = (
            reference[feature]
            .fillna("<MISSING>")
            .value_counts(normalize=True)
        )
        batch_dist = (
            batch[feature]
            .fillna("<MISSING>")
            .value_counts(normalize=True)
        )

        statistic = 0.5 * ref_dist.subtract(
            batch_dist, fill_value=0
        ).abs().sum()

        method = "TVD"

    results.append({
        "feature": feature,
        "method": method,
        "drift_score": statistic,
        "threshold": THRESHOLD,
        "status": "DRIFT" if statistic >= THRESHOLD else "PASS"
    })

report = pd.DataFrame(results)

REPORTS.mkdir(exist_ok=True)
report.to_csv(REPORTS / "monitoring_drift.csv", index=False)

print("MONITORING CHECKPOINT")
print("Reference incidents:", len(reference))
print("Replay cutoff:", cutoff)
print("Incoming incidents:", early_mask.sum())
print("Available resolution labels:", labelled_mask.sum())
print("Labels not yet available:", (early_mask & ~labelled_mask).sum())
print("Later evaluation incidents:", late_mask.sum())

print("\nDRIFT DETECTION RESULTS")
print(report.to_string(index=False))

print("\nFeatures with detected drift:",
      (report["status"] == "DRIFT").sum())

print("\nReport saved:", REPORTS / "monitoring_drift.csv")

# Evaluate the approved Azure model using available outcomes.
import joblib
from sklearn.metrics import mean_absolute_error
from src.predict import predict_resolution

model = joblib.load(
    "models/azure_registered/com774-incident-resolution/"
    "trained_model/final_model.joblib"
)

labelled = incoming.loc[labelled_mask]

actual = labelled["resolution_hours"]

predictions = predict_resolution(model, labelled[features])

baseline = np.maximum(
    reference["resolution_hours"].median(),
    labelled["observation_delay_hours"].to_numpy()
)

model_mae = mean_absolute_error(actual, predictions)
baseline_mae = mean_absolute_error(actual, baseline)

drift_count = int((report["status"] == "DRIFT").sum())
performance_alert = model_mae > baseline_mae
retraining_trigger = drift_count > 0 or performance_alert

performance = pd.DataFrame([{
    "checkpoint": cutoff,
    "labelled_incidents": len(labelled),
    "model_MAE_hours": model_mae,
    "baseline_MAE_hours": baseline_mae,
    "features_with_drift": drift_count,
    "performance_alert": performance_alert,
    "retraining_trigger": retraining_trigger
}])

performance.to_csv(
    REPORTS / "monitoring_performance.csv", index=False
)

print("\nMODEL PERFORMANCE MONITORING")
print(f"Approved model MAE: {model_mae:.4f} hours")
print(f"Baseline MAE:       {baseline_mae:.4f} hours")
print("Performance alert:", performance_alert)
print("Retraining triggered:", retraining_trigger)
print("Report saved: reports/monitoring_performance.csv")
