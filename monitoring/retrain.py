from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from src.predict import predict_resolution
from src.quality_gate import passes_quality_gate

DATA = Path("data/prepared")

reference = pd.read_csv(DATA / "train_data.csv")
incoming = pd.read_csv(DATA / "test_data.csv")

metadata = pd.read_csv(
    DATA / "test_metadata.csv",
    parse_dates=["opened_at", "observation_at", "resolved_at"]
)

monitoring = pd.read_csv(
    "reports/monitoring_performance.csv"
).iloc[0]

if str(monitoring["retraining_trigger"]).lower() != "true":
    raise SystemExit("Retraining not required")

cutoff = pd.Timestamp(monitoring["checkpoint"])

assert len(incoming) == len(metadata)
assert metadata["number"].is_unique

delay = (
    metadata["observation_at"] - metadata["opened_at"]
).dt.total_seconds() / 3600

duration = (
    metadata["resolved_at"] - metadata["opened_at"]
).dt.total_seconds() / 3600

assert np.allclose(delay, incoming["observation_delay_hours"])
assert np.allclose(duration, incoming["resolution_hours"])

new_mask = (
    (metadata["observation_at"] < cutoff)
    & (metadata["resolved_at"] <= cutoff)
)

evaluation_mask = metadata["observation_at"] >= cutoff

assert not (new_mask & evaluation_mask).any()

new_data = incoming.loc[new_mask]
evaluation = incoming.loc[evaluation_mask]

combined = pd.concat(
    [reference, new_data], ignore_index=True
)

target = "resolution_hours"

features = [
    column for column in reference.columns
    if column != target
]

champion = joblib.load(
    "models/azure_registered/com774-incident-resolution/"
    "trained_model/final_model.joblib"
)

challenger = clone(champion)

print("RETRAINING PIPELINE", flush=True)
print("Checkpoint:", cutoff)
print("Original training incidents:", len(reference))
print("New labelled incidents:", len(new_data))
print("Combined training incidents:", len(combined))
print("Later evaluation incidents:", len(evaluation))
print("\nTraining challenger model...", flush=True)

challenger.fit(combined[features], combined[target])

actual = evaluation[target]

champion_predictions = predict_resolution(
    champion, evaluation[features]
)

challenger_predictions = predict_resolution(
    challenger, evaluation[features]
)

baseline_predictions = np.maximum(
    reference[target].median(),
    evaluation["observation_delay_hours"].to_numpy()
)

results = []

for name, predictions in [
    ("Baseline", baseline_predictions),
    ("Champion", champion_predictions),
    ("Challenger", challenger_predictions)
]:
    results.append({
        "model": name,
        "MAE_hours": mean_absolute_error(actual, predictions),
        "RMSE_hours": np.sqrt(
            mean_squared_error(actual, predictions)
        ),
        "R2": r2_score(actual, predictions)
    })

report = pd.DataFrame(results)

baseline_mae = results[0]["MAE_hours"]
champion_mae = results[1]["MAE_hours"]
challenger_mae = results[2]["MAE_hours"]

accepted = (
    passes_quality_gate(challenger_mae, champion_mae)
    and passes_quality_gate(challenger_mae, baseline_mae)
)

decision = "ACCEPT" if accepted else "REJECT"

report.to_csv("reports/retraining_metrics.csv", index=False)

pd.DataFrame([{
    "checkpoint": cutoff,
    "original_training_incidents": len(reference),
    "new_labelled_incidents": len(new_data),
    "combined_training_incidents": len(combined),
    "evaluation_incidents": len(evaluation),
    "champion_MAE_hours": champion_mae,
    "challenger_MAE_hours": challenger_mae,
    "decision": decision
}]).to_csv("reports/retraining_decision.csv", index=False)

joblib.dump(challenger, "models/retraining_candidate.joblib")

print("\nMODEL COMPARISON")
print(report.to_string(index=False))

print("\nAUTOMATED MODEL ACCEPTANCE")
print("Decision:", decision)
print("Production champion unchanged: True")
print("Candidate saved: models/retraining_candidate.joblib")
print("Reports saved successfully")
