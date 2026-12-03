import os
import pandas as pd
from pathlib import Path

# Locate the existing files and create an output folder.
folder = Path(os.environ["PIPELINE_DATA_DIR"]).resolve()
output_folder = folder / "prepared_data"
output_folder.mkdir(exist_ok=True)

model_data = pd.read_csv(folder / "incident_model_data.csv")
metadata = pd.read_csv(folder / "incident_model_metadata.csv")

incident_history = pd.read_csv(
    folder / "incident_level.csv",
    usecols=["number", "resolved_at"]
)

# Check that model records and metadata have matching row counts.
if len(model_data) != len(metadata):
    raise ValueError("Model data and metadata have different row counts.")

if metadata["number"].isna().any() or not metadata["number"].is_unique:
    raise ValueError("Incident IDs must be present and unique.")

if not incident_history["number"].is_unique:
    raise ValueError("Incident history contains repeated incident IDs.")

# Parse dates saved by the earlier scripts.
metadata["opened_at"] = pd.to_datetime(
    metadata["opened_at"],
    format="%Y-%m-%d %H:%M:%S",
    errors="raise"
)

incident_history["resolved_at"] = pd.to_datetime(
    incident_history["resolved_at"],
    format="%Y-%m-%d %H:%M:%S",
    errors="raise"
)

# Calculate observation times and round away conversion noise.
metadata["observation_at"] = (
    metadata["opened_at"]
    + pd.to_timedelta(
        model_data["observation_delay_hours"], unit="h"
    )
).dt.round("s")

# Look up resolution dates for checking outcome availability.
resolution_lookup = incident_history.set_index("number")["resolved_at"]
metadata["resolved_at"] = metadata["number"].map(resolution_lookup)

if metadata[["observation_at", "resolved_at"]].isna().any().any():
    raise ValueError("Required observation or resolution dates are missing.")

# Choose the timestamp approximately 80% through the observations.
# All observations sharing the cutoff timestamp go into the test set.
ordered_times = metadata["observation_at"].sort_values()
cutoff_position = int(len(ordered_times) * 0.80)
cutoff = ordered_times.iloc[cutoff_position]

# Training observations must occur before the cutoff.
earlier_observation = metadata["observation_at"].lt(cutoff)

# Their outcomes must also be known before the cutoff.
outcome_available = metadata["resolved_at"].lt(cutoff)

train_mask = earlier_observation & outcome_available
test_mask = metadata["observation_at"].ge(cutoff)

# Count earlier incidents whose outcomes were not yet available.
excluded_mask = earlier_observation & ~outcome_available

train_data = model_data.loc[train_mask].copy()
test_data = model_data.loc[test_mask].copy()

train_metadata = metadata.loc[train_mask].copy()
test_metadata = metadata.loc[test_mask].copy()

# Validate the split before saving.
if train_data.empty or test_data.empty:
    raise ValueError("The split produced an empty training or test set.")

train_ids = set(train_metadata["number"])
test_ids = set(test_metadata["number"])

if train_ids.intersection(test_ids):
    raise ValueError("An incident appears in both sets.")

if (
    len(train_data) + len(test_data) + excluded_mask.sum()
    != len(model_data)
):
    raise ValueError("Split counts do not reconcile.")

# Save raw predictors and target before preprocessing.
train_data.to_csv(output_folder / "train_data.csv", index=False)
test_data.to_csv(output_folder / "test_data.csv", index=False)

# Save IDs and dates separately from the model inputs.
train_metadata.to_csv(
    output_folder / "train_metadata.csv", index=False
)
test_metadata.to_csv(
    output_folder / "test_metadata.csv", index=False
)

print("--- Chronological split ---")
print(f"Test period starts: {cutoff}")
print(f"Original incidents: {len(model_data):,}")
print(f"Training incidents: {len(train_data):,}")
print(f"Test incidents: {len(test_data):,}")

print(
    "Earlier incidents excluded because resolution "
    f"was not yet known: {excluded_mask.sum():,}"
)

print("\nIncidents appearing in both sets: 0")
print("All training outcomes were known before the test period.")

print("\nTraining observation dates:")
print(f"From: {train_metadata['observation_at'].min()}")
print(f"To:   {train_metadata['observation_at'].max()}")

print("\nTest observation dates:")
print(f"From: {test_metadata['observation_at'].min()}")
print(f"To:   {test_metadata['observation_at'].max()}")

print(f"\nFiles saved in:\n{output_folder}")
print("\nNo missing-value filling or encoding performed yet.")