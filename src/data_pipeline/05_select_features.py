import os
import pandas as pd
from pathlib import Path

# Locate files beside this script.
folder = Path(os.environ["PIPELINE_DATA_DIR"]).resolve()
input_file = folder / "incident_level.csv"

df = pd.read_csv(
    input_file,
    dtype={"cmdb_ci": "string", "caused_by": "string"}
)

# Select details recorded at the earliest suitable observation.
# These are candidate predictors; their usefulness is assessed later.
predictors = [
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

# The value we want the model to predict.
target = "resolution_hours"

# Keep identifiers and opening dates separately.
# They support traceability and a later chronological split.
metadata_columns = ["number", "opened_at"]

# Check that every required column exists.
required_columns = predictors + [target] + metadata_columns
missing_columns = [
    column for column in required_columns
    if column not in df.columns
]

if missing_columns:
    raise ValueError(f"Required columns are missing: {missing_columns}")

# Confirm that each row represents a different incident.
if df["number"].isna().any() or not df["number"].is_unique:
    raise ValueError("Incident identifiers must be present and unique.")

# Validate the target and observation delay.
if df[target].isna().any() or df[target].lt(0).any():
    raise ValueError("Resolution hours must be present and non-negative.")

delay = df["observation_delay_hours"]

if delay.isna().any() or delay.lt(0).any():
    raise ValueError("Observation delays must be present and non-negative.")

if delay.ge(df[target]).any():
    raise ValueError("An observation occurs at or after resolution.")

# Create the modelling dataset and matching metadata.
model_data = df[predictors + [target]].copy()
metadata = df[metadata_columns].copy()

# Save both files in the same row order.
model_file = folder / "incident_model_data.csv"
metadata_file = folder / "incident_model_metadata.csv"

model_data.to_csv(model_file, index=False)
metadata.to_csv(metadata_file, index=False)

# Report what was selected.
print(f"Incidents retained: {len(model_data):,}")
print(f"Predictor columns: {len(predictors)}")
print(f"Target: {target}")

print("\nSelected predictors:")
for column in predictors:
    print(f"- {column}")

excluded_columns = [
    column for column in df.columns
    if column not in predictors + [target]
]

print("\nColumns excluded from model inputs:")
for column in excluded_columns:
    print(f"- {column}")

print("\nMissing values in selected predictors:")
print(model_data[predictors].isna().sum().to_string())

print(f"\nModel data saved to:\n{model_file}")
print(f"\nMatching metadata saved to:\n{metadata_file}")