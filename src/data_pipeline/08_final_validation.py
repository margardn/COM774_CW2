import os
import pandas as pd
import numpy as np

from pathlib import Path
from scipy import sparse

# Locate the source files and prepared outputs.
folder = Path(os.environ["PIPELINE_DATA_DIR"]).resolve()
prepared = folder / "prepared_data"

original = pd.read_csv(
    folder / "incident_event_log.csv",
    low_memory=False
)

cleaned = pd.read_csv(
    folder / "incident_event_log_cleaned.csv",
    low_memory=False
)

incidents = pd.read_csv(
    folder / "incident_level.csv",
    usecols=["number", "resolution_hours"]
)

model_data = pd.read_csv(folder / "incident_model_data.csv")
model_metadata = pd.read_csv(folder / "incident_model_metadata.csv")

train = pd.read_csv(prepared / "train_data.csv")
test = pd.read_csv(prepared / "test_data.csv")

train_metadata = pd.read_csv(prepared / "train_metadata.csv")
test_metadata = pd.read_csv(prepared / "test_metadata.csv")

X_train = sparse.load_npz(prepared / "X_train_prepared.npz")
X_test = sparse.load_npz(prepared / "X_test_prepared.npz")

y_train = pd.read_csv(prepared / "y_train.csv")
y_test = pd.read_csv(prepared / "y_test.csv")

features = pd.read_csv(prepared / "prepared_feature_names.csv")

# Collect checks and stop before reporting success if any fail.
checks = []


def check(description, condition):
    passed = bool(condition)
    checks.append({
        "Check": description,
        "Result": "PASS" if passed else "FAIL"
    })


# Check the event-level cleaning outputs.
check(
    "Cleaning retained the original row count",
    len(original) == len(cleaned)
)

check(
    "Cleaning retained the original column structure",
    original.columns.equals(cleaned.columns)
)

check(
    "No question-mark markers remain",
    not cleaned.eq("?").any().any()
)

check(
    "No unexplained -100 incident states remain",
    not cleaned["incident_state"].astype(str).eq("-100").any()
)

# Check incident-level records and model metadata.
check(
    "Incident-level identifiers are present and unique",
    incidents["number"].notna().all()
    and incidents["number"].is_unique
)

check(
    "Feature selection retained all prepared incidents",
    len(model_data) == len(incidents) == len(model_metadata)
)

check(
    "Model metadata matches incident-level row order",
    model_metadata["number"].equals(incidents["number"])
)

# Confirm that split records match their source by incident ID.
source = model_data.copy()
source.index = model_metadata["number"]


def split_matches_source(data, metadata):
    ids = metadata["number"]

    if (
        len(data) != len(metadata)
        or ids.isna().any()
        or not ids.is_unique
        or not ids.isin(source.index).all()
    ):
        return False

    expected = source.loc[ids].reset_index(drop=True)

    try:
        pd.testing.assert_frame_equal(
            data.reset_index(drop=True),
            expected,
            check_dtype=False,
            check_exact=False,
            rtol=1e-10,
            atol=1e-10
        )
        return True
    except AssertionError:
        return False


check(
    "Training records match their source incident IDs",
    split_matches_source(train, train_metadata)
)

check(
    "Test records match their source incident IDs",
    split_matches_source(test, test_metadata)
)

check(
    "No incident appears in both sets",
    set(train_metadata["number"]).isdisjoint(
        set(test_metadata["number"])
    )
)

# Check chronological separation and outcome availability.
for metadata in [train_metadata, test_metadata]:
    for column in ["observation_at", "resolved_at"]:
        metadata[column] = pd.to_datetime(
            metadata[column],
            errors="raise"
        )

cutoff = test_metadata["observation_at"].min()

check(
    "All training observations precede the test period",
    train_metadata["observation_at"].notna().all()
    and train_metadata["observation_at"].lt(cutoff).all()
)

check(
    "All training outcomes were known before testing",
    train_metadata["resolved_at"].notna().all()
    and train_metadata["resolved_at"].lt(cutoff).all()
)

# Check matrix dimensions and numeric values.
check(
    "Training matrix row count matches training records",
    X_train.shape[0] == len(train) == len(y_train)
)

check(
    "Test matrix row count matches test records",
    X_test.shape[0] == len(test) == len(y_test)
)

check(
    "Prepared column counts match feature names",
    X_train.shape[1] == X_test.shape[1] == len(features)
)

check(
    "Prepared feature names are unique",
    features["feature"].is_unique
)

check(
    "Prepared inputs contain only finite numbers",
    np.isfinite(X_train.data).all()
    and np.isfinite(X_test.data).all()
)

# Check that saved targets retain their values and row order.
for name, data, targets in [
    ("Training", train, y_train),
    ("Test", test, y_test)
]:
    actual = targets["resolution_hours"].to_numpy()

    check(
        f"{name} targets are finite and non-negative",
        np.isfinite(actual).all() and (actual >= 0).all()
    )

    matches = (
        len(actual) == len(data)
        and np.allclose(
            actual,
            data["resolution_hours"].to_numpy(),
            rtol=1e-10,
            atol=1e-10
        )
    )

    check(f"{name} targets retain source values and order", matches)

# Create a before-and-after summary.
summary = pd.DataFrame([
    {
        "Measure": "Original event rows",
        "Value": len(original)
    },
    {
        "Measure": "Original distinct incidents",
        "Value": original["number"].nunique()
    },
    {
        "Measure": "Original columns",
        "Value": original.shape[1]
    },
    {
        "Measure": "Original exact duplicate rows",
        "Value": original.duplicated().sum()
    },
    {
        "Measure": "Original question-mark cells",
        "Value": original.eq("?").sum().sum()
    },
    {
        "Measure": "Cleaned event rows",
        "Value": len(cleaned)
    },
    {
        "Measure": "Prepared incident records",
        "Value": len(incidents)
    },
    {
        "Measure": "Selected predictors",
        "Value": model_data.shape[1] - 1
    },
    {
        "Measure": "Training incidents",
        "Value": len(train)
    },
    {
        "Measure": "Test incidents",
        "Value": len(test)
    },
    {
        "Measure": "Prepared incidents excluded from this split",
        "Value": len(model_data) - len(train) - len(test)
    },
    {
        "Measure": "Encoded and scaled predictor columns",
        "Value": X_train.shape[1]
    },
])

results = pd.DataFrame(checks)
all_passed = results["Result"].eq("PASS").all()

report = (
    "--- Final validation ---\n"
    + results.to_string(index=False)
    + "\n\n--- Preparation summary ---\n"
    + summary.to_string(index=False)
    + f"\n\nTest period starts: {cutoff}"
    + "\n\nOverall result: "
    + ("PASS" if all_passed else "FAIL")
    + "\nNo prediction model has been trained or evaluated.\n"
)

# Save reports without changing existing data files.
summary.to_csv(prepared / "preparation_summary.csv", index=False)

(prepared / "final_validation_report.txt").write_text(
    report,
    encoding="utf-8"
)

print(report)
print(f"\nReports saved in:\n{prepared}")

if not all_passed:
    raise ValueError("Validation failed. Review the reported checks.")