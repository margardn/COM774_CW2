import argparse
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

parser = argparse.ArgumentParser()
parser.add_argument(
    "--input-dir",
    type=Path,
    default=ROOT / "data/prepared",
)
parser.add_argument(
    "--output-dir",
    type=Path,
    default=ROOT / "data/development",
)
args = parser.parse_args()

data = pd.read_csv(args.input_dir / "train_data.csv")
metadata = pd.read_csv(
    args.input_dir / "train_metadata.csv",
    parse_dates=["opened_at", "observation_at", "resolved_at"],
)

assert len(data) == len(metadata)
assert metadata["number"].is_unique

assert metadata[
    ["opened_at", "observation_at", "resolved_at"]
].notna().all().all()

# Verify that metadata and modelling records align.
expected_delay = (
    metadata["observation_at"] - metadata["opened_at"]
).dt.total_seconds() / 3600

expected_target = (
    metadata["resolved_at"] - metadata["opened_at"]
).dt.total_seconds() / 3600

np.testing.assert_allclose(
    data["observation_delay_hours"],
    expected_delay,
    rtol=0,
    atol=1e-10,
)

np.testing.assert_allclose(
    data["resolution_hours"],
    expected_target,
    rtol=0,
    atol=1e-10,
)

# Sort aligned data and metadata chronologically.
order = metadata.sort_values(
    ["observation_at", "number"]
).index

data = data.loc[order].reset_index(drop=True)
metadata = metadata.loc[order].reset_index(drop=True)

assert metadata["observation_at"].is_monotonic_increasing

# Establish an approximately 80/20 chronological split.
cutoff = metadata["observation_at"].iloc[int(len(metadata) * 0.8)]

earlier = metadata["observation_at"] < cutoff
known_outcome = metadata["resolved_at"] < cutoff

train_mask = earlier & known_outcome
validation_mask = ~earlier
excluded_mask = earlier & ~known_outcome

train = data.loc[train_mask].reset_index(drop=True)
validation = data.loc[validation_mask].reset_index(drop=True)

train_meta = metadata.loc[train_mask].reset_index(drop=True)
validation_meta = metadata.loc[validation_mask].reset_index(drop=True)

# Leakage prevention checks.
assert len(train) > 0
assert len(validation) > 0
assert train_meta["observation_at"].max() < cutoff
assert train_meta["resolved_at"].max() < cutoff
assert validation_meta["observation_at"].min() >= cutoff

assert set(train_meta["number"]).isdisjoint(
    validation_meta["number"]
)

assert (
    len(train) + len(validation) + excluded_mask.sum()
    == len(data)
)

output = args.output_dir
output.mkdir(parents=True, exist_ok=False)

train.to_csv(output / "development_train.csv", index=False)
validation.to_csv(output / "validation.csv", index=False)

train_meta.to_csv(
    output / "development_train_metadata.csv", index=False
)
validation_meta.to_csv(
    output / "validation_metadata.csv", index=False
)

print("--- Internal chronological validation split ---")
print(f"Original training records: {len(data):,}")
print(f"Validation cutoff: {cutoff}")
print(f"Development training records: {len(train):,}")
print(f"Validation records: {len(validation):,}")
print(f"Excluded unknown outcomes: {excluded_mask.sum():,}")

print("\nDevelopment training period:")
print(f"From: {train_meta['observation_at'].min()}")
print(f"To:   {train_meta['observation_at'].max()}")

print("\nValidation period:")
print(f"From: {validation_meta['observation_at'].min()}")
print(f"To:   {validation_meta['observation_at'].max()}")

print("\nAll leakage prevention checks: PASS")
print("Final test dataset not accessed.")
print(f"Files saved to: {output}")
