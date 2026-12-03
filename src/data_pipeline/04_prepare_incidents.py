import pandas as pd
from pathlib import Path

# Locate the intermediate input and new incident-level output.
folder = Path(__file__).resolve().parent
input_file = folder / "incident_event_log_cleaned.csv"
output_file = folder / "incident_level.csv"

df = pd.read_csv(
    input_file,
    dtype={"cmdb_ci": "string", "caused_by": "string"}
)

# Restore the timestamp types.
for column in ["opened_at", "sys_updated_at", "resolved_at"]:
    df[column] = pd.to_datetime(
        df[column],
        format="%Y-%m-%d %H:%M:%S",
        errors="raise"
    )

original_incidents = df["number"].nunique()

# Confirm each incident has at most one known resolution timestamp.
resolution_counts = df.groupby("number")["resolved_at"].nunique()

if resolution_counts.gt(1).any():
    raise ValueError("Conflicting resolution timestamps require review.")

# Obtain the known outcome from the incident history.
# This is used only for the target, not as a predictor.
resolution_lookup = df.groupby("number")["resolved_at"].max()

# Keep only events with valid timing relative to opening.
valid_event = (
    df["opened_at"].notna()
    & df["sys_updated_at"].notna()
    & df["sys_updated_at"].ge(df["opened_at"])
)

print(f"Events excluded for invalid timing: {(~valid_event).sum():,}")

# Preserve source order as a final tie-breaker.
df["_source_order"] = range(len(df))

# Select one complete event row per incident.
# Break equal timestamps by update count, then source order.
incidents = (
    df.loc[valid_event]
    .sort_values(
        ["number", "sys_updated_at", "sys_mod_count", "_source_order"]
    )
    .drop_duplicates(subset="number", keep="first")
    .drop(columns="_source_order")
    .copy()
)

print(
    "Incidents with no valid initial event:",
    f"{original_incidents - len(incidents):,}"
)

# Attach the known resolution date, including where it was
# missing from the selected initial row.
incidents["resolved_at"] = incidents["number"].map(resolution_lookup)

missing_target = incidents["resolved_at"].isna()
print(f"Incidents excluded for missing resolution: {missing_target.sum():,}")

incidents = incidents.loc[~missing_target].copy()

# Calculate the target in elapsed hours.
incidents["resolution_hours"] = (
    incidents["resolved_at"] - incidents["opened_at"]
).dt.total_seconds() / 3600

# Check whether the selected event already occurs at/after resolution.
# Such observations do not represent an unresolved incident.
already_resolved = (
    incidents["sys_updated_at"].ge(incidents["resolved_at"])
    | incidents["incident_state"].isin(["Resolved", "Closed"])
)

print(
    "Incidents excluded because selected event is already resolved:",
    f"{already_resolved.sum():,}"
)

incidents = incidents.loc[~already_resolved].copy()

# Record how long after opening the selected observation occurs.
# This helps us describe the actual prediction point.
incidents["observation_delay_hours"] = (
    incidents["sys_updated_at"] - incidents["opened_at"]
).dt.total_seconds() / 3600

# Validate the prepared records.
assert incidents["number"].is_unique
assert incidents["resolution_hours"].notna().all()
assert incidents["resolution_hours"].ge(0).all()

# Save a separate incident-level file.
incidents.to_csv(
    output_file,
    index=False,
    date_format="%Y-%m-%d %H:%M:%S"
)

print(f"\nOriginal incidents: {original_incidents:,}")
print(f"Prepared incidents: {len(incidents):,}")

print("\nResolution time in hours:")
print(incidents["resolution_hours"].describe().to_string())

print("\nDelay between opening and selected event in hours:")
print(incidents["observation_delay_hours"].describe().to_string())

print(f"\nSaved to:\n{output_file}")











# Display incident-preparation results in a native Mac dialog.
import subprocess
from pathlib import Path

display_folder = Path(__file__).resolve().parent

display_events = pd.read_csv(
    display_folder / "incident_event_log_cleaned.csv",
    low_memory=False
)

display_incidents = pd.read_csv(
    display_folder / "incident_level.csv",
    low_memory=False
)

# Read the dates needed for these summary checks.
for display_column in ["opened_at", "sys_updated_at", "resolved_at"]:
    display_events[display_column] = pd.to_datetime(
        display_events[display_column],
        format="%Y-%m-%d %H:%M:%S",
        errors="raise"
    )

# Count events with updates before opening.
display_invalid = (
    display_events["sys_updated_at"] < display_events["opened_at"]
)

display_original_count = display_events["number"].nunique()

# Check whether every incident still has a valid timed event.
display_valid_ids = display_events.loc[
    ~display_invalid, "number"
].nunique()

display_no_valid = display_original_count - display_valid_ids

# Count incidents with no resolution timestamp anywhere.
display_resolution_counts = display_events.groupby("number")[
    "resolved_at"
].count()

display_missing = (display_resolution_counts == 0).sum()

display_retained = len(display_incidents)

# Reconcile the remaining exclusions.
# The existing preparation script identifies these as already resolved.
# This calculation assumes no additional exclusion rules were added.
display_already_resolved = (
    display_original_count
    - display_no_valid
    - display_missing
    - display_retained
)

display_delay_minutes = (
    display_incidents["observation_delay_hours"].median() * 60
)

display_message = (
    f"Original incidents: {display_original_count:,}\n\n"
    f"Events skipped for invalid timing: {display_invalid.sum():,}\n\n"
    f"Incidents with no valid event: {display_no_valid:,}\n\n"
    f"Excluded for missing resolution: {display_missing:,}\n\n"
    f"Remaining exclusions — already resolved: "
    f"{display_already_resolved:,}\n\n"
    f"Prepared incidents: {display_retained:,}\n\n"
    f"Median observation delay: {display_delay_minutes:.1f} minutes\n\n"
    f"Saved file:\nincident_level.csv"
)

subprocess.run(
    [
        "osascript",
        "-e",
        """
        on run argv
            tell application "System Events"
                activate
                display dialog (item 1 of argv) ¬
                    with title "COM774 CW1 — Incident preparation" ¬
                    buttons {"Done"} default button "Done"
            end tell
        end run
        """,
        display_message,
    ],
    check=True,
)