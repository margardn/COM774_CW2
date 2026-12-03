import pandas as pd
from pathlib import Path

# Load the intermediate cleaned dataset.
folder = Path(__file__).resolve().parent
input_file = folder / "incident_event_log_cleaned.csv"

# Treat identifier columns as text rather than numeric values.
df = pd.read_csv(
    input_file,
    dtype={"cmdb_ci": "string", "caused_by": "string"}
)

date_columns = [
    "opened_at",
    "sys_created_at",
    "sys_updated_at",
    "resolved_at",
    "closed_at"
]

# Restore datetime types because CSV does not preserve them.
# Raise an error if any non-missing timestamp cannot be parsed.
for column in date_columns:
    df[column] = pd.to_datetime(
        df[column],
        format="%Y-%m-%d %H:%M:%S",
        errors="raise"
    )

print("--- Timestamp order checks ---")

checks = [
    ("Resolution before opening", "resolved_at", "opened_at"),
    ("Closure before opening", "closed_at", "opened_at"),
    ("Update before opening", "sys_updated_at", "opened_at"),
    ("Closure before resolution", "closed_at", "resolved_at")
]

for label, earlier_column, later_column in checks:
    # Compare only rows where both timestamps are present.
    available = (
        df[earlier_column].notna()
        & df[later_column].notna()
    )

    flagged = (
        available
        & (df[earlier_column] < df[later_column])
    )

    print(
        f"\n{label}: "
        f"{flagged.sum():,} event rows; "
        f"{df.loc[flagged, 'number'].nunique():,} incidents"
    )

    if flagged.any():
        print(
            df.loc[
                flagged,
                ["number", earlier_column, later_column]
            ].head().to_string(index=False)
        )

print("\n--- Timestamp consistency within incidents ---")

for column in ["opened_at", "resolved_at", "closed_at"]:
    # Count different known timestamps within each incident.
    # Missing values are excluded from this count.
    distinct_values = df.groupby("number")[column].nunique()

    conflicting = distinct_values[distinct_values > 1]

    print(
        f"{column}: {len(conflicting):,} incidents "
        "with multiple distinct timestamps"
    )

# Identify incidents with no known resolution timestamp
# anywhere in their recorded history.
has_resolution = (
    df["resolved_at"].notna()
    .groupby(df["number"])
    .any()
)

print(
    "\nIncidents with no recorded resolution timestamp:",
    f"{(~has_resolution).sum():,}"
)

print("\nValidation only. No files changed.")










# Display date-validation results in a native Mac dialog.
import subprocess
from pathlib import Path

display_data = pd.read_csv(
    Path(__file__).resolve().parent / "incident_event_log_cleaned.csv",
    low_memory=False
)

display_date_columns = [
    "opened_at",
    "sys_updated_at",
    "resolved_at",
    "closed_at",
]

for display_column in display_date_columns:
    display_data[display_column] = pd.to_datetime(
        display_data[display_column],
        format="%Y-%m-%d %H:%M:%S",
        errors="raise"
    )

# Count updates recorded before opening.
display_early = (
    display_data["sys_updated_at"] < display_data["opened_at"]
)

display_early_rows = display_early.sum()
display_early_incidents = display_data.loc[
    display_early, "number"
].nunique()

# Count incidents with conflicting known timestamps.
display_conflicts = {}

for display_column in ["opened_at", "resolved_at", "closed_at"]:
    display_distinct = display_data.groupby("number")[
        display_column
    ].nunique()

    display_conflicts[display_column] = (
        display_distinct > 1
    ).sum()

# Count incidents with no resolution date anywhere in their history.
display_resolution_counts = display_data.groupby("number")[
    "resolved_at"
].count()

display_missing_resolution = (
    display_resolution_counts == 0
).sum()

display_message = (
    f"Updates before opening:\n"
    f"{display_early_rows:,} rows across "
    f"{display_early_incidents:,} incidents\n\n"
    f"Incidents with conflicting timestamps:\n"
    f"Opening: {display_conflicts['opened_at']:,}\n"
    f"Resolution: {display_conflicts['resolved_at']:,}\n"
    f"Closure: {display_conflicts['closed_at']:,}\n\n"
    f"Incidents with no resolution date:\n"
    f"{display_missing_resolution:,}\n\n"
    f"Validation only — no files changed."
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
                    with title "COM774 CW1 — Date validation" ¬
                    buttons {"Done"} default button "Done"
            end tell
        end run
        """,
        display_message,
    ],
    check=True,
)