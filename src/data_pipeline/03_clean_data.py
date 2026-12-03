import pandas as pd
from pathlib import Path

# Locate input and output files beside this script.
folder = Path(__file__).resolve().parent
input_file = folder / "incident_event_log.csv"
output_file = folder / "incident_event_log_cleaned.csv"

# Load the original dataset.
df = pd.read_csv(input_file)
original_rows = len(df)

# Recognise '?' as missing information.
question_marks = int(df.eq("?").sum().sum())
df = df.replace("?", float("nan"))

print(f"Question-mark markers converted to missing: {question_marks:,}")

# Label the unexplained incident state without guessing its meaning.
unknown_states = df["incident_state"].eq("-100").sum()
df.loc[df["incident_state"].eq("-100"), "incident_state"] = "Unknown"

print(f"Incident states labelled Unknown: {unknown_states:,}")

# Convert timestamps using the source's day/month/year format.
date_columns = [
    "opened_at",
    "sys_created_at",
    "sys_updated_at",
    "resolved_at",
    "closed_at"
]

print("\nTimestamp conversion results:")

for column in date_columns:
    # Retain original values temporarily to identify parsing failures.
    original_values = df[column].copy()

    df[column] = pd.to_datetime(
        original_values,
        format="%d/%m/%Y %H:%M",
        errors="coerce"
    )

    # Count non-missing source values that could not be parsed.
    failed = original_values.notna() & df[column].isna()

    print(
        f"{column}: "
        f"{df[column].notna().sum():,} valid timestamps; "
        f"{failed.sum():,} parsing failures"
    )

    if failed.any():
        print("Unparsed examples:")
        print(original_values[failed].head().to_string(index=False))

# Save a separate cleaned file with a consistent date format.
# Missing values are written as empty fields.
df.to_csv(
    output_file,
    index=False,
    date_format="%Y-%m-%d %H:%M:%S",
    na_rep=""
)

print(f"\nOriginal rows: {original_rows:,}")
print(f"Output rows: {len(df):,}")
print("No rows or columns have been removed.")
print(f"\nCleaned file saved to:\n{output_file}")












# Display cleaning results in a native Mac dialog.
import subprocess
from pathlib import Path

display_folder = Path(__file__).resolve().parent

display_raw = pd.read_csv(
    display_folder / "incident_event_log.csv",
    low_memory=False
)

display_clean = pd.read_csv(
    display_folder / "incident_event_log_cleaned.csv",
    low_memory=False
)

# Check which question-mark cells became missing.
display_markers = (
    display_raw.eq("?") & display_clean.isna()
).sum().sum()

# Check which unexplained states became Unknown.
display_unknown = (
    display_raw["incident_state"].astype(str).eq("-100")
    & display_clean["incident_state"].eq("Unknown")
).sum()

# Independently check parsing of the original recorded dates.
display_failures = 0

for display_column in [
    "opened_at",
    "sys_created_at",
    "sys_updated_at",
    "resolved_at",
    "closed_at",
]:
    display_values = display_raw[display_column].replace(
        "?", float("nan")
    )

    display_parsed = pd.to_datetime(
        display_values,
        format="%d/%m/%Y %H:%M",
        errors="coerce"
    )

    display_failures += (
        display_values.notna() & display_parsed.isna()
    ).sum()

display_message = (
    f"Question-mark markers converted: {display_markers:,}\n\n"
    f"Incident states labelled Unknown: {display_unknown:,}\n\n"
    f"Timestamp parsing failures: {display_failures:,}\n\n"
    f"Original rows: {len(display_raw):,}\n\n"
    f"Cleaned rows: {len(display_clean):,}\n\n"
    f"Saved file:\nincident_event_log_cleaned.csv"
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
                    with title "COM774 CW1 — Cleaning results" ¬
                    buttons {"Done"} default button "Done"
            end tell
        end run
        """,
        display_message,
    ],
    check=True,
)