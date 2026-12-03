import pandas as pd
from pathlib import Path

# Load the original dataset independently.
folder = Path(__file__).resolve().parent
df = pd.read_csv(folder / "incident_event_log.csv")

# Show each column's data type and non-null count.
df.info()

# Check for identical rows across all columns.
print(f"\nExact duplicate rows: {df.duplicated().sum():,}")

# Count recognised missing values and '?' markers.
missing_count = df.isna().sum() + df.eq("?").sum()

# Summarise missing information by column.
quality_summary = pd.DataFrame({
    "Data type": df.dtypes.astype(str),
    "Missing count": missing_count,
    "Missing percentage": (
        missing_count / len(df) * 100
    ).round(2)
})

# Print every column's results, with the most missing first.
print("\nData quality summary:")
print(
    quality_summary.sort_values(
        "Missing count", ascending=False
    ).to_string()
)


# Check category values and their frequencies.
# This helps identify unexpected labels without changing the data.
for column in [
    "incident_state",
    "impact",
    "urgency",
    "priority",
    "contact_type"
]:
    print(f"\n--- {column} ---")
    print(df[column].value_counts(dropna=False).to_string())

    # Inspect records containing the unexplained incident state.
unusual_states = df[df["incident_state"] == "-100"]

print("\n--- Records with incident_state -100 ---")
print(
    unusual_states[
        ["number", "incident_state", "opened_at",
         "sys_updated_at", "sys_mod_count"]
    ].to_string(index=False)
)

print(
    "\nDistinct incidents affected:",
    unusual_states["number"].nunique()
)











# Display key results in a native Mac dialog.
# No files are saved and df is not changed.
import subprocess

display_missing = df.isna().sum() + df.eq("?").sum()

display_unusual = df[
    df["incident_state"].astype(str).str.strip() == "-100"
]

display_message = (
    f"Event records: {len(df):,}\n\n"
    f"Columns: {df.shape[1]}\n\n"
    f"Exact duplicate rows: {df.duplicated().sum():,}\n\n"
    f"Missing caused_by values: "
    f"{display_missing['caused_by'] / len(df) * 100:.2f}%\n\n"
    f"Unexplained -100 states: {len(display_unusual)} events "
    f"across {display_unusual['number'].nunique()} incidents"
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
                    with title "COM774 CW1 — Inspection results" ¬
                    buttons {"Done"} default button "Done"
            end tell
        end run
        """,
        display_message,
    ],
    check=True,
)