import os
# Import tools for working with tables and file paths.
import pandas as pd
from pathlib import Path

# Load the original CSV from the same folder as this script.
folder = Path(os.environ["PIPELINE_DATA_DIR"]).resolve()
df = pd.read_csv(folder / "incident_event_log.csv")

# Display the dataset size and number of distinct incidents.
print(f"Event records: {df.shape[0]:,}")
print(f"Columns: {df.shape[1]}")
print(f"Unique incidents: {df['number'].nunique():,}")

# Display the first five records.
print("\nFirst five records:")
print(df.head())