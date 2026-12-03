import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

STAGES = [
    "01_load_and_preview.py",
    "02_inspect_data_quality.py",
    "03_clean_data.py",
    "03b_validate_dates.py",
    "04_prepare_incidents.py",
    "05_select_features.py",
    "06_split_data.py",
    "07_preprocess_data.py",
    "08_final_validation.py",
]

parser = argparse.ArgumentParser()
parser.add_argument(
    "--input",
    type=Path,
    default=ROOT / "data/raw/incident_event_log.csv",
)
parser.add_argument(
    "--output",
    type=Path,
    default=ROOT / "data/pipeline_run",
)
args = parser.parse_args()

source = args.input.resolve()
work = args.output.resolve()

if work.exists():
    raise FileExistsError(
        f"Output directory already exists: {work}. "
        "Choose a new output directory."
    )

work.mkdir(parents=True)
shutil.copy2(source, work / "incident_event_log.csv")

env = os.environ.copy()
env["PIPELINE_DATA_DIR"] = str(work)

start = time.perf_counter()

for index, stage in enumerate(STAGES, 1):
    print(f"\n[{index}/{len(STAGES)}] {stage}", flush=True)
    stage_start = time.perf_counter()

    subprocess.run(
        [
            sys.executable,
            str(ROOT / "src/data_pipeline" / stage),
        ],
        env=env,
        check=True,
    )

    elapsed = time.perf_counter() - stage_start
    print(f"Stage passed in {elapsed:.2f} seconds")

print("\nPIPELINE COMPLETED SUCCESSFULLY")
print(f"Total runtime: {time.perf_counter() - start:.2f} seconds")
print(f"Artifacts: {work}")
