from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

OUT = Path("reports/figures")
OUT.mkdir(parents=True, exist_ok=True)

# Graph 1: Data drift
drift = pd.read_csv("reports/monitoring_drift.csv")
drift = drift.sort_values("drift_score")

fig, ax = plt.subplots(figsize=(10, 5.5))

colours = [
    "#D97706" if status == "DRIFT" else "#2563EB"
    for status in drift["status"]
]

bars = ax.barh(
    drift["feature"],
    drift["drift_score"],
    color=colours
)

ax.axvline(
    drift["threshold"].iloc[0],
    color="#DC2626",
    linestyle="--",
    label="Drift threshold (0.10)"
)

ax.bar_label(bars, fmt="%.3f", padding=4)
ax.set_xlim(0, 0.21)
ax.set_xlabel("Drift score (TVD / KS statistic)")
ax.set_title("Data Drift: Six of Nine Predictors Flagged")
ax.legend(loc="lower right")
fig.tight_layout()
fig.savefig(OUT / "01_data_drift.png", dpi=300)
plt.close(fig)

# Graph 2: Retraining performance
metrics = pd.read_csv("reports/retraining_metrics.csv")

fig, ax = plt.subplots(figsize=(9, 5))

bars = ax.bar(
    metrics["model"],
    metrics["MAE_hours"],
    color=["#94A3B8", "#2563EB", "#16A34A"]
)

ax.bar_label(bars, fmt="%.2f", padding=5)
ax.set_ylim(0, metrics["MAE_hours"].max() * 1.2)
ax.set_ylabel("Mean Absolute Error (hours)")
ax.set_title("Model Comparison After Retraining")
ax.text(
    0.5, -0.15,
    "Same 2,290 historical evaluation incidents",
    transform=ax.transAxes,
    ha="center"
)

fig.tight_layout()
fig.savefig(OUT / "02_retraining_performance.png", dpi=300)
plt.close(fig)

# Graph 3: Chronological replay allocation
decision = pd.read_csv("reports/retraining_decision.csv").iloc[0]

total = len(pd.read_csv("data/prepared/test_data.csv"))
labelled = int(decision["new_labelled_incidents"])
evaluation = int(decision["evaluation_incidents"])
unresolved = total - labelled - evaluation

fig, ax = plt.subplots(figsize=(9, 6))

ax.pie(
    [labelled, unresolved, evaluation],
    labels=[
        f"Available for retraining\n{labelled:,}",
        f"Unresolved at checkpoint\n{unresolved:,}",
        f"Later evaluation\n{evaluation:,}"
    ],
    colors=["#16A34A", "#D97706", "#2563EB"],
    autopct="%1.1f%%",
    startangle=90
)

ax.set_title(f"Historical Replay Allocation: {total:,} Incidents")
fig.tight_layout()
fig.savefig(OUT / "03_chronological_replay.png", dpi=300)
plt.close(fig)

for path in sorted(OUT.glob("*.png")):
    print("Graph saved:", path)

print("PASS: Presentation graphs generated")
