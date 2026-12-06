import numpy as np

FEATURES = [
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


def predict_resolution(model, data):
    missing = set(FEATURES) - set(data.columns)

    if missing:
        raise ValueError(
            f"Missing required features: {sorted(missing)}"
        )

    delay = data["observation_delay_hours"].to_numpy(
        dtype=float
    )

    if not np.isfinite(delay).all() or (delay < 0).any():
        raise ValueError("Invalid observation delay")

    predictions = model.predict(data[FEATURES])

    if not np.isfinite(predictions).all():
        raise ValueError("Invalid model predictions")

    return np.maximum(predictions, delay)
