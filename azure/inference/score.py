import os
import json
from pathlib import Path

import joblib
import pandas as pd

from predict import predict_resolution

model = None


def init():
    global model

    model_dir = Path(os.environ["AZUREML_MODEL_DIR"])
    model_path = next(model_dir.rglob("final_model.joblib"))

    model = joblib.load(model_path)

    print("Model loaded successfully.")


def run(raw_data):
    payload = json.loads(raw_data)
    data = pd.DataFrame(payload["data"])

    predictions = predict_resolution(model, data)

    return {
        "predicted_resolution_hours": predictions.tolist()
    }
