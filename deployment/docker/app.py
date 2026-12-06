import joblib
import pandas as pd

from flask import Flask, request, jsonify
from predict import predict_resolution

app = Flask(__name__)
model = joblib.load("final_model.joblib")


@app.get("/health")
def health():
    return jsonify({
        "status": "healthy",
        "model_version": "1"
    })


@app.post("/predict")
def predict():
    try:
        payload = request.get_json()
        data = pd.DataFrame(payload["data"])
        predictions = predict_resolution(model, data)

        return jsonify({
            "predicted_resolution_hours": predictions.tolist()
        })

    except (ValueError, KeyError, TypeError) as exc:
        return jsonify({"error": str(exc)}), 400
