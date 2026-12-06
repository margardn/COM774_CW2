import os
import json
import random
import math
from pathlib import Path

from locust import HttpUser, task, between

ROOT = Path(__file__).resolve().parent.parent

with open(ROOT / "azure/sample_request.json") as f:
    INCIDENTS = json.load(f)["data"]

TARGET = os.getenv("LOAD_TARGET", "docker")
ENDPOINT = "/score" if TARGET == "azure" else "/predict"


class IncidentPredictionUser(HttpUser):

    wait_time = between(0.5, 1.5)

    def on_start(self):
        self.headers = {"Content-Type": "application/json"}

        if TARGET == "azure":
            self.headers["Authorization"] = (
                "Bearer " + os.environ["AZURE_ENDPOINT_KEY"]
            )

    @task
    def predict_incident(self):
        payload = {"data": [random.choice(INCIDENTS)]}

        with self.client.post(
            ENDPOINT,
            json=payload,
            headers=self.headers,
            name="Incident prediction",
            catch_response=True,
            timeout=10
        ) as response:

            if response.status_code != 200:
                response.failure(
                    f"HTTP {response.status_code}"
                )
                return

            try:
                result = response.json()

                if isinstance(result, str):
                    result = json.loads(result)

                predictions = result["predicted_resolution_hours"]

                if (
                    len(predictions) != 1
                    or not math.isfinite(predictions[0])
                    or predictions[0] < 0
                ):
                    response.failure("Invalid prediction")
                else:
                    response.success()

            except (ValueError, KeyError, TypeError):
                response.failure("Invalid response")
