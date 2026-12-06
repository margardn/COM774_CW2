import unittest
import tempfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.predict import FEATURES, predict_resolution

ROOT = Path(__file__).resolve().parents[1]


class TestIntegration(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.model = joblib.load(
            ROOT / "models/final_model.joblib"
        )
        cls.data = pd.read_csv(
            ROOT / "data/development/validation.csv"
        ).head(100)[FEATURES]

    def test_batch_prediction(self):
        predictions = predict_resolution(
            self.model, self.data
        )
        self.assertEqual(len(predictions), len(self.data))
        self.assertTrue(np.isfinite(predictions).all())
        self.assertTrue(
            (predictions >= self.data[
                "observation_delay_hours"
            ].to_numpy()).all()
        )

    def test_single_prediction(self):
        single = predict_resolution(
            self.model, self.data.iloc[[0]]
        )
        batch = predict_resolution(
            self.model, self.data
        )
        np.testing.assert_allclose(single[0], batch[0])

    def test_unseen_category(self):
        data = self.data.copy()
        data["category"] = "UNSEEN_CATEGORY"
        predictions = predict_resolution(self.model, data)
        self.assertTrue(np.isfinite(predictions).all())

    def test_save_load_equivalence(self):
        before = predict_resolution(self.model, self.data)

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.joblib"
            joblib.dump(self.model, path)
            restored = joblib.load(path)
            after = predict_resolution(restored, self.data)

        np.testing.assert_allclose(
            before, after, rtol=0, atol=1e-10
        )


if __name__ == "__main__":
    unittest.main()
