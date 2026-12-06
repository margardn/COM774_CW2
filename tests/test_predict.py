import unittest
from unittest.mock import Mock

import numpy as np
import pandas as pd

from src.predict import FEATURES, predict_resolution


class TestPrediction(unittest.TestCase):

    def setUp(self):
        self.data = pd.DataFrame([
            {feature: "example" for feature in FEATURES}
        ])
        self.data["observation_delay_hours"] = 2.0

        self.model = Mock()
        self.model.predict.return_value = np.array([10.0])

    def test_valid_prediction(self):
        result = predict_resolution(self.model, self.data)
        np.testing.assert_array_equal(result, [10.0])

    def test_missing_feature(self):
        data = self.data.drop(columns=["category"])
        with self.assertRaises(ValueError):
            predict_resolution(self.model, data)

    def test_negative_delay(self):
        self.data["observation_delay_hours"] = -1.0
        with self.assertRaises(ValueError):
            predict_resolution(self.model, self.data)

    def test_missing_delay(self):
        self.data["observation_delay_hours"] = np.nan
        with self.assertRaises(ValueError):
            predict_resolution(self.model, self.data)

    def test_prediction_below_delay(self):
        self.model.predict.return_value = np.array([1.0])
        result = predict_resolution(self.model, self.data)
        np.testing.assert_array_equal(result, [2.0])

    def test_invalid_model_output(self):
        self.model.predict.return_value = np.array([np.nan])
        with self.assertRaises(ValueError):
            predict_resolution(self.model, self.data)


if __name__ == "__main__":
    unittest.main()
