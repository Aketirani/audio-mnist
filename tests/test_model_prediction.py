import unittest
import io
from contextlib import redirect_stdout
from unittest.mock import Mock

import numpy as np
import pandas as pd

from src.models.model_prediction import ModelPrediction


class TestModelPrediction(unittest.TestCase):
    """
    Test class for the ModelPrediction class
    """

    def setUp(self):
        """
        Set up the class with test fixtures.

        :param y_test: np.array, array for true labels
        :param y_pred: np.array, array for predicted labels
        """
        self.model_predict = ModelPrediction()
        self.y_test = np.array([0, 1, 1])
        self.y_pred = np.array([0, 1, 0])

    def test_evaluate_predictions(self):
        with redirect_stdout(io.StringIO()) as output:
            accuracy = self.model_predict.evaluate_predictions(self.y_test, self.y_pred)
        self.assertAlmostEqual(accuracy, 2 / 3)
        self.assertIn("Balanced Accuracy       : 75.00%", output.getvalue())
        self.assertIn("Female", output.getvalue())
        self.assertIn("Male", output.getvalue())

    def test_predict_preserves_recording_index(self):
        model = Mock()
        model.get_booster.return_value.attr.return_value = "0.17"
        model.predict_proba.return_value = np.array([[0.90, 0.10], [0.80, 0.20]])
        features = pd.DataFrame({"pitch_median": [180, 120]}, index=[3, 10])
        predicted = self.model_predict.predict(model, features)
        pd.testing.assert_series_equal(predicted, pd.Series([0, 1], index=[3, 10]))
