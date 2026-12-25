import unittest
import io
from contextlib import redirect_stdout

import numpy as np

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
        self.assertIn("Balanced Accuracy: 75.00%", output.getvalue())
        self.assertIn("Female", output.getvalue())
        self.assertIn("Male", output.getvalue())
