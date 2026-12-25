import os

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score


class ModelPrediction:
    """This class is used to do model predictions and evaluation."""

    @staticmethod
    def load_model(filepath: str, filename: str) -> object:
        """Load a pre-trained model object from a file."""
        return joblib.load(os.path.join(filepath, filename))

    @staticmethod
    def predict(model_object: object, X_test: pd.DataFrame) -> pd.Series:
        """Make predictions on test data using a loaded pre-trained model."""
        predictions = model_object.predict(X_test)
        return pd.Series(predictions)

    @staticmethod
    def evaluate_predictions(y_test: np.ndarray, y_pred: np.ndarray) -> float:
        """Evaluate predictions and returns model accuracy."""
        predictions = [round(value) for value in y_pred]
        accuracy = accuracy_score(y_test, predictions)
        print("Model Accuracy: %.2f%%" % (accuracy * 100))
        return accuracy
