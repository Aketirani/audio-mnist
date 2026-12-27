import os

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report
from xgboost import XGBClassifier

from src.utilities.execution_log import log_value


class ModelPrediction:
    """This class is used to do model predictions and evaluation."""

    @staticmethod
    def load_model(filepath: str, filename: str) -> object:
        """Load a pre-trained model object from a file."""
        model = XGBClassifier()
        model.load_model(os.path.join(filepath, filename))
        return model

    @staticmethod
    def predict(model_object: object, X_test: pd.DataFrame) -> pd.Series:
        """Make predictions on test data using a loaded pre-trained model."""
        threshold = model_object.get_booster().attr("decision_threshold")
        predictions = (model_object.predict_proba(X_test)[:, 1] >= float(threshold or 0.5)).astype(int)
        return pd.Series(predictions, index=X_test.index)

    @staticmethod
    def evaluate_predictions(y_test: np.ndarray, y_pred: np.ndarray) -> float:
        """Evaluate predictions and return model accuracy."""
        accuracy = accuracy_score(y_test, y_pred)
        log_value("Model Accuracy", f"{accuracy:.2%}")
        log_value("Balanced Accuracy", f"{balanced_accuracy_score(y_test, y_pred):.2%}")
        print("\nClassification report:")
        print(classification_report(y_test, y_pred, labels=[0, 1], target_names=["Female", "Male"], zero_division=0))
        return accuracy
