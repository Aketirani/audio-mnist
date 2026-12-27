import json
import os

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import balanced_accuracy_score, get_scorer
from sklearn.model_selection import GridSearchCV, ParameterGrid, StratifiedGroupKFold
from xgboost import XGBClassifier

from src.utilities.execution_log import log_progress, log_value


class ModelTraining:
    """This class is used to do hyperparameter tuning and model training."""

    def __init__(self):
        """Initialize the class."""
        self.model = XGBClassifier()

    def set_params_fit(self, model_param: dict):
        """Set model parameters for model training."""
        self.model.set_params(**model_param)

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
    ) -> None:
        """Fit the model on training data."""
        self.model.set_params(eval_metric=["error", "logloss"], early_stopping_rounds=20)
        self.result = self.model.fit(
            X_train,
            y_train,
            eval_set=[(X_train, y_train), (X_val, y_val)],
            verbose=0,
        )
        probabilities = self.model.predict_proba(X_val)[:, 1]
        thresholds = np.linspace(0.1, 0.9, 81)
        threshold = max(
            thresholds,
            key=lambda t: (balanced_accuracy_score(y_val, probabilities >= t), -abs(t - 0.5)),
        )
        self.model.get_booster().set_attr(decision_threshold=str(float(threshold)))

    def save_model_object(self, file_path: str, file_name: str) -> None:
        """Save the object of a model."""
        self.model.save_model(os.path.join(file_path, file_name))

    def save_eval_metrics(self, file_path: str, file_name: str) -> None:
        """Save the eval metrics of a model."""
        with open(os.path.join(file_path, file_name), "w", encoding="utf-8") as f:
            metrics = {
                name: {
                    "logloss": values["logloss"],
                    "accuracy": [1 - error for error in values["error"]],
                }
                for name, values in self.result.evals_result_.items()
            }
            metrics["best_iteration"] = self.model.best_iteration
            metrics["decision_threshold"] = float(self.model.get_booster().attr("decision_threshold"))
            json.dump(metrics, f)

    def set_params_grid(self, grid_params: dict):
        """Set grid search hyperparameters for model tuning."""
        self.grid_params = grid_params

    def grid_search(self, X_train, y_train, groups, seed=42):
        """Tune the fixed features using speaker-disjoint cross-validation."""
        if groups is None:
            raise ValueError("Speaker IDs required for model tuning.")
        cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
        self.model.set_params(random_state=seed)
        candidates = len(ParameterGrid(self.grid_params))
        total = cv.get_n_splits() * candidates
        log_value("Model", "XGBoost")
        log_value("Cross-validation folds", cv.get_n_splits())
        log_value("Parameter combinations", candidates)
        log_value("Total fits", total)
        print()
        score = get_scorer("balanced_accuracy")
        completed = 0

        def score_with_progress(estimator, X, y):
            nonlocal completed
            result = score(estimator, X, y)
            completed += 1
            log_progress(completed, total, 20)
            return result

        grid = GridSearchCV(
            self.model, self.grid_params, cv=cv, scoring=score_with_progress,
            n_jobs=1, verbose=0, error_score="raise"
        )
        self.grid = grid.fit(X_train, y_train, groups=groups)
        print("\nBest hyperparameters:")
        labels = {"max_depth": "Maximum depth", "n_estimators": "Estimators",
                  "scale_pos_weight": "Scale positive weight"}
        for name, value in self.grid.best_params_.items():
            log_value("  " + labels.get(name, name.replace("_", " ").capitalize()), value)
        log_value("CV balanced accuracy", f"{self.grid.best_score_:.2%}")

    def save_best_params(self, file_path: str, file_name: str) -> None:
        """Saves the best parameters of the best score of a model in a yaml file."""
        with open(os.path.join(file_path, file_name), "w", encoding="utf-8") as f:
            yaml.safe_dump(self.grid.best_params_, f, sort_keys=False)

    @staticmethod
    def create_log_df(log_data: dict) -> pd.DataFrame:
        """Create a DataFrame from log data."""
        train_loss = log_data["validation_0"]["logloss"]
        val_loss = log_data["validation_1"]["logloss"]
        train_acc = log_data["validation_0"].get("accuracy")
        val_acc = log_data["validation_1"].get("accuracy")
        if train_acc is None:
            train_acc = [1 - error for error in log_data["validation_0"]["error"]]
            val_acc = [1 - error for error in log_data["validation_1"]["error"]]
        iteration = range(len(train_loss))
        columns = ["iteration", "train_loss", "train_acc", "val_loss", "val_acc"]
        return pd.DataFrame(
            zip(iteration, train_loss, train_acc, val_loss, val_acc),
            columns=columns,
        )
