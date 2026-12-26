import json
import os
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import yaml
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.data.feature_engineering import FeatureEngineering, rank_features, select_columns


class FeatureSelector(BaseEstimator, TransformerMixin):
    """Learn feature selection independently in each training fold."""

    def __init__(self, threshold=0.95, feature_count=None, ranking_params=None):
        self.threshold = threshold
        self.feature_count = feature_count
        self.ranking_params = ranking_params

    def fit(self, X, y=None):
        selected = FeatureEngineering.remove_constant_columns(X, [])
        selected = FeatureEngineering.remove_correlated_columns(
            selected, self.threshold, []
        )
        self.columns_ = selected.columns.tolist()
        if self.feature_count is not None:
            if self.feature_count < 1:
                raise ValueError("Feature count must be positive.")
            if len(self.columns_) > self.feature_count:
                model = XGBClassifier(**(self.ranking_params or {})).fit(selected, y)
                ranking = rank_features(model, self.columns_)
                self.columns_ = select_columns(self.columns_, ranking, self.feature_count)
        return self

    def transform(self, X):
        return X[self.columns_]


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

    def grid_search(
        self, X_train, y_train, X_val, y_val, groups=None, seed=42,
        threshold=0.95, selector=None,
    ):
        """Tune on training data only, keeping speakers together in cross-validation."""
        cv = (
            StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
            if groups is not None
            else 3
        )
        self.model.set_params(random_state=seed)
        selector = selector if selector is not None else FeatureSelector(threshold)
        params = {"model__" + key: value for key, value in self.grid_params.items()}
        # Cache each fold's selected features rather than fitting the ranking
        # model again for every combination in the tuning grid.
        with TemporaryDirectory() as cache:
            pipeline = Pipeline(
                [("features", selector), ("model", self.model)], memory=cache
            )
            grid = GridSearchCV(
                pipeline, params, cv=cv, scoring="balanced_accuracy",
                n_jobs=1, verbose=2, error_score="raise"
            )
            self.grid = grid.fit(X_train, y_train, groups=groups)
        self.grid.best_params_ = {
            key.removeprefix("model__"): value
            for key, value in self.grid.best_params_.items()
        }

    def save_best_params(self, file_path: str, file_name: str) -> None:
        """Saves the best parameters of the best score of a model in a yaml file."""
        with open(os.path.join(file_path, file_name), "w", encoding="utf-8") as f:
            yaml.safe_dump(self.grid.best_params_, f, sort_keys=False)

    def feature_importance(self) -> np.ndarray:
        """Calculates the feature importance of the model."""
        return self.model.feature_importances_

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
