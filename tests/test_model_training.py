import os
import tempfile
import unittest

import pandas as pd

from src.models.model_training import ModelTraining
from src.models.model_prediction import ModelPrediction
from src.utilities.setup import Setup


class TestModelTraining(unittest.TestCase):
    """
    Test class for the ModelTraining class
    """

    def setUp(self):
        """
        Set up the class with test fixtures.

        :param setup: class, create an instance of the Setup class
        :param model_train: class, an instance of the ModelTraining class
        :param model_param_fit: dict, dictionary containing the parameters for the model
        :param model_param_grid: dict, dictionary containing the hyperparameters for the model
        :param log_data: dict, dictionary containing log data for the model
        :param expected_df: pd.DataFrame, expected result dataframe
        :param model_name: str, model object name
        """
        self.setup = Setup(cfg_file="config.yaml")
        self.model_train = ModelTraining()
        self.model_param_fit = {
            "learning_rate": 0.1,
            "max_depth": 3,
            "n_estimators": 100,
            "objective": "binary:logistic",
            "tree_method": "hist",
        }
        self.model_param_grid = {
            "learning_rate": [0.1, 0.2],
            "max_depth": [3, 5],
            "n_estimators": [100, 200],
            "objective": "binary:logistic",
            "tree_method": "hist",
        }
        self.log_data = {
            "validation_0": {"logloss": [0.5, 0.4, 0.3], "accuracy": [0.3, 0.4, 0.5]},
            "validation_1": {"logloss": [0.4, 0.3, 0.2], "accuracy": [0.2, 0.3, 0.4]},
        }
        self.expected_df = pd.DataFrame(
            {
                "iteration": [0, 1, 2],
                "train_loss": [0.5, 0.4, 0.3],
                "train_acc": [0.3, 0.4, 0.5],
                "val_loss": [0.4, 0.3, 0.2],
                "val_acc": [0.2, 0.3, 0.4],
            }
        )
        self.model_name = "test_model.json"

    def test_set_params_fit(self):
        self.model_train.set_params_fit(self.model_param_fit)
        self.assertEqual(
            self.model_train.model.learning_rate, self.model_param_fit["learning_rate"]
        )
        self.assertEqual(
            self.model_train.model.max_depth, self.model_param_fit["max_depth"]
        )
        self.assertEqual(
            self.model_train.model.n_estimators, self.model_param_fit["n_estimators"]
        )
        self.assertEqual(
            self.model_train.model.objective, self.model_param_fit["objective"]
        )
        self.assertEqual(
            self.model_train.model.tree_method, self.model_param_fit["tree_method"]
        )

    def test_set_params_grid(self):
        self.model_train.set_params_grid(self.model_param_grid)
        self.assertEqual(self.model_train.grid_params, self.model_param_grid)

    def test_save_model_object(self):
        X = pd.DataFrame({"feature": [0, 1, 2, 3, 4, 5]})
        y = pd.Series([0, 0, 0, 1, 1, 1])
        self.model_train.set_params_fit({"n_estimators": 2, "n_jobs": 1})
        self.model_train.fit(X, y, X, y)
        self.model_train.model.get_booster().set_attr(audio_split="test")
        with tempfile.TemporaryDirectory() as folder:
            self.model_train.save_model_object(folder, self.model_name)
            self.assertTrue(os.path.exists(os.path.join(folder, self.model_name)))
            loaded = ModelPrediction.load_model(folder, self.model_name)
            self.assertEqual(loaded.get_booster().attr("audio_split"), "test")
            self.assertEqual(loaded.predict(X).tolist(), self.model_train.model.predict(X).tolist())

    def test_create_log_df(self):
        result_df = self.model_train.create_log_df(self.log_data)
        pd.testing.assert_frame_equal(result_df, self.expected_df)

    def test_grid_search_requires_speaker_ids(self):
        with self.assertRaisesRegex(ValueError, "Speaker IDs required"):
            self.model_train.grid_search(pd.DataFrame({"feature": [0, 1]}), pd.Series([0, 1]), groups=None)

    def test_grid_progress_preserves_scores(self):
        import io
        from contextlib import redirect_stdout
        from sklearn.model_selection import GridSearchCV
        from sklearn.tree import DecisionTreeClassifier

        X = pd.DataFrame({"feature": list(range(60))})
        y = pd.Series([i % 2 for i in range(60)])
        groups = pd.Series(range(60))
        self.model_train.model = DecisionTreeClassifier()
        params = {"max_depth": list(range(1, 7)), "min_samples_leaf": list(range(1, 7))}
        self.model_train.set_params_grid(params)
        with redirect_stdout(io.StringIO()) as output:
            self.model_train.grid_search(X, y, groups)
        actual = self.model_train.grid
        baseline = GridSearchCV(
            DecisionTreeClassifier(random_state=42), params, cv=actual.cv,
            scoring="balanced_accuracy", n_jobs=1, error_score="raise",
        ).fit(X, y, groups=groups)
        self.assertEqual(actual.best_params_, baseline.best_params_)
        self.assertEqual(actual.best_score_, baseline.best_score_)
        self.assertEqual(actual.cv_results_["mean_test_score"].tolist(),
                         baseline.cv_results_["mean_test_score"].tolist())
        lines = [line for line in output.getvalue().splitlines() if line.startswith("Progress:")]
        self.assertEqual(len(lines), 5)
        self.assertEqual(lines, [f"Progress: {percent:>3}% ({percent * 180 // 100}/180)"
                                 for percent in range(20, 101, 20)])
