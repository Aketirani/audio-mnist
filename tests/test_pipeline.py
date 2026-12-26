import tempfile
import unittest

import numpy as np
import pandas as pd

from src.data.data_splitting import DataSplitting
from src.models.model_training import FeatureSelector, ModelTraining
from src.models.model_prediction import ModelPrediction


class TestPipeline(unittest.TestCase):
    """Exercise the learning pipeline without the audio dataset."""

    def test_pipeline(self):
        rng = np.random.default_rng(42)
        speakers = np.repeat(np.arange(60), 4)
        labels = (speakers % 2).astype(int)
        df = pd.DataFrame({
            "speaker_id": speakers,
            "gender": labels,
            "signal": labels + rng.normal(0, 0.05, len(labels)),
            "noise": rng.normal(size=len(labels)),
            "constant": 1,
        })
        ds = DataSplitting()
        train, val, test = ds.split(df, "gender", 0.1, 0.1)
        X, y, Xv, yv, Xt, yt = ds.prepare_data(train, val, test, "gender")
        mt = ModelTraining()
        mt.set_params_fit({"n_jobs": 1, "random_state": 42})
        mt.set_params_grid({"n_estimators": [3, 5], "max_depth": [2]})
        selector = FeatureSelector(
            feature_count=1,
            ranking_params={"n_estimators": 10, "max_depth": 2, "n_jobs": 1, "random_state": 42},
        )
        mt.grid_search(X, y, Xv, yv, groups=train.speaker_id, selector=selector)
        self.assertEqual(mt.grid.cv.n_splits, 5)
        for fit, holdout in mt.grid.cv.split(X, y, train.speaker_id):
            self.assertFalse(set(train.speaker_id.iloc[fit]) & set(train.speaker_id.iloc[holdout]))
        selector.fit(X, y)
        self.assertEqual(selector.columns_, ["signal"])
        self.assertEqual(
            mt.grid.best_estimator_.named_steps["features"].columns_, selector.columns_
        )
        X, Xv, Xt = map(selector.transform, (X, Xv, Xt))
        mt.set_params_fit(mt.grid.best_params_)
        mt.fit(X, y, Xv, yv)
        mt.model.get_booster().set_attr(audio_split="synthetic")
        with tempfile.TemporaryDirectory() as folder:
            mt.save_model_object(folder, "model.json")
            model = ModelPrediction.load_model(folder, "model.json")
            self.assertEqual(model.get_booster().attr("audio_split"), "synthetic")
            threshold = float(model.get_booster().attr("decision_threshold"))
            self.assertTrue(0.1 <= threshold <= 0.9)
            predictions = ModelPrediction.predict(model, Xt)
            np.testing.assert_array_equal(predictions, model.predict_proba(Xt)[:, 1] >= threshold)
            self.assertEqual(len(predictions), len(yt))
            self.assertTrue(set(predictions).issubset({0, 1}))
            self.assertGreaterEqual(ModelPrediction.evaluate_predictions(yt, predictions), 0.9)

    def test_feature_selection_ignores_holdout(self):
        train = pd.DataFrame({"a": [0, 1, 2, 3], "b": [0, 1, 2, 3], "c": [0, 0, 1, 0]})
        holdout = pd.DataFrame({"a": [0, 1], "b": [1, 0], "c": [1, 1]})
        selector = FeatureSelector().fit(train)
        self.assertEqual(selector.columns_, ["a", "c"])
        self.assertEqual(selector.transform(holdout).columns.tolist(), ["a", "c"])

    def test_voice_features(self):
        from src.data.data_preparation import DataPreparation

        preparation = DataPreparation()
        time = np.arange(8000) / 8000
        features = preparation.feature_creation_voice(np.sin(2 * np.pi * 180 * time))
        self.assertEqual(len(features), 30)
        self.assertTrue(np.isfinite(list(features.values())).all())
        self.assertAlmostEqual(features["pitch_median"], 180, delta=5)
        silent = preparation.feature_creation_voice(np.zeros(8000))
        self.assertEqual(silent["pitch_median"], 0)
        self.assertTrue(np.isfinite(list(silent.values())).all())
