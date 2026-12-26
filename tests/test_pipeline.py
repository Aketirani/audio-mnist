import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.data_splitting import DataSplitting
from src.models.model_training import ModelTraining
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
        })
        ds = DataSplitting()
        train, val, test = ds.split(df, "gender", 0.1, 0.1)
        X, y, Xv, yv, Xt, yt = ds.prepare_data(train, val, test, "gender")
        mt = ModelTraining()
        mt.set_params_fit({"n_jobs": 1, "random_state": 42})
        mt.set_params_grid({"n_estimators": [3, 5], "max_depth": [2]})
        mt.grid_search(X, y, Xv, yv, groups=train.speaker_id)
        self.assertEqual(mt.grid.cv.n_splits, 5)
        for fit, holdout in mt.grid.cv.split(X, y, train.speaker_id):
            self.assertFalse(set(train.speaker_id.iloc[fit]) & set(train.speaker_id.iloc[holdout]))
        self.assertEqual(X.columns.tolist(), ["signal", "noise"])
        self.assertEqual(mt.grid.best_estimator_.feature_names_in_.tolist(), X.columns.tolist())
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

    def test_prepared_schema_rejects_old_features(self):
        from src.audio_mnist import AudioMNIST
        from src.data.data_preparation import DataPreparation

        app = AudioMNIST()
        df = pd.DataFrame([{name: 0.2 for name in DataPreparation.feature_columns}])
        df["speaker_id"] = 1
        df["gender"] = "female"
        with tempfile.TemporaryDirectory() as folder:
            app.SU.set_data_path = lambda: folder
            path = Path(folder) / app.config_file["data"]["prepared"]
            df.assign(removed_feature=0).to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, "Run Data Preparation first"):
                app._read_prepared()
            df.to_csv(path, index=False)
            prepared = app._read_prepared()
            self.assertEqual(prepared.shape, (1, 17))
            self.assertEqual(prepared["gender"].tolist(), [0])

    def test_voice_features(self):
        from src.data.data_preparation import DataPreparation

        preparation = DataPreparation()
        time = np.arange(8000) / 8000
        features = preparation.feature_creation_voice(np.sin(2 * np.pi * 180 * time))
        self.assertEqual(tuple(features), DataPreparation.feature_columns[5:])
        self.assertEqual(len(features), 10)
        self.assertTrue(np.isfinite(list(features.values())).all())
        self.assertAlmostEqual(features["pitch_median"], 180, delta=5)
        silent = preparation.feature_creation_voice(np.zeros(8000))
        self.assertEqual(silent["pitch_median"], 0)
        self.assertTrue(np.isfinite(list(silent.values())).all())
