import argparse
import glob
import hashlib
import os

import numpy as np
import pandas as pd

from src.data.data_preparation import DataPreparation
from src.data.data_splitting import DataSplitting
from src.utilities.data_visualization import DataVisualization
from src.data.feature_engineering import FeatureEngineering
from src.models.model_prediction import ModelPrediction
from src.models.model_training import FeatureSelector, ModelTraining
from src.utilities.postgres import PostgresManager
from src.utilities.setup import Setup


class AudioMNIST:
    """This class is used to run the main pipeline."""

    def __init__(self, cfg_file="config.yaml", pgs_file="postgres.yaml"):
        self.SU = Setup(cfg_file)
        self.PM = PostgresManager(pgs_file)
        self.config_file = self.SU.read_config()
        self.DP = DataPreparation()
        self.DV = DataVisualization(self.SU.set_plot_path())
        self.FE = FeatureEngineering()
        self.DS = DataSplitting()
        self.MT = ModelTraining()
        self.MP = ModelPrediction()
        self.seed = self.config_file.get("seed", 42)

    def _split(self, df):
        return self.DS.split(
            df,
            self.config_file["target"],
            self.config_file["split"]["val"],
            self.config_file["split"]["test"],
            self.seed,
        )

    def _model_params(self):
        params = self.SU.read_file(
            self.SU.set_model_path(), self.config_file["param"]["model_param"]
        )
        return {**params, "random_state": self.seed}

    def _feature_selector(self):
        return FeatureSelector(
            self.config_file["threshold"]["corr"],
            self.config_file.get("feature_count"),
            self._model_params(),
        )

    def _selected_columns(self, train):
        target = self.config_file["target"]
        features = train.drop(columns=[target, "speaker_id"])
        selector = self._feature_selector().fit(features, train[target])
        return selector.columns_ + ["speaker_id", target]

    def DataPrepare(self):
        print("Data Preparation...")
        meta_data = self.SU.read_file(
            self.SU.set_audio_path(), self.config_file["meta"]
        )
        rows = []
        np.random.seed(self.seed)
        folders = sorted(glob.glob(os.path.join(self.SU.set_audio_path(), "*/")))
        for i, folder in enumerate(folders, 1):
            audio_files = sorted(glob.glob(os.path.join(folder, "*.wav")))
            for file in audio_files:
                dig, vp, rep = self.SU.extract_file_info(file)
                fs, audio_data = self.DP.read_audio(file)
                audio_data = self.DP.resample_data(fs, audio_data)
                voice_features = self.DP.feature_creation_voice(audio_data)
                audio_data = self.DP.zero_pad(audio_data)
                fft_data = self.DP.fft_data(audio_data)
                features = self.DP.feature_creation_frequency_domain(
                    fft_data, self.DP.target_sr
                )
                features.update(self.DP.feature_creation_time_domain(audio_data))
                features.update(voice_features)
                features["speaker_id"] = int(vp)
                features[self.config_file["target"]] = meta_data[vp][
                    self.config_file["target"]
                ]
                rows.append(features)

                self.DV.plot_audio(
                    self.DP.target_sr,
                    audio_data,
                    self.config_file["plot"]["audio"].format(dig, vp, rep),
                    0,
                )
                self.DV.plot_stft(
                    self.DP.target_sr,
                    audio_data,
                    self.config_file["plot"]["stft"].format(dig, vp, rep),
                    0,
                )
                self.DV.play_audio(file, 0)
            self.SU.loop_progress(i, len(folders))

        if not rows:
            raise ValueError("No audio recordings found.")
        df = pd.DataFrame(rows)
        df.to_csv(
            os.path.join(self.SU.set_data_path(), self.config_file["data"]["prepared"]),
            index=False,
        )
        gender_count = df[self.config_file["target"]].value_counts()
        print(f"Female audio recordings: {gender_count.get('female', 0)}")
        print(f"Male audio recordings: {gender_count.get('male', 0)}")
        print(f"Prepared dataset, columns: {df.shape[1]} and rows: {df.shape[0]}")

    def FeatureEngineer(self):
        print("Feature Engineering...")
        df = pd.read_csv(
            os.path.join(self.SU.set_data_path(), self.config_file["data"]["prepared"])
        )
        target = self.config_file["target"]
        df = self.FE.categorize_column_values(df, target)
        train, _, _ = self._split(df)
        columns = self._selected_columns(train)
        df = df[columns]
        descriptive = df.drop(columns=["speaker_id"])
        corr_matrix = self.FE.pearson_correlation(
            train[columns], [target, "speaker_id"]
        )
        print(f"Selected acoustic features: {len(columns) - 2}")
        df.to_csv(
            os.path.join(
                self.SU.set_data_path(), self.config_file["data"]["engineered"]
            ),
            index=False,
        )

        # Descriptive plots exclude speaker identifiers.
        self.DV.plot_column_dist(
            descriptive, self.config_file["plot"]["col_dist"], target
        )
        self.DV.plot_column_box(
            descriptive, self.config_file["plot"]["col_box"], target
        )
        self.DV.plot_corr_matrix(corr_matrix, self.config_file["plot"]["corr_matrix"])

    def DataSplit(self):
        print("Data Splitting...")
        df = pd.read_csv(
            os.path.join(
                self.SU.set_data_path(), self.config_file["data"]["engineered"]
            )
        )
        raw = pd.read_csv(os.path.join(self.SU.set_data_path(), self.config_file["data"]["prepared"]))
        target = self.config_file["target"]
        raw = self.FE.categorize_column_values(raw, target)
        train, _, _ = self._split(raw)
        expected = raw[self._selected_columns(train)]
        if not df.equals(expected):
            # CSV round trips can introduce tiny floating-point differences.
            try:
                pd.testing.assert_frame_equal(df, expected, check_exact=False)
            except AssertionError as error:
                raise ValueError("Feature selection is stale. Run Feature Engineering first.") from error
        self.train_df, self.val_df, self.test_df = self._split(df)
        self.split_signature = hashlib.sha256(
            pd.util.hash_pandas_object(df, index=True).values.tobytes()
            + repr((self.seed, self.config_file["split"])).encode()
        ).hexdigest()
        groups = [set(part["speaker_id"]) for part in (self.train_df, self.val_df, self.test_df)]
        if any(groups[i] & groups[j] for i in range(3) for j in range(i)):
            raise ValueError("Speaker overlap between dataset splits.")
        for name, part in zip(
            ("Training", "Validation", "Test"),
            (self.train_df, self.val_df, self.test_df),
        ):
            print(f"{name} set, columns: {part.shape[1]} and rows: {part.shape[0]}, speakers: {part.speaker_id.nunique()}")
        (
            self.X_train,
            self.y_train,
            self.X_val,
            self.y_val,
            self.X_test,
            self.y_test,
        ) = self.DS.prepare_data(
            self.train_df, self.val_df, self.test_df, self.config_file["target"]
        )

    def ModelTune(self):
        print("Model Tuning...")
        self.MT.set_params_grid(
            self.SU.read_file(
                self.SU.set_model_path(),
                self.config_file["param"]["model_hyperparam"],
            )
        )
        raw = pd.read_csv(os.path.join(self.SU.set_data_path(), self.config_file["data"]["prepared"]))
        target = self.config_file["target"]
        raw = self.FE.categorize_column_values(raw, target)
        raw = raw.loc[self.train_df.index]
        if not raw["speaker_id"].equals(self.train_df["speaker_id"]):
            raise ValueError("Prepared and engineered datasets differ. Run Feature Engineering first.")
        self.MT.grid_search(
            raw.drop(columns=[target, "speaker_id"]),
            raw[target],
            self.X_val,
            self.y_val,
            groups=self.train_df["speaker_id"],
            seed=self.seed,
            selector=self._feature_selector(),
        )
        self.MT.save_best_params(
            self.SU.set_result_path(), self.config_file["result"]["model_param_best"]
        )

    def ModelTrain(self):
        print("Model Training...")
        self.MT.set_params_fit(self._model_params())
        if hasattr(self.MT, "grid"):
            self.MT.set_params_fit(self.MT.grid.best_params_)
        self.MT.set_params_fit({"random_state": self.seed})
        self.MT.fit(
            self.X_train,
            self.y_train,
            self.X_val,
            self.y_val,
        )

        self.MT.model.get_booster().set_attr(audio_split=self.split_signature)
        print(f"Validation decision threshold: {self.MT.model.get_booster().attr('decision_threshold')}")
        self.MT.save_model_object(
            self.SU.set_result_path(),
            self.config_file["result"]["model_obj"],
        )

        self.MT.save_eval_metrics(
            self.SU.set_result_path(),
            self.config_file["result"]["model_res"],
        )

        df = self.MT.create_log_df(
            self.SU.read_file(
                self.SU.set_result_path(), self.config_file["result"]["model_res"]
            )
        )

        self.DV.plot_feature_importance(
            self.MT.model,
            self.config_file["plot"]["feat_imp"],
        )
        self.DV.plot_loss(
            df["iteration"],
            df["train_loss"],
            df["val_loss"],
            self.config_file["plot"]["model_loss"],
        )
        self.DV.plot_accuracy(
            df["iteration"],
            df["train_acc"],
            df["val_acc"],
            self.config_file["plot"]["model_acc"],
        )

    def ModelPredict(self):
        print("Model Prediction...")
        self.MT.model = self.MP.load_model(
            self.SU.set_result_path(), self.config_file["result"]["model_obj"]
        )

        if self.MT.model.get_booster().attr("audio_split") != self.split_signature:
            raise ValueError(
                "Saved model does not match this data split. Run Model Training first."
            )

        y_pred = self.MP.predict(self.MT.model, self.X_test)

        df = self.DP.reset_index(self.test_df)

        df = self.DP.add_column_df(df, self.config_file["predicted"], y_pred)

        df.to_csv(
            os.path.join(
                self.SU.set_data_path(), self.config_file["data"]["predicted"]
            ),
            index=False,
        )

        self.DV.plot_confusion_matrix(
            self.y_test,
            y_pred,
            self.config_file["labels"],
            self.config_file["plot"]["conf_matrix"],
        )
        self.DV.plot_shapley_summary(
            self.MT.model,
            self.X_test,
            self.config_file["plot"]["shap_sum"],
        )

        self.MP.evaluate_predictions(self.y_test, y_pred)
        speaker_results = df.groupby("speaker_id")[[self.config_file["target"], self.config_file["predicted"]]].mean()
        speaker_accuracy = (speaker_results[self.config_file["target"]] == (speaker_results[self.config_file["predicted"]] >= 0.5)).mean()
        print(f"Speaker Accuracy: {speaker_accuracy:.2%}")

    def SavePostgres(self):
        print("Save to PostgreSQL...")
        self.pgs_file = self.PM.read_config()
        for name in ("prepared", "engineered", "predicted"):
            path = os.path.join(self.SU.set_data_path(), self.config_file["data"][name])
            table = self.pgs_file["table"][name]
            self.PM.drop_table(table)
            self.PM.create_table_from_csv(path, table, self.config_file["target"])
            self.PM.write_csv_to_table(path, table)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-c",
        "--cfg_file",
        type=str,
        default="config.yaml",
        help="Configuration File",
    )
    parser.add_argument(
        "-y",
        "--pgs_file",
        type=str,
        default="postgres.yaml",
        help="Postgres File",
    )
    parser.add_argument(
        "-d",
        "--data_prep",
        type=str,
        default="true",
        help="Data Preparation",
    )
    parser.add_argument(
        "-f",
        "--feat_eng",
        type=str,
        default="true",
        help="Feature Engineering",
    )
    parser.add_argument(
        "-s",
        "--data_split",
        type=str,
        default="true",
        help="Data Splitting",
    )
    parser.add_argument(
        "-u",
        "--model_tune",
        type=str,
        default="true",
        help="Model Tuning",
    )
    parser.add_argument(
        "-t",
        "--model_train",
        type=str,
        default="true",
        help="Model Training",
    )
    parser.add_argument(
        "-p",
        "--model_pred",
        type=str,
        default="true",
        help="Model Prediction",
    )
    parser.add_argument(
        "-q",
        "--save_sql",
        type=str,
        default="false",
        help="Save To PostgreSQL",
    )
    args = parser.parse_args()

    AM = AudioMNIST(args.cfg_file, args.pgs_file)

    data_split_required = (
        args.model_train == "true"
        or args.model_tune == "true"
        or args.model_pred == "true"
    )

    if args.data_prep == "true":
        AM.DataPrepare()

    if args.feat_eng == "true":
        AM.FeatureEngineer()

    if args.data_split == "true" or data_split_required:
        AM.DataSplit()

    if args.model_tune == "true":
        AM.ModelTune()

    if args.model_train == "true":
        AM.ModelTrain()

    if args.model_pred == "true":
        AM.ModelPredict()

    if args.save_sql == "true":
        AM.SavePostgres()


if __name__ == "__main__":
    main()
