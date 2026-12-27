import argparse
import glob
import hashlib
import os

import numpy as np
import pandas as pd

from src.data.data_preparation import DataPreparation
from src.data.data_splitting import DataSplitting
from src.data.feature_engineering import FeatureEngineering
from src.models.model_prediction import ModelPrediction
from src.models.model_training import ModelTraining
from src.utilities.data_visualization import DataVisualization
from src.utilities.execution_log import ExecutionLog, log_progress, log_value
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
            self.SU.set_param_path(), self.config_file["param"]["model_param"]
        )
        return {**params, "random_state": self.seed}

    def _read_prepared(self):
        df = pd.read_csv(
            os.path.join(self.SU.set_data_path(), self.config_file["data"]["prepared"])
        )
        target = self.config_file["target"]
        columns = [*self.DP.feature_columns, "speaker_id", target]
        if df.columns.tolist() != columns:
            raise ValueError("Prepared dataset is outdated. Run Data Preparation first.")
        return self.FE.categorize_column_values(df, target)

    def DataPrepare(self):
        meta_data = self.SU.read_file(
            self.SU.set_audio_path(), self.config_file["meta"]
        )
        rows = []
        rng = np.random.RandomState(self.seed)
        folders = sorted(glob.glob(os.path.join(self.SU.set_audio_path(), "*/")))
        for i, folder in enumerate(folders, 1):
            audio_files = sorted(glob.glob(os.path.join(folder, "*.wav")))
            for file in audio_files:
                _, vp, _ = self.SU.extract_file_info(file)
                fs, audio_data = self.DP.read_audio(file)
                audio_data = self.DP.resample_data(fs, audio_data)
                voice_features = self.DP.feature_creation_voice(audio_data)
                audio_data = self.DP.zero_pad(audio_data, rng=rng)
                fft_data = self.DP.fft_data(audio_data)
                features = self.DP.feature_creation_frequency_domain(fft_data)
                features.update(self.DP.feature_creation_time_domain(audio_data))
                features.update(voice_features)
                features["speaker_id"] = int(vp)
                features[self.config_file["target"]] = meta_data[vp][
                    self.config_file["target"]
                ]
                rows.append(features)

            log_progress(i, len(folders), 10)

        if not rows:
            raise ValueError("No audio recordings found.")
        df = pd.DataFrame(rows)
        df.to_csv(
            os.path.join(self.SU.set_data_path(), self.config_file["data"]["prepared"]),
            index=False,
        )
        gender_count = df[self.config_file["target"]].value_counts()
        print()
        log_value("Female recordings", f"{gender_count.get('female', 0):,}")
        log_value("Male recordings", f"{gender_count.get('male', 0):,}")
        log_value("Total recordings", f"{len(df):,}")
        log_value("Total speakers", f"{df.speaker_id.nunique():,}")

    def FeatureEngineer(self):
        df = self._read_prepared()
        target = self.config_file["target"]
        train, _, _ = self._split(df)
        descriptive = df.drop(columns=["speaker_id"])
        corr_matrix = self.FE.pearson_correlation(train, [target, "speaker_id"])
        log_value("Acoustic features", len(self.DP.feature_columns))
        log_value("Dataset columns", df.shape[1])
        log_value("Dataset rows", f"{len(df):,}")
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
        df = pd.read_csv(
            os.path.join(
                self.SU.set_data_path(), self.config_file["data"]["engineered"]
            )
        )
        expected = self._read_prepared()
        if not df.equals(expected):
            # CSV round trips can introduce tiny floating-point differences.
            try:
                pd.testing.assert_frame_equal(df, expected, check_exact=False)
            except AssertionError as error:
                raise ValueError("Engineered dataset is outdated. Run Feature Engineering first.") from error
        self.train_df, self.val_df, self.test_df = self._split(df)
        self.split_signature = hashlib.sha256(
            pd.util.hash_pandas_object(df, index=True).values.tobytes()
            + repr((self.seed, self.config_file["split"])).encode()
        ).hexdigest()
        groups = [set(part["speaker_id"]) for part in (self.train_df, self.val_df, self.test_df)]
        if any(groups[i] & groups[j] for i in range(3) for j in range(i)):
            raise ValueError("Speaker overlap between dataset splits.")
        print(f"{'Dataset':<12}{'Samples':>10}{'Speakers':>12}{'Ratio':>8}")
        for name, part in zip(
            ("Training", "Validation", "Test"),
            (self.train_df, self.val_df, self.test_df),
        ):
            print(f"{name:<12}{len(part):>10,}{part.speaker_id.nunique():>12,}{len(part) / len(df):>8.0%}")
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
        self.MT.set_params_grid(
            self.SU.read_file(
                self.SU.set_param_path(),
                self.config_file["param"]["model_hyperparam"],
            )
        )
        self.MT.grid_search(
            self.X_train,
            self.y_train,
            groups=self.train_df["speaker_id"],
            seed=self.seed,
        )
        self.MT.save_best_params(
            self.SU.set_result_path(), self.config_file["result"]["model_param_best"]
        )

    def ModelTrain(self):
        params = self._model_params()
        if hasattr(self.MT, "grid"):
            params.update(self.MT.grid.best_params_)
        self.MT.set_params_fit(params)
        print("Training model...", flush=True)
        self.MT.fit(
            self.X_train,
            self.y_train,
            self.X_val,
            self.y_val,
        )

        self.MT.model.get_booster().set_attr(audio_split=self.split_signature)
        log_value("Decision threshold", self.MT.model.get_booster().attr("decision_threshold"))
        log_value("Best iteration", self.MT.model.best_iteration + 1)
        print("Saving model and generating training plots...", flush=True)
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

    def ModelPredict(self, log=None):
        log = log or ExecutionLog()
        with log.section("Model Prediction"):
            print("Predicting test dataset...", flush=True)
            self.MT.model = self.MP.load_model(
                self.SU.set_result_path(), self.config_file["result"]["model_obj"]
            )

            if self.MT.model.get_booster().attr("audio_split") != self.split_signature:
                raise ValueError(
                    "Saved model does not match this data split. Run Model Training first."
                )

            y_pred = self.MP.predict(self.MT.model, self.X_test)

            df = self.test_df.assign(**{self.config_file["predicted"]: y_pred})

        with log.section("Model Evaluation"):
            self.MP.evaluate_predictions(self.y_test, y_pred)
            speaker_results = df.groupby("speaker_id")[[self.config_file["target"], self.config_file["predicted"]]].mean()
            speaker_accuracy = (speaker_results[self.config_file["target"]] == (speaker_results[self.config_file["predicted"]] >= 0.5)).mean()
            log_value("Speaker Accuracy", f"{speaker_accuracy:.2%}")

        with log.section("Results"):
            print("Saving predictions and generating evaluation plots...", flush=True)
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
            print("Results saved successfully.", flush=True)

    def SavePostgres(self):
        tables = self.PM.read_config()["table"]
        files = {
            tables[name]: os.path.join(self.SU.set_data_path(), self.config_file["data"][name])
            for name in ("prepared", "engineered", "predicted")
        }
        self.PM.replace_tables(files, self.config_file["target"])
        print("Database tables saved successfully.", flush=True)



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
    modes = (
        ("-d", "--data_prep", "Data Preparation", "true"),
        ("-f", "--feat_eng", "Feature Engineering", "true"),
        ("-s", "--data_split", "Data Splitting", "true"),
        ("-u", "--model_tune", "Model Tuning", "true"),
        ("-t", "--model_train", "Model Training", "true"),
        ("-p", "--model_pred", "Model Prediction", "true"),
        ("-q", "--save_sql", "Save to PostgreSQL", "false"),
    )
    for short, long, description, default in modes:
        parser.add_argument(
            short, long, type=str.lower, choices=("true", "false"),
            default=default, help=description,
        )
    args = parser.parse_args()

    log = ExecutionLog()
    log.banner("AUDIO MNIST")
    status = "Failed"
    try:
        AM = AudioMNIST(args.cfg_file, args.pgs_file)
        data_split_required = any(
            flag == "true" for flag in (args.model_train, args.model_tune, args.model_pred)
        )
        stages = (
            (args.data_prep == "true", "Data Preparation", AM.DataPrepare),
            (args.feat_eng == "true", "Feature Engineering", AM.FeatureEngineer),
            (args.data_split == "true" or data_split_required, "Data Splitting", AM.DataSplit),
            (args.model_tune == "true", "Model Tuning", AM.ModelTune),
            (args.model_train == "true", "Model Training", AM.ModelTrain),
        )
        for enabled, name, execute in stages:
            if enabled:
                with log.section(name):
                    execute()
        if args.model_pred == "true":
            AM.ModelPredict(log)
        if args.save_sql == "true":
            with log.section("Save to PostgreSQL"):
                AM.SavePostgres()
        status = "Completed"
    except KeyboardInterrupt:
        status = "Stopped"
        raise
    finally:
        log.summary(status)


if __name__ == "__main__":
    main()
