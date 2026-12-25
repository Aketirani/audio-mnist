import os

import librosa
import librosa.display
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import xgboost as xgb
from sklearn.metrics import confusion_matrix


class DataVisualization:
    """This class is used to visualize data."""

    def __init__(self, plot_path: str, html_path: str):
        """Initialize the class."""
        self.plot_path = plot_path
        self.html_path = html_path

    def _save_plot(self, plot_name):
        path = os.path.join(self.plot_path, plot_name)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        plt.savefig(path, bbox_inches="tight", facecolor="white")
        plt.close()

    def plot_audio(
        self, sr: int, audio_data: np.ndarray, plot_name: str, plot_flag: int = 1
    ) -> None:
        """Plots the audio signal and saves it."""
        if plot_flag:
            audio_data = audio_data.astype(float)
            librosa.display.waveshow(audio_data, sr=sr)
            plt.title("Audio Signal")
            plt.xlabel("Time (s)")
            plt.ylabel("Amplitude")
            self._save_plot(plot_name)

    def plot_stft(
        self, sr: int, audio_data: np.ndarray, plot_name: str, plot_flag: int = 1
    ) -> None:
        """Plots the stft signal and saves it."""
        if plot_flag:
            audio_data = audio_data.astype(float)
            stft = librosa.stft(audio_data)
            stft_magnitude_db = librosa.amplitude_to_db(np.abs(stft), ref=np.max)
            librosa.display.specshow(
                stft_magnitude_db, sr=sr, x_axis="time", y_axis="hz", cmap="plasma"
            )
            plt.colorbar(format="%+2.0f dB")
            plt.title("Short-Time Fourier Transform")
            plt.xlabel("Time (s)")
            plt.ylabel("Frequency (Hz)")
            plt.ylim(0, 1000)
            self._save_plot(plot_name)

    def plot_corr_matrix(self, corr_matrix: pd.DataFrame, plot_name: str) -> None:
        """Plots the correlation matrix and saves it."""
        sns.heatmap(
            corr_matrix,
            annot=True,
            fmt=".2f",
            cmap="coolwarm",
            center=0,
            annot_kws={"size": 12},
            cbar_kws={"shrink": 0.22},
        )
        plt.title("Correlation Matrix")
        plt.gca().set_aspect("equal", adjustable="box")
        self._save_plot(plot_name)

    def plot_loss(
        self, x: np.ndarray, y_train: np.ndarray, y_val: np.ndarray, plot_name: str
    ) -> None:
        """Plots the loss and saves it."""
        plt.plot(x, y_train, label="Training", color="#0284C7")
        plt.plot(x, y_val, label="Validation", color="#D97706")
        plt.title("Log Loss")
        plt.xlabel("Iteration")
        plt.ylabel("Loss")
        plt.legend(loc="upper right", ncol=2)
        self._save_plot(plot_name)

    def plot_accuracy(
        self, x: np.ndarray, y_train: np.ndarray, y_val: np.ndarray, plot_name: str
    ) -> None:
        """Plots the accuracy and saves it."""
        plt.plot(x, y_train, label="Training", color="#0284C7")
        plt.plot(x, y_val, label="Validation", color="#D97706")
        plt.title("Accuracy")
        plt.xlabel("Iteration")
        plt.ylabel("Accuracy")
        plt.legend(loc="upper right", ncol=2)
        self._save_plot(plot_name)

    @staticmethod
    def play_audio(filepath: str, play_flag: int = 1) -> None:
        """Plays the audio data."""
        if play_flag:
            from playsound import playsound

            playsound(filepath)

    def plot_column_dist(
        self, df: pd.DataFrame, plot_name: str, target_column: str
    ) -> None:
        """Plots the column distribution with respect to the target column and saves it."""
        numeric_columns = df.select_dtypes(include=np.number).columns
        num_columns = len(numeric_columns)
        num_rows = (num_columns + 1) // 2
        fig, axes = plt.subplots(num_rows, 2, figsize=(15, 5 * num_rows))
        axes = axes.flatten()
        for i, col in enumerate(numeric_columns):
            ax = axes[i]
            sns.histplot(
                data=df,
                x=col,
                hue=target_column,
                common_norm=False,
                palette="pastel",
                ax=ax,
            )
            ax.set_title(f"Distribution of {col.replace('_', ' ').title()}")
            ax.set_xlabel("")
            ax.set_ylabel("Count")
        for i in range(num_columns, num_rows * 2):
            fig.delaxes(axes[i])
        self._save_plot(plot_name)

    def plot_column_box(
        self, df: pd.DataFrame, plot_name: str, target_column: str
    ) -> None:
        """Plots the box plot with respect to the target column and saves it."""
        numeric_columns = df.select_dtypes(include=np.number).columns
        num_columns = len(numeric_columns)
        num_rows = (num_columns + 1) // 2
        fig, axes = plt.subplots(num_rows, 2, figsize=(15, 5 * num_rows))
        axes = axes.flatten()
        for i, col in enumerate(numeric_columns):
            ax = axes[i]
            sns.boxplot(
                data=df,
                x=target_column,
                y=col,
                hue=target_column,
                palette="pastel",
                legend=False,
                ax=ax,
            )
            ax.set_title(f"Box Plot of {col.replace(chr(95), chr(32)).title()}")
            ax.set_xlabel(target_column.replace("_", " ").title())
            ax.set_ylabel(col.replace("_", " ").title())
        for i in range(num_columns, num_rows * 2):
            fig.delaxes(axes[i])
        self._save_plot(plot_name)

    def plot_feature_importance(
        self, xgb_model: xgb.XGBClassifier, plot_name: str
    ) -> None:
        """Plots the feature importance of the dataset and saves it."""
        xgb.plot_importance(xgb_model, importance_type="weight")
        plt.title("Feature Importance")
        self._save_plot(plot_name)

    def plot_confusion_matrix(
        self, y_test: list, y_pred: list, labels: list, plot_name: str
    ) -> None:
        """Plots the confusion matrix and saves it."""
        cm = confusion_matrix(y_test, y_pred, labels=range(len(labels)))
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=labels,
            yticklabels=labels,
        )
        plt.title("Confusion Matrix")
        plt.xlabel("Predicted")
        plt.ylabel("True")
        self._save_plot(plot_name)

    def plot_shapley_summary(
        self, xgb_model, test_X: pd.DataFrame, plot_name: str
    ) -> None:
        """Plots the Shapley summary and saves it."""
        import shap

        # Native TreeSHAP avoids version-dependent model parsing in SHAP.
        best = xgb_model.get_booster().attr("best_iteration")
        iteration_range = (0, int(best) + 1) if best is not None else (0, 0)
        contributions = xgb_model.get_booster().predict(
            xgb.DMatrix(test_X), pred_contribs=True, iteration_range=iteration_range
        )
        shap_values = contributions[:, :-1]
        shap.summary_plot(
            shap_values,
            test_X,
            feature_names=test_X.columns,
            class_names=xgb_model.classes_,
            show=False,
        )
        plt.title("Shapley Summary Plot")
        self._save_plot(plot_name)

    def profiling_report(self, df: pd.DataFrame, html_name: str) -> None:
        """Generates a YData Profiling report and saves it."""
        import ydata_profiling

        os.makedirs(self.html_path, exist_ok=True)
        profile = ydata_profiling.ProfileReport(
            df, title="Profiling Report", progress_bar=False
        )
        profile.to_file(os.path.join(self.html_path, html_name))
