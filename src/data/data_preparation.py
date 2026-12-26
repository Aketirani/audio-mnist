import librosa
import numpy as np
import pandas as pd
import scipy.io.wavfile as wavf
import scipy.stats


class DataPreparation:
    """This class is used to prepare data for analysis."""

    feature_columns = (
        "med_f", "skew_f", "min_t", "max_t", "kurt_t",
        "pitch_median", "pitch_std", "mfcc_2_mean", "mfcc_4_std",
        "mfcc_5_mean", "mfcc_7_mean", "mfcc_7_std", "mfcc_8_std",
        "mfcc_11_mean", "mfcc_12_mean",
    )

    def __init__(self, target_sr: int = 8000) -> None:
        """Initialize the target sample rate."""
        self.target_sr = target_sr

    @staticmethod
    def read_audio(filepath: str) -> tuple:
        """Read the audio data from the given file and return the sample rate and audio data."""
        return wavf.read(filepath)

    def resample_data(self, fs: int, data: np.ndarray) -> np.ndarray:
        """Resample the given audio data to the target sample rate and return the resampled data."""
        data = data.astype(np.float32)
        return librosa.core.resample(
            y=data, orig_sr=fs, target_sr=self.target_sr, res_type="scipy"
        )

    def zero_pad(self, data: np.ndarray) -> np.ndarray:
        """Pad the given audio data with zeros to the specified length."""
        if len(data) < self.target_sr:
            embedded_data = np.zeros(self.target_sr)
            offset = np.random.randint(low=0, high=self.target_sr - len(data))
            embedded_data[offset : offset + len(data)] = data
        elif len(data) == self.target_sr:
            embedded_data = data
        else:
            raise ValueError(
                f"Data length {len(data)} cannot exceed padding length {self.target_sr}!"
            )
        return embedded_data

    @staticmethod
    def fft_data(data: np.ndarray) -> np.ndarray:
        """Calculate the FFT of the given audio data."""
        return np.fft.fft(data)

    def bandpass_filter(
        self, fft_data: np.ndarray, low_threshold: float, high_threshold: float
    ) -> np.ndarray:
        """Apply bandpass filter to the given FFT data to keep frequencies between the lower and higher threshold."""
        frequencies = np.abs(np.fft.fftfreq(len(fft_data), 1 / self.target_sr))
        return np.where(
            (frequencies >= low_threshold) & (frequencies <= high_threshold),
            fft_data,
            0,
        )

    @staticmethod
    def feature_creation_time_domain(audio_data: np.ndarray) -> dict:
        """Calculate time-domain features of the given audio data."""
        return {
            "min_t": np.min(audio_data),
            "max_t": np.max(audio_data),
            "kurt_t": scipy.stats.kurtosis(audio_data),
        }

    @staticmethod
    def feature_creation_frequency_domain(fft_data: np.ndarray) -> dict:
        """Calculate median and skewness of the FFT magnitude."""
        magnitude = np.abs(fft_data)
        return {
            "med_f": np.median(magnitude),
            "skew_f": scipy.stats.skew(magnitude),
        }

    def feature_creation_voice(self, audio_data: np.ndarray) -> dict:
        """Extract pitch and spectral envelope features from unpadded speech."""
        audio = np.asarray(audio_data, dtype=np.float32)
        audio, _ = librosa.effects.trim(audio, top_db=30)
        if len(audio) < 512:
            audio = librosa.util.fix_length(audio, size=512)
        peak = np.max(np.abs(audio))
        audio = audio / peak if peak else audio
        options = dict(sr=self.target_sr, n_fft=512, hop_length=128)
        pitch = librosa.yin(
            audio, fmin=65, fmax=400, sr=self.target_sr,
            frame_length=512, hop_length=128,
        )
        rms = librosa.feature.rms(y=audio, frame_length=512, hop_length=128)[0]
        voiced = pitch[rms > max(0.01, 0.1 * rms.max())]
        mfcc = librosa.feature.mfcc(y=audio, n_mfcc=13, n_mels=40, **options)
        return {
            "pitch_median": float(np.median(voiced)) if voiced.size else 0.0,
            "pitch_std": float(np.std(voiced)) if voiced.size else 0.0,
            "mfcc_2_mean": float(mfcc[1].mean()),
            "mfcc_4_std": float(mfcc[3].std()),
            "mfcc_5_mean": float(mfcc[4].mean()),
            "mfcc_7_mean": float(mfcc[6].mean()),
            "mfcc_7_std": float(mfcc[6].std()),
            "mfcc_8_std": float(mfcc[7].std()),
            "mfcc_11_mean": float(mfcc[10].mean()),
            "mfcc_12_mean": float(mfcc[11].mean()),
        }

    @staticmethod
    def normalize_features(features: dict) -> dict:
        """Normalize the features by min-max normalization."""
        minimum, maximum = min(features.values()), max(features.values())
        for key in features:
            features[key] = (
                (features[key] - minimum) / (maximum - minimum)
                if maximum != minimum
                else 0.0
            )
        return features

    @staticmethod
    def add_column_dict(df: dict, column_name: str, value: str) -> pd.DataFrame:
        """Add column and value to the dictionary and convert to Dataframe."""
        df[column_name] = value
        df = pd.DataFrame([df], index=[0])
        return df

    @staticmethod
    def add_column_df(df: pd.DataFrame, column_name: str, value: str) -> pd.DataFrame:
        """Add column and value to the DataFrame."""
        df[column_name] = value
        return df

    @staticmethod
    def remove_column(df: pd.DataFrame, column: str) -> pd.DataFrame:
        """Remove a column from DataFrame."""
        if column in df.columns:
            df = df.drop([column], axis=1)
        else:
            raise ValueError(f"{column} not found in DataFrame")
        return df

    @staticmethod
    def column_value_counts(df: pd.DataFrame, column: str) -> pd.Series:
        """Returns the value counts of a given column in a DataFrame."""
        return df[column].value_counts()

    @staticmethod
    def reset_index(df: pd.DataFrame) -> pd.DataFrame:
        """Reset index of a DataFrame and drop old index."""
        df.reset_index(drop=True, inplace=True)
        return df
