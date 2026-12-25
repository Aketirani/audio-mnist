import librosa
import numpy as np
import pandas as pd
import scipy.io.wavfile as wavf
import scipy.stats


class DataPreparation:
    """This class is used to prepare data for analysis."""

    def __init__(self, target_sr: int = 8000) -> None:
        """Initialize the class with the destination path, and target sample rate."""
        self.target_sr = target_sr

    @staticmethod
    def read_audio(filepath: str) -> tuple:
        """Read the audio data from the given file and return the sample rate and audio data."""
        return wavf.read(filepath)

    def resample_data(self, fs: int, data: np.ndarray) -> np.ndarray:
        """Resample the given audio data to the target sample rate and return the resampled data."""
        data = data.astype(np.float32)
        resampled_data = librosa.core.resample(
            y=data, orig_sr=fs, target_sr=self.target_sr, res_type="scipy"
        )
        return resampled_data

    def zero_pad(self, data: np.ndarray) -> np.ndarray:
        """Pad the given audio data with zeros to the specified length."""
        if len(data) < self.target_sr:
            embedded_data = np.zeros(self.target_sr)
            offset = np.random.randint(low=0, high=self.target_sr - len(data))
            embedded_data[offset : offset + len(data)] = data
        elif len(data) == self.target_sr:
            embedded_data = data
        elif len(data) > self.target_sr:
            raise ValueError(
                f"Data length {len(data)} cannot exceed padding length {self.target_sr}!"
            )
        return embedded_data

    @staticmethod
    def fft_data(data: np.ndarray) -> np.ndarray:
        """Calculate the FFT of the given audio data."""
        fft_data = np.fft.fft(data)
        return fft_data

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
        features = {}
        features["mean_t"] = np.mean(audio_data)
        features["std_t"] = np.std(audio_data)
        features["med_t"] = np.median(audio_data)
        features["min_t"] = np.min(audio_data)
        features["max_t"] = np.max(audio_data)
        features["q25_t"] = np.percentile(audio_data, 25)
        features["q75_t"] = np.percentile(audio_data, 75)
        features["skew_t"] = scipy.stats.skew(audio_data)
        features["kurt_t"] = scipy.stats.kurtosis(audio_data)
        features["zeroxrate_t"] = librosa.feature.zero_crossing_rate(audio_data)[0, 0]
        features["entropy_t"] = scipy.stats.entropy(
            np.histogram(audio_data, bins=10)[0]
        )
        return features

    @staticmethod
    def feature_creation_frequency_domain(
        fft_data: np.ndarray, sample_rate: int = 8000
    ) -> dict:
        """Calculate frequency-domain features of the given FFT data."""
        frequencies = np.fft.rfftfreq(len(fft_data), 1 / sample_rate)
        magnitude = np.abs(fft_data[: len(frequencies)])
        fft_data = np.abs(fft_data)
        features = {}
        features["mean_f"] = np.mean(fft_data)
        features["std_f"] = np.std(fft_data)
        features["med_f"] = np.median(fft_data)
        features["min_f"] = np.min(fft_data)
        features["max_f"] = np.max(fft_data)
        features["q25_f"] = np.percentile(fft_data, 25)
        features["q75_f"] = np.percentile(fft_data, 75)
        features["skew_f"] = scipy.stats.skew(fft_data)
        features["kurt_f"] = scipy.stats.kurtosis(fft_data)
        features["sfm_f"] = (
            scipy.stats.gmean(fft_data) / np.mean(fft_data)
            if np.mean(fft_data)
            else 0.0
        )
        features["cent_f"] = (
            np.dot(frequencies, magnitude) / magnitude.sum() if magnitude.sum() else 0.0
        )
        return features

    def feature_creation_voice(self, audio_data: np.ndarray) -> dict:
        """Extract pitch and spectral envelope features from unpadded speech."""
        audio = np.asarray(audio_data, dtype=np.float32)
        audio, _ = librosa.effects.trim(audio, top_db=30)
        if len(audio) < 512:
            audio = librosa.util.fix_length(audio, size=512)
        peak = np.max(np.abs(audio))
        audio = audio / peak if peak else audio
        options = dict(sr=self.target_sr, n_fft=512, hop_length=128)
        pitch = librosa.yin(audio, fmin=65, fmax=400, sr=self.target_sr,
                            frame_length=512, hop_length=128)
        rms = librosa.feature.rms(y=audio, frame_length=512, hop_length=128)[0]
        voiced = pitch[rms > max(0.01, 0.1 * rms.max())]
        features = {
            "pitch_median": float(np.median(voiced)) if voiced.size else 0.0,
            "pitch_std": float(np.std(voiced)) if voiced.size else 0.0,
            "spectral_bandwidth": float(librosa.feature.spectral_bandwidth(y=audio, **options).mean()),
            "spectral_rolloff": float(librosa.feature.spectral_rolloff(y=audio, **options).mean()),
        }
        mfcc = librosa.feature.mfcc(y=audio, n_mfcc=13, n_mels=40, **options)
        for i, coefficient in enumerate(mfcc, 1):
            features[f"mfcc_{i}_mean"] = float(coefficient.mean())
            features[f"mfcc_{i}_std"] = float(coefficient.std())
        return features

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
        value_counts = df[column].value_counts()
        return value_counts

    @staticmethod
    def reset_index(df: pd.DataFrame) -> pd.DataFrame:
        """Reset index of a DataFrame and drop old index."""
        df.reset_index(drop=True, inplace=True)
        return df
