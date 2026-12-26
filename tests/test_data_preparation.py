import unittest

import numpy as np
import pandas as pd
import scipy.stats

from src.data.data_preparation import DataPreparation


class TestDataPreparation(unittest.TestCase):
    """
    Test class for the DataPreparation class
    """

    def setUp(self):
        """
        Set up the class with test fixtures

        :param target_sr: int, target sample rate
        :param data_preparation: class, create an instance of the DataPreparation class
        :param fs: int, audio sample rate
        :param audio_data: np.ndarray, audio data
        :param fft_data: np.ndarray, fft data
        :param feature_dict_t: dict, time-domain features
        :param feature_dict_f: dict, frequency-domain features
        :param df: pd.DataFrame, sample DataFrame
        :param column_name: str, column name to add
        :param value: str, value to add
        """
        self.target_sr = 2
        self.data_preparation = DataPreparation(self.target_sr)
        self.fs = 4
        self.audio_data = np.array([0.1, 0.2, 0.3, 0.4])
        self.fft_data = np.array([1 + 0.0j, -0.2 + 0.2j, -0.2 + 0.0j, -0.2 - 0.2j])
        self.feature_dict_t = {
            "min_t": 0.1, "max_t": 0.4,
            "kurt_t": scipy.stats.kurtosis(self.audio_data),
        }
        magnitude = np.abs(self.fft_data)
        self.feature_dict_f = {
            "med_f": np.median(magnitude),
            "skew_f": scipy.stats.skew(magnitude),
        }
        self.df = pd.DataFrame({"A": [1, 2, 3], "B": [4, 5, 6], "C": [7, 8, 9]})
        self.column_name = "D"
        self.value = "new_value"

    def test_resample_data(self):
        resampled_data = self.data_preparation.resample_data(self.fs, self.audio_data)
        self.assertEqual(resampled_data.shape[0], self.target_sr)
        self.assertEqual(resampled_data.dtype, np.float32)

    def test_zero_pad(self):
        padded = DataPreparation(8).zero_pad(self.audio_data)
        self.assertEqual(len(padded), 8)
        np.testing.assert_array_equal(padded[padded != 0], self.audio_data)
        self.assertEqual(np.count_nonzero(padded == 0), 4)
        with self.assertRaises(ValueError):
            DataPreparation(2).zero_pad(self.audio_data)

    def test_zero_pad_local_rng(self):
        preparation = DataPreparation(32)
        rng = np.random.RandomState(42)
        reference = np.random.RandomState(42)
        state = np.random.get_state()
        for length in range(1, 32):
            audio = np.arange(1, length + 1)
            expected = np.zeros(32)
            offset = reference.randint(0, 32 - length)
            expected[offset : offset + length] = audio
            np.testing.assert_array_equal(preparation.zero_pad(audio, rng), expected)
        np.testing.assert_equal(np.random.get_state(), state)

    def test_fft_data(self):
        fft_of_data = self.data_preparation.fft_data(self.audio_data)
        self.assertTrue(np.allclose(fft_of_data, self.fft_data))

    def test_bandpass_filter(self):
        filtered = self.data_preparation.bandpass_filter(self.fft_data, 0.4, 0.6)
        np.testing.assert_allclose(filtered, [0, self.fft_data[1], 0, self.fft_data[3]])

    def test_fixed_feature_schema(self):
        preparation = DataPreparation()
        time = np.arange(8000) / 8000
        tone = np.sin(2 * np.pi * 180 * time)
        features = preparation.feature_creation_frequency_domain(
            preparation.fft_data(tone)
        )
        features.update(preparation.feature_creation_time_domain(tone))
        features.update(preparation.feature_creation_voice(tone))
        self.assertEqual(tuple(features), DataPreparation.feature_columns)
        self.assertEqual(len(features), 15)
        self.assertTrue(np.isfinite(list(features.values())).all())

    def test_feature_creation_time_domain(self):
        features = self.data_preparation.feature_creation_time_domain(self.audio_data)
        self.assertEqual(set(features.keys()), self.feature_dict_t.keys())
        for key, expected in self.feature_dict_t.items():
            self.assertAlmostEqual(features[key], expected)
        self.assertTrue(np.isfinite(list(features.values())).all())

    def test_feature_creation_frequency_domain(self):
        features = self.data_preparation.feature_creation_frequency_domain(
            self.fft_data
        )
        self.assertEqual(set(features.keys()), self.feature_dict_f.keys())
        for key, expected in self.feature_dict_f.items():
            self.assertAlmostEqual(features[key], expected)
        self.assertTrue(np.isfinite(list(features.values())).all())

    def test_resample_preserves_frequency(self):
        tone = np.sin(2 * np.pi * 500 * np.arange(16000) / 16000)
        result = DataPreparation(8000).resample_data(16000, tone)
        self.assertEqual(len(result), 8000)
        self.assertEqual(np.argmax(np.abs(np.fft.rfft(result))), 500)

