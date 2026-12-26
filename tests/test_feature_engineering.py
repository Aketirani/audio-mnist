import unittest

import pandas as pd

from src.data.feature_engineering import FeatureEngineering


class TestFeatureEngineering(unittest.TestCase):
    """
    Test class for the FeatureEngineering class
    """

    def setUp(self):
        """
        Set up the class with test fixtures

        :param feature_engineering: class, an instance of the FeatureEngineering class
        :param df: pd.DataFrame, sample data with gender column
        :param gender_column: list, gender column
        """
        self.feature_engineering = FeatureEngineering()
        self.df = pd.DataFrame(
            {
                "col1": [1, 2, 3, 4, 5, 6],
                "col2": [1, 2, 3, 4, 5, 6],
                "col3": [0, 1, 2, 1, 2, 0],
                "col4": [1, 1, 1, 1, 1, 1],
                "gender": ["male", "female", "male", "female", "male", "female"],
            }
        )
        self.gender_column = ["gender"]

    def test_pearson_correlation(self):
        corr_matrix = self.feature_engineering.pearson_correlation(
            self.df, self.gender_column
        )
        self.assertAlmostEqual(corr_matrix.loc["col1", "col2"], 1.0)
        self.assertEqual(
            corr_matrix.shape,
            (
                self.df.shape[1] - len(self.gender_column),
                self.df.shape[1] - len(self.gender_column),
            ),
        )
        self.assertTrue(
            all(
                col in corr_matrix.columns
                for col in self.df.columns
                if col not in self.gender_column
            )
        )

    def test_categorize_column_values(self):
        result = self.feature_engineering.categorize_column_values(
            self.df, self.gender_column[0]
        )
        self.assertIn(self.gender_column[0], result.columns)
        self.assertEqual(result[self.gender_column[0]].tolist(), [1, 0, 1, 0, 1, 0])

    def test_invalid_gender_is_rejected(self):
        df = self.df.copy()
        df.loc[0, "gender"] = "unknown"
        with self.assertRaisesRegex(ValueError, "Gender labels must be female or male"):
            self.feature_engineering.categorize_column_values(df, "gender")
        self.assertEqual(df.loc[0, "gender"], "unknown")
