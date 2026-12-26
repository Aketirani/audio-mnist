import pandas as pd


class FeatureEngineering:
    """Encode labels and analyze the selected features."""

    @staticmethod
    def pearson_correlation(
        df: pd.DataFrame, columns_to_leave_out: list
    ) -> pd.DataFrame:
        """Calculate Pearson correlations, excluding metadata and labels."""
        return df.drop(columns=columns_to_leave_out).corr(method="pearson")

    @staticmethod
    def categorize_column_values(df: pd.DataFrame, column_name: str) -> pd.DataFrame:
        """Encode female as 0 and male as 1."""
        labels = df[column_name].map({"female": 0, "male": 1})
        if labels.isna().any():
            raise ValueError("Gender labels must be female or male.")
        df[column_name] = labels
        return df
