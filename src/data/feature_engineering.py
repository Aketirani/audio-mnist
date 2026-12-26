import pandas as pd


class FeatureEngineering:
    """Select and encode features for modeling."""

    @staticmethod
    def pearson_correlation(
        df: pd.DataFrame, columns_to_leave_out: list
    ) -> pd.DataFrame:
        """Calculate Pearson correlations, excluding metadata and labels."""
        return df.drop(columns=columns_to_leave_out).corr(method="pearson")

    @staticmethod
    def remove_constant_columns(
        df: pd.DataFrame, columns_to_leave_out: list
    ) -> pd.DataFrame:
        """Remove constant features while retaining excluded columns."""
        features = df.drop(columns=columns_to_leave_out)
        return df.drop(columns=features.columns[features.nunique() <= 1])

    @staticmethod
    def remove_correlated_columns(
        df: pd.DataFrame, threshold: float, columns_to_leave_out: list
    ) -> pd.DataFrame:
        """Remove later features exceeding the absolute correlation threshold."""
        corr = FeatureEngineering.pearson_correlation(df, columns_to_leave_out)
        correlated = {
            corr.columns[i]
            for i in range(len(corr.columns))
            for j in range(i)
            if abs(corr.iloc[i, j]) > threshold
        }
        return df.drop(columns=list(correlated))

    @staticmethod
    def categorize_column_values(df: pd.DataFrame, column_name: str) -> pd.DataFrame:
        """Encode female as 0 and male as 1."""
        df[column_name] = df[column_name].map({"female": 0, "male": 1})
        return df


def rank_features(model, columns):
    """Rank training features by total XGBoost split gain."""
    gains = model.get_booster().get_score(importance_type="total_gain")
    return sorted(columns, key=lambda name: -gains.get(name, 0))


def select_columns(columns, ranking, count):
    """Keep the original column order for consistent model fitting."""
    if count is None:
        return list(columns)
    selected = set(ranking[:count])
    return [name for name in columns if name in selected]
