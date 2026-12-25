import pandas as pd
from sklearn.model_selection import train_test_split


class DataSplitting:
    """Split recordings into training, validation and test sets."""

    def split(
        self,
        dataframe: pd.DataFrame,
        target_column: str,
        val_size: float,
        test_size: float,
        seed: int = 42,
    ) -> tuple:
        """Stratify by speaker, keeping every recording of a speaker together."""
        if "speaker_id" not in dataframe or dataframe["speaker_id"].isna().any():
            raise ValueError("Speaker IDs required. Run Data Preparation first.")
        if dataframe.groupby("speaker_id")[target_column].nunique().gt(1).any():
            raise ValueError("Inconsistent speaker labels.")
        samples = dataframe.drop_duplicates("speaker_id")
        train, val_test = train_test_split(
            samples,
            test_size=val_size + test_size,
            stratify=samples[target_column],
            random_state=seed,
        )
        val, test = train_test_split(
            val_test,
            test_size=test_size / (val_size + test_size),
            stratify=val_test[target_column],
            random_state=seed,
        )
        return tuple(
            dataframe[dataframe["speaker_id"].isin(part["speaker_id"])]
            for part in (train, val, test)
        )

    @staticmethod
    def prepare_data(train_df, val_df, test_df, target_column: str) -> tuple:
        """Separate features from labels; speaker IDs are never model inputs."""
        excluded = [target_column, "speaker_id"]
        X_train = train_df.drop(columns=excluded, errors="ignore")
        X_val = val_df.drop(columns=excluded, errors="ignore")
        X_test = test_df.drop(columns=excluded, errors="ignore")
        return (
            X_train,
            train_df[target_column],
            X_val,
            val_df[target_column],
            X_test,
            test_df[target_column],
        )
