"""Compare smaller feature sets without changing the existing model or datasets."""
import os

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold

from src.data.data_splitting import DataSplitting
from src.data.feature_engineering import FeatureEngineering
from src.utilities.setup import Setup


COUNTS = (10, 15, 20, 25, None)
TOLERANCE = 0.0025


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


def speaker_accuracy(labels, predictions, groups):
    results = pd.DataFrame({
        "label": labels.to_numpy(),
        "prediction": np.asarray(predictions),
        "speaker": groups.to_numpy(),
    }).groupby("speaker")[["label", "prediction"]].mean()
    return accuracy_score(results["label"], results["prediction"] >= 0.5)


def choose_candidate(results):
    """Prefer the smallest set within 0.25 percentage points of baseline."""
    baseline = results[-1]
    return next(
        result for result in results
        if all(
            result[metric] >= baseline[metric] - TOLERANCE
            for metric in ("cv", "accuracy", "balanced")
        )
        and result["speaker"] >= baseline["speaker"]
    )


def compare_cv(X, y, groups, params, seed, threshold):
    """Fit the feature selector and ranking separately inside each speaker fold."""
    from xgboost import XGBClassifier

    from src.models.model_training import FeatureSelector

    scores = {count: [] for count in COUNTS}
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    for fit, holdout in cv.split(X, y, groups):
        X_fit, X_holdout = X.iloc[fit], X.iloc[holdout]
        y_fit, y_holdout = y.iloc[fit], y.iloc[holdout]
        columns = FeatureSelector(threshold).fit(X_fit).columns_
        full = XGBClassifier(**params).fit(X_fit[columns], y_fit)
        ranking = rank_features(full, columns)
        for count in COUNTS:
            selected = select_columns(columns, ranking, count)
            model = full if selected == columns else XGBClassifier(**params).fit(
                X_fit[selected], y_fit
            )
            scores[count].append(
                balanced_accuracy_score(y_holdout, model.predict(X_holdout[selected]))
            )
    return {count: np.mean(values) for count, values in scores.items()}


def main():
    from xgboost import XGBClassifier

    from src.models.model_training import FeatureSelector, ModelTraining

    setup = Setup("config.yaml")
    config = setup.read_config()
    target = config["target"]
    seed = config.get("seed", 42)
    threshold = config["threshold"]["corr"]
    params = setup.read_file(setup.set_model_path(), config["param"]["model_param"])
    params = {**params, "random_state": seed}
    df = pd.read_csv(os.path.join(setup.set_data_path(), config["data"]["prepared"]))
    df = FeatureEngineering.categorize_column_values(df, target)
    train, val, test = DataSplitting().split(
        df, target, config["split"]["val"], config["split"]["test"], seed
    )
    X = train.drop(columns=[target, "speaker_id"])
    y = train[target]
    X_val = val.drop(columns=[target, "speaker_id"])
    y_val = val[target]

    print("Comparing feature sets using five speaker-disjoint folds...", flush=True)
    cv_scores = compare_cv(X, y, train["speaker_id"], params, seed, threshold)
    columns = FeatureSelector(threshold).fit(X).columns_
    ranking = rank_features(XGBClassifier(**params).fit(X[columns], y), columns)
    results = []
    print(f"{'Features':>8} {'CV balanced':>12} {'Val accuracy':>13} {'Val balanced':>13} {'Val speaker':>12}")
    for count in COUNTS:
        selected = select_columns(columns, ranking, count)
        training = ModelTraining()
        training.set_params_fit(params)
        training.fit(X[selected], y, X_val[selected], y_val)
        model = training.model
        decision = float(model.get_booster().attr("decision_threshold"))
        predictions = model.predict_proba(X_val[selected])[:, 1] >= decision
        result = {
            "columns": selected,
            "model": model,
            "threshold": decision,
            "cv": cv_scores[count],
            "accuracy": accuracy_score(y_val, predictions),
            "balanced": balanced_accuracy_score(y_val, predictions),
            "speaker": speaker_accuracy(y_val, predictions, val["speaker_id"]),
        }
        results.append(result)
        print(f"{len(selected):>8} {result['cv']:>12.2%} {result['accuracy']:>13.2%} "
              f"{result['balanced']:>13.2%} {result['speaker']:>12.2%}", flush=True)

    # Select before evaluating the held-out test speakers.
    chosen = choose_candidate(results)
    selected = chosen["columns"]
    print(f"\nSelected features: {len(selected)}")
    print(", ".join(selected))
    y_test = test[target]
    predictions = chosen["model"].predict_proba(test[selected])[:, 1] >= chosen["threshold"]
    print(f"Test Accuracy: {accuracy_score(y_test, predictions):.2%}")
    print(f"Test Balanced Accuracy: {balanced_accuracy_score(y_test, predictions):.2%}")
    print(f"Test Speaker Accuracy: {speaker_accuracy(y_test, predictions, test['speaker_id']):.2%}")
    print("No files or saved models were changed.")


if __name__ == "__main__":
    main()
