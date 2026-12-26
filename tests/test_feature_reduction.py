import unittest
from unittest.mock import Mock

import pandas as pd

from src.data.feature_engineering import rank_features, select_columns
from src.models.feature_reduction import choose_candidate, speaker_accuracy


class TestFeatureReduction(unittest.TestCase):
    def test_feature_ranking_and_selection(self):
        model = Mock()
        model.get_booster.return_value.get_score.return_value = {"c": 5, "a": 2}
        columns = ["a", "b", "c"]
        ranking = rank_features(model, columns)
        self.assertEqual(ranking, ["c", "a", "b"])
        self.assertEqual(select_columns(columns, ranking, 2), ["a", "c"])
        self.assertEqual(select_columns(columns, ranking, None), columns)
        model.get_booster.return_value.get_score.assert_called_once_with(
            importance_type="total_gain"
        )

    def test_choose_smallest_within_tolerance(self):
        baseline = dict(cv=0.99, accuracy=0.99, balanced=0.99, speaker=1.0)
        too_low = dict(baseline, balanced=0.98)
        acceptable = dict(baseline, cv=0.988, accuracy=0.988)
        self.assertIs(choose_candidate([too_low, acceptable, baseline]), acceptable)

    def test_choose_baseline_when_speaker_accuracy_drops(self):
        baseline = dict(cv=0.99, accuracy=0.99, balanced=0.99, speaker=1.0)
        smaller = dict(baseline, speaker=0.9)
        self.assertIs(choose_candidate([smaller, baseline]), baseline)

    def test_speaker_accuracy(self):
        labels = pd.Series([0, 0, 0, 1, 1, 1], index=range(6, 12))
        groups = pd.Series([10, 10, 10, 20, 20, 20])
        self.assertEqual(speaker_accuracy(labels, [0, 0, 1, 1, 1, 0], groups), 1.0)
        self.assertEqual(speaker_accuracy(labels, [1, 1, 0, 1, 1, 0], groups), 0.5)
