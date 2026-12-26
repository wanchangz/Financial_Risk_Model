import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

import config
from data_processing import create_features, predictors, split_sample
from reporting import load_predictions
from visualize import threshold_index


class SampleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = pd.read_csv(config.SAMPLE_DATA_PATH)

    def test_holdout_is_disjoint_and_independent_of_row_order(self):
        train, test = split_sample(self.data)
        self.assertEqual((len(train), len(test)), (36, 10))
        self.assertTrue(set(train.company_id).isdisjoint(test.company_id))
        self.assertEqual(set(test.default_status), {0, 1})
        self.assertEqual(set(train.default_status), {0, 1})
        _, shuffled = split_sample(self.data.sample(frac=1, random_state=7))
        self.assertListEqual(test.company_id.tolist(), shuffled.company_id.tolist())
        forbidden = {'default_year', 'default_month', 'company_id', 'default_status',
                     'year', 'month', 'report_period'}
        self.assertTrue(forbidden.isdisjoint(predictors(train).columns))

    def test_no_report_at_or_after_default_enters_either_set(self):
        df = self.data.copy()
        df.loc[0, ['year', 'month']] = df.loc[0, ['default_year', 'default_month']].values
        eligible = pd.concat(split_sample(df))
        self.assertNotIn(df.loc[0, 'company_id'], eligible.company_id.values)
        positives = eligible[eligible.default_status == 1]
        self.assertTrue(((positives.year * 100 + positives.month)
                         < (positives.default_year * 100 + positives.default_month)).all())

    def test_growth_uses_prior_year_same_month_and_handles_zero(self):
        reports = self.data.iloc[:3].copy()
        reports['company_id'] = 'A'
        reports['year'] = [2022, 2022, 2023]
        reports['month'] = [3, 12, 3]
        reports['revenue'] = [100, 50, 120]
        reports['total_equity'] = 0
        reports['net_profit'] = [0, 20, 50]
        results = create_features(reports)
        np.testing.assert_allclose(results['revenue_yoy_growth'], [0, 0, .2])
        self.assertTrue(np.isfinite(predictors(results)).all().all())

    def test_repeated_company_stays_together(self):
        older = self.data.copy()
        older['year'] -= 1
        train, test = split_sample(pd.concat([self.data, older], ignore_index=True))
        self.assertTrue(set(train.company_id).isdisjoint(test.company_id))

    def test_old_and_mismatched_models_are_rejected(self):
        with patch("reporting.os.path.isfile", return_value=True):
            for artifact in [object(), {'test_ids': ['wrong']}]:
                with patch("reporting.joblib.load", return_value=artifact):
                    with self.assertRaisesRegex(ValueError, "holdout"):
                        load_predictions()

    def test_pr_threshold_has_no_synthetic_endpoint(self):
        self.assertIsNone(threshold_index(np.array([.2, .4, 1.])))
        self.assertEqual(threshold_index(np.array([.2, .8, 1.])), 1)
