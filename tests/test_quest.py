import json
from pathlib import Path
import sys
import unittest
import numpy as np
import pandas as pd
from scipy.stats import betabinom

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from quest import QUEST, QUESTConfig, predictive_ratio_variance
from quest.metrics import validate_count_ratio, interval_score
from ExperimentsCode.common.betabinom_quantile import beta_binomial_ppf_levels


class TestQUEST(unittest.TestCase):
    def test_count_validation(self):
        k, n, y = validate_count_ratio([0, 2, 5], [3, 4, 5])
        np.testing.assert_allclose(y, [0, .5, 1])
        with self.assertRaises(ValueError):
            validate_count_ratio([2], [1])

    def test_interval_score(self):
        np.testing.assert_allclose(interval_score(np.array([.5, .9]), np.array([.2, .2]), np.array([.8, .8]), .2), [.6, 1.6])

    def test_variance(self):
        n = np.array([1, 10, 100])
        variance = predictive_ratio_variance(np.full(3, .4), np.full(3, 50.), n)
        self.assertTrue(np.all(np.diff(variance) < 0))

    def test_count_quantiles(self):
        n = np.array([2, 5, 20], dtype=np.int64)
        a = np.array([2., 3., 4.])
        b = np.array([4., 3., 2.])
        levels = np.array([.025, .05, .1, .9, .95, .975])
        actual = beta_binomial_ppf_levels(levels, n, a, b)
        expected = betabinom.ppf(levels[None, :], n[:, None], a[:, None], b[:, None])
        np.testing.assert_array_equal(actual.T, expected)

    def test_reference_matrix(self):
        for name, expected, conditions in [("main", 150, 1), ("ablation", 2400, 16)]:
            rows = json.loads((ROOT / f"reference_results/{name}_fold_metrics.json").read_text())
            self.assertEqual(len(rows), expected)
            keys = {(r["condition_id"], r["dataset_id"], r["fold"]) for r in rows}
            self.assertEqual(len(keys), expected)
            self.assertEqual(len({r["condition_id"] for r in rows}), conditions)

    def test_profile_budget(self):
        config = QUESTConfig()
        self.assertEqual((config.profile_outer_maxfun, config.profile_inner_maxfun), (12, 9))

    def test_cpu_estimator_api(self):
        rng = np.random.default_rng(42)
        X = pd.DataFrame({"x": rng.normal(size=180)})
        n = rng.integers(4, 18, size=180)
        p = 1 / (1 + np.exp(-0.5 * X.x.to_numpy()))
        k = rng.binomial(n, p)
        config = QUESTConfig(evidence_maxiter=20)
        for parameters in (config.mean_a_params, config.mean_b_params):
            parameters["n_estimators"] = 10
        model = QUEST(config).fit_from_splits(
            X.iloc[:80], k[:80], n[:80], X.iloc[80:130], k[80:130], n[80:130],
            X.iloc[130:160], k[130:160], n[130:160])
        mean = model.predict_mean(X.iloc[160:])
        self.assertTrue(np.all((mean >= 0) & (mean <= 1)))
        old_lower, old_upper = None, None
        for alpha in (.2, .1, .05):
            lower, upper = model.predict_interval(X.iloc[160:], n[160:], alpha=alpha)
            self.assertTrue(np.all((lower >= 0) & (lower <= upper) & (upper <= 1)))
            if old_lower is not None:
                self.assertTrue(np.all(lower <= old_lower))
                self.assertTrue(np.all(upper >= old_upper))
            old_lower, old_upper = lower, upper


if __name__ == "__main__":
    unittest.main()
