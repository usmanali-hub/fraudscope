import contextlib
import io
import json
import os
import tempfile
import unittest

from fraudscope.cli import main
from fraudscope.experiment import run_experiment


class TestExperiment(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.results = run_experiment(seed=42)

    def test_structure(self):
        self.assertEqual(self.results["split_sizes"],
                         {"train": 18000, "validation": 6000, "test": 6000})
        self.assertEqual(set(self.results["models"]), {
            "majority_always_legit", "rule_baseline",
            "logreg_unweighted_at_0.5", "logreg_weighted_at_0.5",
            "logreg_weighted_at_cost_threshold", "oracle_true_probabilities"})

    def test_accuracy_hides_zero_recall(self):
        majority = self.results["models"]["majority_always_legit"]
        self.assertGreater(majority["accuracy"], 0.98)
        self.assertEqual(majority["recall"], 0.0)
        self.assertAlmostEqual(majority["pr_auc"],
                               self.results["fraud_rates"]["test"], places=9)

    def test_model_beats_baselines_on_pr_auc(self):
        m = self.results["models"]
        self.assertGreater(
            m["logreg_weighted_at_cost_threshold"]["pr_auc"],
            m["rule_baseline"]["pr_auc"])
        self.assertGreater(m["rule_baseline"]["pr_auc"],
                           m["majority_always_legit"]["pr_auc"])

    def test_cost_threshold_beats_baselines_on_cost(self):
        m = self.results["models"]
        chosen = m["logreg_weighted_at_cost_threshold"]["cost"]
        self.assertLess(chosen, m["majority_always_legit"]["cost"])
        self.assertLess(chosen, m["logreg_unweighted_at_0.5"]["cost"])
        self.assertLess(chosen, m["rule_baseline"]["cost"])

    def test_weighted_model_close_to_oracle_ranking(self):
        m = self.results["models"]
        self.assertLess(abs(m["logreg_weighted_at_cost_threshold"]["pr_auc"]
                            - m["oracle_true_probabilities"]["pr_auc"]), 0.02)

    def test_calibration_weighted_far_worse(self):
        cal = self.results["calibration"]
        self.assertGreater(cal["weighted"]["ece"],
                           10 * cal["unweighted"]["ece"])
        self.assertAlmostEqual(cal["unweighted"]["mean_predicted"],
                               self.results["fraud_rates"]["test"], delta=0.005)

    def test_cost_sensitivity_threshold_falls_as_fn_cost_rises(self):
        thresholds = [s["threshold"] for s in self.results["cost_sensitivity"]]
        self.assertEqual(thresholds, sorted(thresholds, reverse=True))

    def test_shifted_distribution_degrades_pr_auc(self):
        shifted = self.results["shifted_distribution"]["at_cost_threshold"]
        same = self.results["models"]["logreg_weighted_at_cost_threshold"]
        self.assertLess(shifted["pr_auc"], same["pr_auc"])

    def test_precision_at_k_reported(self):
        m = self.results["models"]["logreg_weighted_at_cost_threshold"]
        for k in (50, 100, 200):
            self.assertTrue(0.0 <= m[f"precision_at_{k}"] <= 1.0)
        self.assertGreater(m["precision_at_50"],
                           self.results["fraud_rates"]["test"])


class TestCli(unittest.TestCase):
    def test_benchmark(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = main(["benchmark", "--seed", "42"])
        self.assertEqual(code, 0)
        out = json.loads(buf.getvalue())
        self.assertEqual(out["seed"], 42)
        self.assertIn("models", out)

    def test_score_flags_obvious_fraud(self):
        row = {"amount_log": 5.6, "amount_ratio": 6.0, "velocity_1h": 5,
               "merchant_risk": 0.8, "device_new": 1, "country_mismatch": 1,
               "hour_night": 1, "account_age_log": 5.0,
               "time_since_last_log": 2.0}
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "txns.json")
            with open(path, "w", encoding="utf-8") as fh:
                json.dump([row], fh)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                code = main(["score", path])
        self.assertEqual(code, 0)
        self.assertTrue(json.loads(buf.getvalue())["results"][0]["alert"])

    def test_score_rejects_bad_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "bad.json")
            with open(path, "w", encoding="utf-8") as fh:
                json.dump([{"amount_log": 1.0}], fh)
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                code = main(["score", path])
        self.assertEqual(code, 1)
        self.assertIn("missing", err.getvalue())


if __name__ == "__main__":
    unittest.main()
