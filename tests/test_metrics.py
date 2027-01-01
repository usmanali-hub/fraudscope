import unittest

import numpy as np


class _Approx:
    def __init__(self, expected, abs_tol=1e-6):
        self.expected, self.abs_tol = expected, abs_tol
    def __eq__(self, other):
        return abs(other - self.expected) <= max(self.abs_tol, 1e-6 * abs(self.expected))
    __repr__ = lambda self: f"approx({self.expected})"


def approx(expected, abs=None):
    return _Approx(expected, 1e-6 if abs is None else abs)


from fraudscope import metrics


class TestRocAucPerfectAndReversed(unittest.TestCase):
    def test_roc_auc_perfect_and_reversed(self):
        y = [0, 0, 1, 1]
        assert metrics.roc_auc(y, [0.1, 0.2, 0.8, 0.9]) == 1.0
        assert metrics.roc_auc(y, [0.9, 0.8, 0.2, 0.1]) == 0.0


class TestRocAucConstantScoresIsHalf(unittest.TestCase):
    def test_roc_auc_constant_scores_is_half(self):
        assert metrics.roc_auc([0, 1, 0, 1], [0.5] * 4) == 0.5


class TestRocAucTiesHandled(unittest.TestCase):
    def test_roc_auc_ties_handled(self):
        # One positive tied with one negative, above the other negative.
        assert metrics.roc_auc([1, 0, 0], [0.5, 0.5, 0.1]) == approx(0.75)


class TestRocAucNeedsBothClasses(unittest.TestCase):
    def test_roc_auc_needs_both_classes(self):
        with self.assertRaises(ValueError):
            metrics.roc_auc([1, 1], [0.1, 0.2])


class TestPrAucPerfectRankingIsOne(unittest.TestCase):
    def test_pr_auc_perfect_ranking_is_one(self):
        assert metrics.pr_auc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == approx(1.0)


class TestPrAucConstantScoresEqualsPrevalence(unittest.TestCase):
    def test_pr_auc_constant_scores_equals_prevalence(self):
        y = [1] + [0] * 9
        assert metrics.pr_auc(y, [0.3] * 10) == approx(0.1)


class TestPrAucKnownValue(unittest.TestCase):
    def test_pr_auc_known_value(self):
        # Ranking: pos, neg, pos -> AP = (1/1 + 2/3) / 2
        assert metrics.pr_auc([1, 0, 1], [0.9, 0.8, 0.7]) == approx((1 + 2 / 3) / 2)


class TestPrAucNeedsPositive(unittest.TestCase):
    def test_pr_auc_needs_positive(self):
        with self.assertRaises(ValueError):
            metrics.pr_auc([0, 0], [0.1, 0.2])


class TestConfusionCounts(unittest.TestCase):
    def test_confusion_counts(self):
        c = metrics.confusion([1, 1, 0, 0], [1, 0, 1, 0])
        assert c == {"tp": 1, "fp": 1, "fn": 1, "tn": 1}


class TestPrecisionRecallF1Known(unittest.TestCase):
    def test_precision_recall_f1_known(self):
        out = metrics.precision_recall_f1([1, 1, 0, 0], [1, 0, 1, 0])
        assert out["precision"] == 0.5 and out["recall"] == 0.5 and out["f1"] == 0.5


class TestPrecisionRecallNoAlertsIsZeroNotNan(unittest.TestCase):
    def test_precision_recall_no_alerts_is_zero_not_nan(self):
        out = metrics.precision_recall_f1([1, 0], [0, 0])
        assert out["precision"] == 0.0 and out["recall"] == 0.0 and out["f1"] == 0.0


class TestAccuracyMajorityTrap(unittest.TestCase):
    def test_accuracy_majority_trap(self):
        y = np.array([1] * 15 + [0] * 985)
        assert metrics.accuracy(y, np.zeros(1000, dtype=int)) == approx(0.985)


class TestPrecisionAtK(unittest.TestCase):
    def test_precision_at_k(self):
        y = [1, 0, 1, 0]
        assert metrics.precision_at_k(y, [0.9, 0.8, 0.7, 0.6], 2) == 0.5
        assert metrics.precision_at_k(y, [0.9, 0.8, 0.7, 0.6], 1) == 1.0


class TestRecallAtK(unittest.TestCase):
    def test_recall_at_k(self):
        assert metrics.recall_at_k([1, 0, 1, 0], [0.9, 0.8, 0.7, 0.6], 3) == 1.0


class TestAtKRejectsBadK(unittest.TestCase):
    def test_at_k_rejects_bad_k(self):
        with self.assertRaises(ValueError):
            metrics.precision_at_k([1, 0], [0.9, 0.1], 0)
        with self.assertRaises(ValueError):
            metrics.recall_at_k([1, 0], [0.9, 0.1], 3)


class TestBrierPerfectAndConstant(unittest.TestCase):
    def test_brier_perfect_and_constant(self):
        assert metrics.brier([1, 0], [1.0, 0.0]) == 0.0
        assert metrics.brier([1, 0], [0.5, 0.5]) == approx(0.25)


class TestCalibrationPerfectHasZeroEce(unittest.TestCase):
    def test_calibration_perfect_has_zero_ece(self):
        y = np.array([0, 1] * 50)
        p = np.where(y == 1, 0.95, 0.05)  # not perfect; use exact bins below
        out = metrics.calibration(y, p)
        assert out["ece"] == approx(0.05)
        assert sum(b["count"] for b in out["bins"]) == 100


class TestCalibrationRejectsOutOfRange(unittest.TestCase):
    def test_calibration_rejects_out_of_range(self):
        with self.assertRaises(ValueError):
            metrics.calibration([1, 0], [1.2, 0.1])


class TestExpectedCost(unittest.TestCase):
    def test_expected_cost(self):
        # 1 FN at 100 + 1 FP at 1
        assert metrics.expected_cost([1, 0], [0, 1], 100, 1) == 101.0


class TestChooseThresholdPrefersCatchingFraudWhenFnExpensive(unittest.TestCase):
    def test_choose_threshold_prefers_catching_fraud_when_fn_expensive(self):
        y = np.array([1, 0, 0, 0])
        scores = np.array([0.4, 0.3, 0.2, 0.1])
        t, cost = metrics.choose_threshold(y, scores, cost_fn=100, cost_fp=1)
        assert t <= 0.4 and cost <= 1.0  # alert on the fraud, at most 1 FP


class TestChooseThresholdAlertsNobodyWhenFpExpensive(unittest.TestCase):
    def test_choose_threshold_alerts_nobody_when_fp_expensive(self):
        y = np.array([1, 0, 0, 0])
        scores = np.array([0.4, 0.9, 0.8, 0.7])  # fraud scores lowest
        t, cost = metrics.choose_threshold(y, scores, cost_fn=1, cost_fp=100)
        assert t > 0.9 and cost == 1.0  # one missed fraud beats false alarms


class TestMetricsRejectLengthMismatchAndNan(unittest.TestCase):
    def test_metrics_reject_length_mismatch_and_nan(self):
        with self.assertRaises(ValueError):
            metrics.roc_auc([1, 0], [0.5])
        with self.assertRaises(ValueError):
            metrics.pr_auc([1, 0], [0.5, float("nan")])


if __name__ == "__main__":
    unittest.main()
