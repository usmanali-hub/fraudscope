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


from fraudscope import data, metrics
from fraudscope.model import LogisticRegressionGD, Standardizer, rule_predict, rule_scores, sigmoid


def _toy(n=4000, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 3))
    p = sigmoid(X @ np.array([1.5, -1.0, 0.0]) - 2.0)
    y = (rng.random(n) < p).astype(int)
    return X, y


class TestSigmoidExtremesAreStable(unittest.TestCase):
    def test_sigmoid_extremes_are_stable(self):
        out = sigmoid(np.array([-1000.0, 0.0, 1000.0]))
        assert out[0] == 0.0 and out[1] == 0.5 and out[2] == 1.0
        assert np.all(np.isfinite(out))


class TestStandardizerZeroMeanUnitStd(unittest.TestCase):
    def test_standardizer_zero_mean_unit_std(self):
        X = np.array([[1.0, 10.0], [3.0, 20.0], [5.0, 30.0]])
        Xt = Standardizer().fit_transform(X)
        assert np.allclose(Xt.mean(axis=0), 0.0)
        assert np.allclose(Xt.std(axis=0), 1.0)


class TestStandardizerConstantFeatureIsNoop(unittest.TestCase):
    def test_standardizer_constant_feature_is_noop(self):
        X = np.array([[1.0, 7.0], [2.0, 7.0], [3.0, 7.0]])
        Xt = Standardizer().fit_transform(X)
        assert np.allclose(Xt[:, 1], 0.0)


class TestLossDecreases(unittest.TestCase):
    def test_loss_decreases(self):
        X, y = _toy()
        model = LogisticRegressionGD(epochs=200).fit(X, y)
        assert model.loss_history_[-1] < model.loss_history_[0]


class TestRecoversCoefficientSigns(unittest.TestCase):
    def test_recovers_coefficient_signs(self):
        X, y = _toy()
        model = LogisticRegressionGD().fit(X, y)
        assert model.coef_[0] > 0 and model.coef_[1] < 0
        assert abs(model.coef_[2]) < abs(model.coef_[0])


class TestPredictProbaInUnitInterval(unittest.TestCase):
    def test_predict_proba_in_unit_interval(self):
        X, y = _toy()
        model = LogisticRegressionGD().fit(X, y)
        p = model.predict_proba(X)
        assert np.all((p >= 0) & (p <= 1))


class TestBeatsMajorityPrAucOnSyntheticFraud(unittest.TestCase):
    def test_beats_majority_pr_auc_on_synthetic_fraud(self):
        X, y = data.generate(n=15_000, seed=42)
        (X_tr, y_tr), _, (X_te, y_te) = data.stratified_split(X, y, seed=42)
        model = LogisticRegressionGD().fit(data.transform(X_tr), y_tr)
        p = model.predict_proba(data.transform(X_te))
        assert metrics.pr_auc(y_te, p) > 5 * y_te.mean()
        assert metrics.roc_auc(y_te, p) > 0.8


class TestBalancedWeightEqualsClassRatio(unittest.TestCase):
    def test_balanced_weight_equals_class_ratio(self):
        X, y = _toy()
        model = LogisticRegressionGD(pos_weight="balanced", epochs=5).fit(X, y)
        assert model.pos_weight_ == approx((len(y) - y.sum()) / y.sum())


class TestWeightingRaisesMeanScoreAndRecallAtHalf(unittest.TestCase):
    def test_weighting_raises_mean_score_and_recall_at_half(self):
        X, y = data.generate(n=15_000, seed=42)
        (X_tr, y_tr), _, (X_te, y_te) = data.stratified_split(X, y, seed=42)
        plain = LogisticRegressionGD().fit(data.transform(X_tr), y_tr)
        weighted = LogisticRegressionGD(pos_weight="balanced").fit(
            data.transform(X_tr), y_tr)
        p_plain = plain.predict_proba(data.transform(X_te))
        p_weighted = weighted.predict_proba(data.transform(X_te))
        assert p_weighted.mean() > p_plain.mean()
        r_plain = metrics.precision_recall_f1(y_te, (p_plain >= 0.5).astype(int))["recall"]
        r_weighted = metrics.precision_recall_f1(
            y_te, (p_weighted >= 0.5).astype(int))["recall"]
        assert r_weighted > r_plain


class TestWeightingWorsensCalibration(unittest.TestCase):
    def test_weighting_worsens_calibration(self):
        X, y = data.generate(n=15_000, seed=42)
        (X_tr, y_tr), _, (X_te, y_te) = data.stratified_split(X, y, seed=42)
        plain = LogisticRegressionGD().fit(data.transform(X_tr), y_tr)
        weighted = LogisticRegressionGD(pos_weight="balanced").fit(
            data.transform(X_tr), y_tr)
        ece_plain = metrics.calibration(
            y_te, plain.predict_proba(data.transform(X_te)))["ece"]
        ece_weighted = metrics.calibration(
            y_te, weighted.predict_proba(data.transform(X_te)))["ece"]
        assert ece_weighted > 5 * ece_plain


class TestFitRejectsSingleClassAndBadLabels(unittest.TestCase):
    def test_fit_rejects_single_class_and_bad_labels(self):
        with self.assertRaises(ValueError):
            LogisticRegressionGD().fit(np.zeros((10, 2)), np.zeros(10, dtype=int))
        with self.assertRaises(ValueError):
            LogisticRegressionGD().fit(np.zeros((10, 2)), np.array([0, 2] * 5))


class TestConstructorRejectsBadHyperparameters(unittest.TestCase):
    def test_constructor_rejects_bad_hyperparameters(self):
        with self.assertRaises(ValueError):
            LogisticRegressionGD(lr=0)
        with self.assertRaises(ValueError):
            LogisticRegressionGD(pos_weight=-1)


class TestPredictThresholdParameter(unittest.TestCase):
    def test_predict_threshold_parameter(self):
        X, y = _toy()
        model = LogisticRegressionGD().fit(X, y)
        assert model.predict(X, threshold=0.99).sum() <= model.predict(X, threshold=0.01).sum()


class TestRuleScoresFlagObviousFraudPattern(unittest.TestCase):
    def test_rule_scores_flag_obvious_fraud_pattern(self):
        X, _ = data.generate(n=100, seed=1)
        X[0] = [5.5, 6.0, 6, 0.9, 1, 1, 1, 5.0, 2.0]   # every red flag
        X[1] = [3.5, 1.0, 0, 0.1, 0, 0, 0, 7.0, 6.0]   # clean
        scores = rule_scores(X)
        assert scores[0] > scores[1]
        assert rule_predict(X)[0] == 1 and rule_predict(X)[1] == 0


class TestDeterministicTraining(unittest.TestCase):
    def test_deterministic_training(self):
        X, y = _toy()
        a = LogisticRegressionGD(epochs=50).fit(X, y)
        b = LogisticRegressionGD(epochs=50).fit(X, y)
        assert np.array_equal(a.coef_, b.coef_) and a.intercept_ == b.intercept_


if __name__ == "__main__":
    unittest.main()
