import unittest

import numpy as np

from fraudscope import data


class TestGenerateShapeAndBinaryLabels(unittest.TestCase):
    def test_generate_shape_and_binary_labels(self):
        X, y = data.generate(n=1000, seed=1)
        assert X.shape == (1000, len(data.FEATURES))
        assert set(np.unique(y)) <= {0, 1}


class TestGenerateDeterministic(unittest.TestCase):
    def test_generate_deterministic(self):
        X1, y1 = data.generate(n=500, seed=7)
        X2, y2 = data.generate(n=500, seed=7)
        assert np.array_equal(X1, X2) and np.array_equal(y1, y2)


class TestGenerateDifferentSeedDiffers(unittest.TestCase):
    def test_generate_different_seed_differs(self):
        X1, _ = data.generate(n=500, seed=7)
        X2, _ = data.generate(n=500, seed=8)
        assert not np.array_equal(X1, X2)


class TestFraudRateIsLowButPresent(unittest.TestCase):
    def test_fraud_rate_is_low_but_present(self):
        _, y = data.generate(n=30_000, seed=42)
        assert 0.005 < y.mean() < 0.03


class TestGenerateRejectsNonpositiveN(unittest.TestCase):
    def test_generate_rejects_nonpositive_n(self):
        with self.assertRaises(ValueError):
            data.generate(n=0)


class TestBinaryFeaturesAreBinary(unittest.TestCase):
    def test_binary_features_are_binary(self):
        X, _ = data.generate(n=2000, seed=3)
        for col in (4, 5, 6):
            assert set(np.unique(X[:, col])) <= {0.0, 1.0}


class TestMerchantRiskInUnitInterval(unittest.TestCase):
    def test_merchant_risk_in_unit_interval(self):
        X, _ = data.generate(n=2000, seed=3)
        assert X[:, 3].min() >= 0.0 and X[:, 3].max() <= 1.0


class TestAmountRatioPositive(unittest.TestCase):
    def test_amount_ratio_positive(self):
        X, _ = data.generate(n=2000, seed=3)
        assert np.all(X[:, 1] > 0)


class TestTrueProbabilitiesInRangeAndRankFraudHigher(unittest.TestCase):
    def test_true_probabilities_in_range_and_rank_fraud_higher(self):
        X, y = data.generate(n=5000, seed=5)
        p = data.true_probabilities(X)
        assert np.all((p > 0) & (p < 1))
        assert p[y == 1].mean() > p[y == 0].mean()


class TestShiftedDistributionMovesFeatures(unittest.TestCase):
    def test_shifted_distribution_moves_features(self):
        X, _ = data.generate(n=20_000, seed=11)
        Xs, _ = data.generate(n=20_000, seed=11, shifted=True)
        assert Xs[:, 0].mean() < X[:, 0].mean()      # smaller amounts
        assert Xs[:, 5].mean() < X[:, 5].mean()      # fewer country mismatches
        assert Xs[:, 2].mean() > X[:, 2].mean()      # higher legit velocity


class TestStratifiedSplitSizesAndRates(unittest.TestCase):
    def test_stratified_split_sizes_and_rates(self):
        X, y = data.generate(n=10_000, seed=42)
        parts = data.stratified_split(X, y, seed=42)
        assert [len(p[1]) for p in parts] == [6000, 2000, 2000]
        for _, y_part in parts:
            assert abs(y_part.mean() - y.mean()) < 0.002


class TestStratifiedSplitCoversAllRowsOnce(unittest.TestCase):
    def test_stratified_split_covers_all_rows_once(self):
        X, y = data.generate(n=1000, seed=2)
        parts = data.stratified_split(X, y, seed=2)
        assert sum(len(p[1]) for p in parts) == 1000
        assert sum(p[1].sum() for p in parts) == y.sum()


class TestStratifiedSplitRejectsBadFractions(unittest.TestCase):
    def test_stratified_split_rejects_bad_fractions(self):
        X, y = data.generate(n=100, seed=2)
        with self.assertRaises(ValueError):
            data.stratified_split(X, y, fractions=(0.5, 0.4))


class TestTransformLogsAmountRatioOnly(unittest.TestCase):
    def test_transform_logs_amount_ratio_only(self):
        X, _ = data.generate(n=100, seed=2)
        Xt = data.transform(X)
        assert np.allclose(Xt[:, 1], np.log(X[:, 1]))
        assert np.array_equal(np.delete(Xt, 1, axis=1), np.delete(X, 1, axis=1))


class TestTransformRejectsNonpositiveRatio(unittest.TestCase):
    def test_transform_rejects_nonpositive_ratio(self):
        X, _ = data.generate(n=10, seed=2)
        X[0, 1] = 0.0
        with self.assertRaises(ValueError):
            data.transform(X)


def _row(**overrides):
    row = {f: 0.0 for f in data.FEATURES}
    row.update({"amount_ratio": 1.0, "merchant_risk": 0.5})
    row.update(overrides)
    return row


class TestRowsToMatrixOk(unittest.TestCase):
    def test_rows_to_matrix_ok(self):
        M = data.rows_to_matrix([_row(), _row(device_new=1)])
        assert M.shape == (2, len(data.FEATURES))


class TestRowsToMatrixMissingFeature(unittest.TestCase):
    def test_rows_to_matrix_missing_feature(self):
        row = _row()
        del row["velocity_1h"]
        with self.assertRaisesRegex(ValueError, "missing"):
            data.rows_to_matrix([row])


class TestRowsToMatrixUnknownFeature(unittest.TestCase):
    def test_rows_to_matrix_unknown_feature(self):
        with self.assertRaisesRegex(ValueError, "unknown"):
            data.rows_to_matrix([_row(extra=1.0)])


class TestRowsToMatrixRejectsNanAndBoolAndNonbinary(unittest.TestCase):
    def test_rows_to_matrix_rejects_nan_and_bool_and_nonbinary(self):
        with self.assertRaises(ValueError):
            data.rows_to_matrix([_row(amount_log=float("nan"))])
        with self.assertRaises(ValueError):
            data.rows_to_matrix([_row(device_new=True)])
        with self.assertRaises(ValueError):
            data.rows_to_matrix([_row(device_new=2)])


class TestRowsToMatrixRejectsOutOfRange(unittest.TestCase):
    def test_rows_to_matrix_rejects_out_of_range(self):
        with self.assertRaises(ValueError):
            data.rows_to_matrix([_row(merchant_risk=1.5)])
        with self.assertRaises(ValueError):
            data.rows_to_matrix([_row(amount_ratio=0.0)])
        with self.assertRaises(ValueError):
            data.rows_to_matrix([_row(velocity_1h=-1)])


if __name__ == "__main__":
    unittest.main()
