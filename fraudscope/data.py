"""Seeded synthetic transaction generator.

The data is synthetic. There are no real transactions anywhere in this repo.

Features are drawn from simple independent distributions, then each transaction
is labelled fraud with probability sigmoid(latent score), where the latent
score is a logistic rule with known coefficients (``TRUE_COEFFICIENTS``) plus
one interaction term (new device AND country mismatch). The intercept is set
so the fraud rate lands around 1-2%: imbalanced enough that accuracy is
nearly meaningless, which is the point of the exercise.

``shifted=True`` simulates concept/population drift: fraudsters adapt (lower
amounts, lower velocity, lower-risk merchants, fewer country mismatches) while
legitimate behaviour also moves a little. The labelling rule itself is
unchanged; the feature distribution moves, so a model trained on the original
distribution is evaluated off-distribution.
"""

from __future__ import annotations

import numpy as np

FEATURES = [
    "amount_log",          # log transaction amount
    "amount_ratio",        # amount / cardholder's typical amount
    "velocity_1h",         # transactions on this card in the last hour
    "merchant_risk",       # 0..1 merchant risk score
    "device_new",          # 1 if device not seen before
    "country_mismatch",    # 1 if transaction country != card country
    "hour_night",          # 1 if 00:00-05:00 local
    "account_age_log",     # log account age in days
    "time_since_last_log", # log minutes since previous transaction
]

# Coefficients of the labelling rule, in FEATURES order. The rule is applied
# to centred features (see _latent_score), so these are not directly the
# weights a model on raw features should recover, but signs should match.
TRUE_COEFFICIENTS = np.array([0.72, 0.88, 0.61, 2.56, 1.44, 1.92, 0.80, -0.40, -0.29])
TRUE_INTERCEPT = -7.4
INTERACTION_DEVICE_COUNTRY = 1.28

_CENTRES = np.array([3.8, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 6.5, 5.0])


def _draw_features(rng: np.random.Generator, n: int, shifted: bool) -> np.ndarray:
    if shifted:
        amount_log = rng.normal(3.55, 1.0, n)          # smaller amounts
        amount_ratio = np.exp(rng.normal(-0.15, 0.7, n))
        velocity = np.minimum(rng.poisson(1.45, n), 12)  # legit velocity up
        merchant_risk = rng.beta(2.2, 5.0, n)
        device_new = rng.binomial(1, 0.16, n)           # more new devices
        country_mismatch = rng.binomial(1, 0.035, n)    # fewer mismatches
        hour_night = rng.binomial(1, 0.15, n)
        account_age_log = rng.normal(6.35, 1.0, n)
        time_since_last_log = rng.normal(4.8, 1.5, n)
    else:
        amount_log = rng.normal(3.8, 1.0, n)
        amount_ratio = np.exp(rng.normal(0.0, 0.7, n))
        velocity = np.minimum(rng.poisson(1.2, n), 12)
        merchant_risk = rng.beta(2.0, 5.0, n)
        device_new = rng.binomial(1, 0.12, n)
        country_mismatch = rng.binomial(1, 0.05, n)
        hour_night = rng.binomial(1, 0.18, n)
        account_age_log = rng.normal(6.5, 1.0, n)
        time_since_last_log = rng.normal(5.0, 1.5, n)
    amount_ratio = np.clip(amount_ratio, 0.01, 50.0)
    return np.column_stack([
        amount_log, amount_ratio, velocity.astype(float), merchant_risk,
        device_new.astype(float), country_mismatch.astype(float),
        hour_night.astype(float), account_age_log, time_since_last_log,
    ])


def _latent_score(X: np.ndarray) -> np.ndarray:
    centred = X.copy()
    centred[:, 1] = np.log(X[:, 1])  # rule uses log amount_ratio
    centred = centred - _CENTRES
    score = TRUE_INTERCEPT + centred @ TRUE_COEFFICIENTS
    score = score + INTERACTION_DEVICE_COUNTRY * X[:, 4] * X[:, 5]
    return score


def true_probabilities(X: np.ndarray) -> np.ndarray:
    """Fraud probability under the known labelling rule (oracle)."""
    z = _latent_score(np.asarray(X, dtype=float))
    return 1.0 / (1.0 + np.exp(-z))


def generate(n: int = 30_000, seed: int = 42, shifted: bool = False):
    """Return (X, y) with X shape (n, len(FEATURES)), y in {0, 1}."""
    if n <= 0:
        raise ValueError("n must be positive")
    rng = np.random.default_rng(seed)
    X = _draw_features(rng, n, shifted)
    p = true_probabilities(X)
    y = (rng.random(n) < p).astype(int)
    return X, y


def stratified_split(X, y, fractions=(0.6, 0.2, 0.2), seed: int = 42):
    """Split into len(fractions) parts preserving the fraud rate in each.

    Returns a list of (X_part, y_part). Deterministic for a given seed.
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=int)
    if len(X) != len(y):
        raise ValueError("X and y length mismatch")
    if abs(sum(fractions) - 1.0) > 1e-9 or any(f <= 0 for f in fractions):
        raise ValueError("fractions must be positive and sum to 1")
    rng = np.random.default_rng(seed)
    parts_idx = [[] for _ in fractions]
    for cls in np.unique(y):
        idx = np.flatnonzero(y == cls)
        idx = idx[rng.permutation(len(idx))]
        cuts = np.cumsum([round(f * len(idx)) for f in fractions[:-1]])
        for part, chunk in enumerate(np.split(idx, cuts)):
            parts_idx[part].extend(chunk.tolist())
    out = []
    for idx in parts_idx:
        idx = np.array(sorted(idx), dtype=int)
        out.append((X[idx], y[idx]))
    return out


def transform(X):
    """Feature preparation for the model: log amount_ratio.

    amount_ratio is lognormal and heavy-tailed; on the log scale it is
    roughly normal and the labelling rule is linear in it. Everything else
    passes through unchanged. The rule baseline uses raw features.
    """
    X = np.array(X, dtype=float, copy=True)
    if np.any(X[:, 1] <= 0):
        raise ValueError("amount_ratio must be positive")
    X[:, 1] = np.log(X[:, 1])
    return X


def rows_to_matrix(rows):
    """Validate a list of feature dicts and return a float matrix.

    Rejects missing/unknown features, non-numeric, NaN/inf, and non-binary
    values for the binary features. Raises ValueError with the row index.
    """
    binary = {"device_new", "country_mismatch", "hour_night"}
    matrix = []
    for i, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError(f"row {i}: expected an object of features")
        missing = [f for f in FEATURES if f not in row]
        unknown = [k for k in row if k not in FEATURES]
        if missing:
            raise ValueError(f"row {i}: missing features {missing}")
        if unknown:
            raise ValueError(f"row {i}: unknown features {unknown}")
        values = []
        for f in FEATURES:
            v = row[f]
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                raise ValueError(f"row {i}: {f} must be a number")
            v = float(v)
            if not np.isfinite(v):
                raise ValueError(f"row {i}: {f} must be finite")
            if f in binary and v not in (0.0, 1.0):
                raise ValueError(f"row {i}: {f} must be 0 or 1")
            if f == "merchant_risk" and not (0.0 <= v <= 1.0):
                raise ValueError(f"row {i}: merchant_risk must be in [0, 1]")
            if f == "amount_ratio" and v <= 0:
                raise ValueError(f"row {i}: amount_ratio must be positive")
            if f == "velocity_1h" and v < 0:
                raise ValueError(f"row {i}: velocity_1h must be >= 0")
            values.append(v)
        matrix.append(values)
    return np.array(matrix, dtype=float).reshape(len(rows), len(FEATURES))
