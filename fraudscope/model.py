"""Logistic regression from scratch: standardisation + full-batch gradient
descent on (optionally class-weighted) log loss, numpy only.

Class weighting multiplies the loss contribution of positive examples by
``pos_weight``. ``pos_weight="balanced"`` sets it to n_negative / n_positive
on the training set. Weighting moves the effective decision threshold and
systematically inflates predicted probabilities, so a weighted model's
outputs are scores, not calibrated probabilities (measured in the benchmark).
"""

from __future__ import annotations

import numpy as np


def sigmoid(z):
    """Numerically stable sigmoid."""
    z = np.asarray(z, dtype=float)
    out = np.empty_like(z)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    exp_z = np.exp(z[~pos])
    out[~pos] = exp_z / (1.0 + exp_z)
    return out


class Standardizer:
    """Per-feature mean/std fitted on training data only."""

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        self.mean_ = X.mean(axis=0)
        std = X.std(axis=0)
        self.std_ = np.where(std == 0.0, 1.0, std)  # constant feature: no-op
        return self

    def transform(self, X):
        return (np.asarray(X, dtype=float) - self.mean_) / self.std_

    def fit_transform(self, X):
        return self.fit(X).transform(X)


class LogisticRegressionGD:
    def __init__(self, lr: float = 0.5, epochs: int = 600, l2: float = 1e-4,
                 pos_weight=None):
        if lr <= 0 or epochs <= 0 or l2 < 0:
            raise ValueError("lr/epochs must be positive, l2 >= 0")
        if pos_weight is not None and pos_weight != "balanced" and pos_weight <= 0:
            raise ValueError("pos_weight must be positive, 'balanced', or None")
        self.lr, self.epochs, self.l2, self.pos_weight = lr, epochs, l2, pos_weight

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        if X.ndim != 2 or len(X) != len(y):
            raise ValueError("X must be 2D and match y length")
        if set(np.unique(y)) - {0.0, 1.0}:
            raise ValueError("y must be binary 0/1")
        n_pos = float(y.sum())
        n_neg = float(len(y) - n_pos)
        if n_pos == 0 or n_neg == 0:
            raise ValueError("training data needs both classes")
        if self.pos_weight == "balanced":
            w_pos = n_neg / n_pos
        elif self.pos_weight is None:
            w_pos = 1.0
        else:
            w_pos = float(self.pos_weight)
        self.pos_weight_ = w_pos
        sample_w = np.where(y == 1.0, w_pos, 1.0)

        self.scaler_ = Standardizer().fit(X)
        Xs = self.scaler_.transform(X)
        d = X.shape[1]
        self.coef_ = np.zeros(d)
        # Start the intercept at the (weighted) log-odds of the base rate so
        # early epochs are not spent just finding the prevalence.
        self.intercept_ = float(np.log((w_pos * n_pos) / n_neg))
        self.loss_history_ = []
        w_sum = sample_w.sum()
        for _ in range(self.epochs):
            p = sigmoid(Xs @ self.coef_ + self.intercept_)
            err = (p - y) * sample_w
            grad_w = Xs.T @ err / w_sum + self.l2 * self.coef_
            grad_b = err.sum() / w_sum
            self.coef_ -= self.lr * grad_w
            self.intercept_ -= self.lr * grad_b
            eps = 1e-12
            loss = -np.sum(sample_w * (y * np.log(p + eps)
                                        + (1 - y) * np.log(1 - p + eps))) / w_sum
            loss += 0.5 * self.l2 * float(self.coef_ @ self.coef_)
            self.loss_history_.append(float(loss))
        return self

    def predict_proba(self, X):
        Xs = self.scaler_.transform(np.asarray(X, dtype=float))
        return sigmoid(Xs @ self.coef_ + self.intercept_)

    def predict(self, X, threshold: float = 0.5):
        return (self.predict_proba(X) >= threshold).astype(int)


def rule_scores(X):
    """Simple hand-written rule baseline, as a ranking score.

    Points for velocity, amount anomaly, new device, country mismatch, and
    merchant risk. Deliberately the kind of rule a team might ship before a
    model exists; it is a baseline, not a competitor tuned on test data.
    Columns follow data.FEATURES order.
    """
    X = np.asarray(X, dtype=float)
    score = (
        (X[:, 2] >= 4) * 2.0          # velocity_1h
        + (X[:, 2] >= 2) * 1.0
        + (X[:, 1] >= 3.0) * 2.0      # amount_ratio
        + (X[:, 1] >= 1.5) * 1.0
        + X[:, 4] * 1.5               # device_new
        + X[:, 5] * 2.0               # country_mismatch
        + (X[:, 3] >= 0.6) * 1.0      # merchant_risk
        + X[:, 6] * 0.5               # hour_night
    )
    return score


def rule_predict(X, threshold: float = 4.0):
    return (rule_scores(X) >= threshold).astype(int)
