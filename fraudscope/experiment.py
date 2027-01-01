"""End-to-end experiment: baselines next to every model number.

Protocol (fixed before looking at test results):
- 30,000 synthetic transactions, seed 42, stratified 60/20/20
  train/validation/test.
- Thresholds are chosen on validation only (cost minimisation); the test
  set is touched once per reported number.
- Costs: a missed fraud costs 100 units, a false alarm (analyst review)
  costs 1 unit. Sensitivity to that ratio is reported, not hidden.
- A shifted-distribution test set (seed 123, same size as test) measures
  what happens when the feature distribution moves.
"""

from __future__ import annotations

import numpy as np

from . import data as data_mod
from . import metrics
from .model import LogisticRegressionGD, rule_predict, rule_scores

COST_FN = 100.0
COST_FP = 1.0
REVIEW_KS = (50, 100, 200)


def _evaluate(y, scores, pred):
    out = {
        "pr_auc": metrics.pr_auc(y, scores),
        "roc_auc": metrics.roc_auc(y, scores),
        "accuracy": metrics.accuracy(y, pred),
        "alert_rate": float(np.mean(pred)),
        "cost": metrics.expected_cost(y, pred, COST_FN, COST_FP),
        **metrics.precision_recall_f1(y, pred),
    }
    for k in REVIEW_KS:
        out[f"precision_at_{k}"] = metrics.precision_at_k(y, scores, k)
        out[f"recall_at_{k}"] = metrics.recall_at_k(y, scores, k)
    return out


def run_experiment(n: int = 30_000, seed: int = 42) -> dict:
    X, y = data_mod.generate(n=n, seed=seed)
    (X_tr, y_tr), (X_va, y_va), (X_te, y_te) = data_mod.stratified_split(
        X, y, seed=seed)
    X_tr_t = data_mod.transform(X_tr)
    X_va_t = data_mod.transform(X_va)
    X_te_t = data_mod.transform(X_te)

    unweighted = LogisticRegressionGD(pos_weight=None).fit(X_tr_t, y_tr)
    weighted = LogisticRegressionGD(pos_weight="balanced").fit(X_tr_t, y_tr)

    p_va_w = weighted.predict_proba(X_va_t)
    p_te_u = unweighted.predict_proba(X_te_t)
    p_te_w = weighted.predict_proba(X_te_t)
    cost_threshold, val_cost = metrics.choose_threshold(
        y_va, p_va_w, COST_FN, COST_FP)

    prevalence = float(y_tr.mean())
    models = {
        # Always-legit: scores everyone at train prevalence, alerts nobody.
        "majority_always_legit": _evaluate(
            y_te, np.full(len(y_te), prevalence), np.zeros(len(y_te), dtype=int)),
        "rule_baseline": _evaluate(
            y_te, rule_scores(X_te).astype(float), rule_predict(X_te)),
        "logreg_unweighted_at_0.5": _evaluate(
            y_te, p_te_u, (p_te_u >= 0.5).astype(int)),
        "logreg_weighted_at_0.5": _evaluate(
            y_te, p_te_w, (p_te_w >= 0.5).astype(int)),
        "logreg_weighted_at_cost_threshold": _evaluate(
            y_te, p_te_w, (p_te_w >= cost_threshold).astype(int)),
        # Oracle: the true labelling-rule probabilities. An upper bound no
        # model can beat in expectation; shows how much signal is left.
        "oracle_true_probabilities": _evaluate(
            y_te, data_mod.true_probabilities(X_te),
            (data_mod.true_probabilities(X_te) >= 0.5).astype(int)),
    }

    # Calibration: unweighted vs weighted. Weighting should visibly inflate.
    calib = {}
    for name, p in (("unweighted", p_te_u), ("weighted", p_te_w)):
        c = metrics.calibration(y_te, p, n_bins=10)
        calib[name] = {"ece": c["ece"], "brier": metrics.brier(y_te, p),
                       "mean_predicted": float(p.mean()), "bins": c["bins"]}

    # Cost-ratio sensitivity: threshold chosen on validation per ratio,
    # evaluated on test. Shows the threshold is a cost decision.
    sensitivity = []
    for ratio in (10, 25, 50, 100, 250, 500):
        t, _ = metrics.choose_threshold(y_va, p_va_w, float(ratio), COST_FP)
        pred = (p_te_w >= t).astype(int)
        prf = metrics.precision_recall_f1(y_te, pred)
        sensitivity.append({
            "cost_fn": ratio, "cost_fp": COST_FP, "threshold": t,
            "test_precision": prf["precision"], "test_recall": prf["recall"],
            "test_alerts": int(pred.sum()),
            "test_cost_at_that_ratio": metrics.expected_cost(
                y_te, pred, float(ratio), COST_FP),
        })

    # Threshold sensitivity at fixed points (weighted model, test set).
    threshold_table = []
    for t in (0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9):
        pred = (p_te_w >= t).astype(int)
        prf = metrics.precision_recall_f1(y_te, pred)
        threshold_table.append({
            "threshold": t, "precision": prf["precision"],
            "recall": prf["recall"], "f1": prf["f1"],
            "alerts": int(pred.sum()),
            "cost": metrics.expected_cost(y_te, pred, COST_FN, COST_FP),
        })

    # Shifted distribution: same model, moved world.
    X_sh, y_sh = data_mod.generate(n=len(y_te), seed=123, shifted=True)
    p_sh = weighted.predict_proba(data_mod.transform(X_sh))
    shifted = {
        "n": int(len(y_sh)), "fraud_rate": float(y_sh.mean()),
        "at_cost_threshold": _evaluate(
            y_sh, p_sh, (p_sh >= cost_threshold).astype(int)),
        "ece": metrics.calibration(y_sh, p_sh)["ece"],
        "brier": metrics.brier(y_sh, p_sh),
        "mean_predicted": float(p_sh.mean()),
    }

    return {
        "seed": seed, "n": n,
        "split_sizes": {"train": int(len(y_tr)), "validation": int(len(y_va)),
                        "test": int(len(y_te))},
        "fraud_rates": {"train": float(y_tr.mean()),
                        "validation": float(y_va.mean()),
                        "test": float(y_te.mean())},
        "test_fraud_count": int(y_te.sum()),
        "cost_fn": COST_FN, "cost_fp": COST_FP,
        "pos_weight_balanced": weighted.pos_weight_,
        "cost_threshold_from_validation": cost_threshold,
        "validation_cost_at_threshold": val_cost,
        "models": models,
        "calibration": calib,
        "cost_sensitivity": sensitivity,
        "threshold_table_weighted": threshold_table,
        "shifted_distribution": shifted,
        "coefficients": {
            "features": data_mod.FEATURES,
            "unweighted": unweighted.coef_.tolist(),
            "weighted": weighted.coef_.tolist(),
            "unweighted_intercept": unweighted.intercept_,
            "weighted_intercept": weighted.intercept_,
            "true_rule_coefficients": data_mod.TRUE_COEFFICIENTS.tolist(),
        },
        "training_loss": {
            "unweighted_first": unweighted.loss_history_[0],
            "unweighted_last": unweighted.loss_history_[-1],
            "weighted_first": weighted.loss_history_[0],
            "weighted_last": weighted.loss_history_[-1],
        },
    }
