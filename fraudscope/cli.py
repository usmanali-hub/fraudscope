"""CLI: `benchmark` prints the full experiment as JSON; `score` trains the
deterministic weighted model and scores transactions from a JSON file."""

from __future__ import annotations

import argparse
import json
import sys

from . import data as data_mod
from .experiment import run_experiment
from .model import LogisticRegressionGD


def _train_weighted(seed: int = 42):
    X, y = data_mod.generate(seed=seed)
    (X_tr, y_tr), (X_va, y_va), _ = data_mod.stratified_split(X, y, seed=seed)
    model = LogisticRegressionGD(pos_weight="balanced").fit(
        data_mod.transform(X_tr), y_tr)
    from . import metrics
    from .experiment import COST_FN, COST_FP
    threshold, _ = metrics.choose_threshold(
        y_va, model.predict_proba(data_mod.transform(X_va)), COST_FN, COST_FP)
    return model, threshold


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="fraudscope")
    sub = parser.add_subparsers(dest="command", required=True)
    bench = sub.add_parser("benchmark", help="run the full experiment")
    bench.add_argument("--seed", type=int, default=42)
    bench.add_argument("--out", help="also write JSON results to this path")
    score = sub.add_parser("score", help="score transactions from a JSON file")
    score.add_argument("path", help="JSON file: list of feature objects")
    score.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    if args.command == "benchmark":
        results = run_experiment(seed=args.seed)
        text = json.dumps(results, indent=2)
        print(text)
        if args.out:
            with open(args.out, "w", encoding="utf-8") as fh:
                fh.write(text + "\n")
        return 0

    with open(args.path, encoding="utf-8") as fh:
        rows = json.load(fh)
    if not isinstance(rows, list):
        print("error: input must be a JSON list of feature objects", file=sys.stderr)
        return 1
    try:
        X = data_mod.rows_to_matrix(rows)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    model, threshold = _train_weighted(seed=args.seed)
    scores = model.predict_proba(data_mod.transform(X))
    print(json.dumps({
        "threshold": threshold,
        "note": "weighted-model scores are ranking scores, not calibrated "
                "probabilities (see README calibration section)",
        "results": [
            {"score": float(s), "alert": bool(s >= threshold)} for s in scores
        ],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
