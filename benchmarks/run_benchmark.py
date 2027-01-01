"""Run the experiment and write benchmarks/results.json (deterministic)."""

import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from fraudscope.experiment import run_experiment  # noqa: E402

if __name__ == "__main__":
    results = run_experiment(seed=42)
    out = os.path.join(os.path.dirname(__file__), "results.json")
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)
        fh.write("\n")
    m = results["models"]
    print(f"fraud rate (test): {results['fraud_rates']['test']:.4f}")
    for name, vals in m.items():
        print(f"{name:38s} PR-AUC {vals['pr_auc']:.4f}  ROC-AUC "
              f"{vals['roc_auc']:.4f}  acc {vals['accuracy']:.4f}  "
              f"P {vals['precision']:.3f}  R {vals['recall']:.3f}  "
              f"cost {vals['cost']:.0f}")
    print(f"cost threshold (validation): "
          f"{results['cost_threshold_from_validation']:.3f}")
    print(f"wrote {out}")
