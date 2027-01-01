"""fraudscope: fraud detection on imbalanced synthetic data.

Logistic regression from scratch (numpy only), class weighting, cost-sensitive
threshold choice on a validation split, calibration checks, and baselines
next to every number. The data is synthetic; see fraudscope/data.py.
"""

from .data import FEATURES, generate, stratified_split, transform
from .experiment import run_experiment
from .model import LogisticRegressionGD

__all__ = ["FEATURES", "generate", "stratified_split", "transform",
           "run_experiment", "LogisticRegressionGD"]
__version__ = "0.1.0"
