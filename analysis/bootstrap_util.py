"""
The bootstrap used by every script that reports a confidence interval, so that all
intervals share one replicate count (2,000) and one seed.

Also defines the sign convention for DeLong comparisons, so that a positive
delta always accompanies a positive z:

    delta = AUC_A - AUC_B   and   z = (AUC_A - AUC_B) / se

Callers pass the higher-AUC model or feature set as A, so both quantities are
positive and read as "how much better A is than B".
"""
import numpy as np
from sklearn.metrics import roc_auc_score

N_BOOTSTRAP = 2000
BOOTSTRAP_SEED = 42
CI_LEVEL = 0.95


def bootstrap_ci(scorer, y_true, y_pred, n_boot=N_BOOTSTRAP,
                 seed=BOOTSTRAP_SEED, ci=CI_LEVEL):
    """
    Percentile bootstrap CI for any metric.

    Returns (mean, lo, hi). Replicates on which the metric is undefined, for
    example a resample containing a single class, are dropped.
    """
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    n = len(y_true)
    scores = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        try:
            scores[i] = scorer(y_true[idx], y_pred[idx])
        except Exception:
            scores[i] = np.nan
    scores = scores[~np.isnan(scores)]
    lo = np.percentile(scores, (1 - ci) / 2 * 100)
    hi = np.percentile(scores, (1 + ci) / 2 * 100)
    return scores.mean(), lo, hi


def bootstrap_ci_auc(y_true, y_score, n_boot=N_BOOTSTRAP,
                     seed=BOOTSTRAP_SEED, ci=CI_LEVEL):
    """ROC-AUC convenience wrapper. Returns (mean, lo, hi)."""
    return bootstrap_ci(roc_auc_score, y_true, y_score,
                        n_boot=n_boot, seed=seed, ci=ci)
