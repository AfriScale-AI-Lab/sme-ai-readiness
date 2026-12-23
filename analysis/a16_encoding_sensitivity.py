"""
Target-encoding smoothing sensitivity (Appendix A, Table A2).

Every model uses the category_encoders defaults for both smoothing parameters.
This matters most for state, which has the highest cardinality and the smallest
cells.

category_encoders.TargetEncoder blends each category's own mean with the global
prior using a sigmoid weight

    w(n) = expit((n - min_samples_leaf) / smoothing)
    encoded = prior * (1 - w) + category_mean * w

so min_samples_leaf sets the count at which a category is trusted half as much as
the prior, and smoothing sets how sharply trust changes around that point. Small
smoothing gives a near-step function (little shrinkage); large smoothing shrinks
small cells hard toward the prior.

This script reports the defaults in force, the shrinkage they imply for the
smallest state cells, and Test ROC-AUC across a grid of both parameters.
"""
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from category_encoders import TargetEncoder
import lightgbm as lgb

from paths import RESULTS_DIR as OUT, DATA_DIR, SPEC, RANDOM_STATE
from bootstrap_util import bootstrap_ci_auc

LGB_PARAMS = dict(
    n_estimators=100, learning_rate=0.03, num_leaves=15, max_depth=-1,
    objective="binary", class_weight="balanced",
    random_state=RANDOM_STATE, verbose=-1, n_jobs=-1,
)

CAT_COLS = ["sector", "how_long", "state", "employees", "revenue",
            "ownership_type", "digital_proficiency", "company_digital_use"]

SMOOTHING_GRID = [1, 5, 10, 20, 50]
MIN_LEAF_GRID = [1, 20, 50]
DEFAULT_MIN_LEAF, DEFAULT_SMOOTHING = 20, 10


def main():
    X = pd.read_parquet(DATA_DIR / "X.parquet")
    y = pd.read_parquet(DATA_DIR / "y.parquet")["y"]

    X_tv, X_test, y_tv, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y)
    X_train, X_cv, y_train, y_cv = train_test_split(
        X_tv, y_tv, test_size=0.25, random_state=RANDOM_STATE, stratify=y_tv)
    X_fit = pd.concat([X_train, X_cv])
    y_fit = pd.concat([y_train, y_cv])

    print(f"Target-encoding smoothing sensitivity  [SPEC = {SPEC}]")
    print("=" * 74)
    print(f"  Defaults in force: min_samples_leaf = {DEFAULT_MIN_LEAF}, "
          f"smoothing = {DEFAULT_SMOOTHING}")

    # ── What the defaults imply for the smallest cells the encoder sees ──────
    counts = X_fit["state"].value_counts()
    print(f"\n  state: {counts.size} levels in the fitting sample")
    print(f"  cell sizes: min {counts.min()}, median {int(counts.median())}, "
          f"max {counts.max()}")
    rows = []
    for label, n in [("smallest state cell", counts.min()),
                     ("median state cell", int(counts.median())),
                     ("largest state cell", counts.max())]:
        w = expit((n - DEFAULT_MIN_LEAF) / DEFAULT_SMOOTHING)
        print(f"    {label:<22} n = {n:>4}   weight on own mean = {w:6.1%}   "
              f"weight on prior = {1-w:6.1%}")
        rows.append({"Cell": label, "n": int(n), "weight_own_mean": w,
                     "weight_prior": 1 - w})
    pd.DataFrame(rows).to_csv(OUT / "a16_state_shrinkage.csv", index=False)

    # ── Sensitivity grid ────────────────────────────────────────────────────
    print(f"\n  Refitting LightGBM across the parameter grid")
    print("=" * 74)
    results = []
    for min_leaf in MIN_LEAF_GRID:
        for smoothing in SMOOTHING_GRID:
            pipe = Pipeline([
                ("encoder", TargetEncoder(cols=CAT_COLS,
                                          min_samples_leaf=min_leaf,
                                          smoothing=smoothing)),
                ("imputer", SimpleImputer(strategy="median")),
                ("clf", lgb.LGBMClassifier(**LGB_PARAMS)),
            ])
            pipe.fit(X_fit, y_fit)
            prob = pipe.predict_proba(X_test)[:, 1]
            auc = roc_auc_score(y_test, prob)
            _, lo, hi = bootstrap_ci_auc(y_test, prob)
            is_default = (min_leaf == DEFAULT_MIN_LEAF
                          and smoothing == DEFAULT_SMOOTHING)
            results.append({
                "min_samples_leaf": min_leaf, "smoothing": smoothing,
                "Test ROC-AUC": auc, "95% CI lower": lo, "95% CI upper": hi,
                "is_default": is_default,
            })
            print(f"    min_samples_leaf = {min_leaf:>2}  smoothing = {smoothing:>2}   "
                  f"AUC = {auc:.4f}  [{lo:.4f}, {hi:.4f}]"
                  f"{'   <- default' if is_default else ''}")

    df = pd.DataFrame(results)
    df.to_csv(OUT / "encoding_sensitivity.csv", index=False)

    base = df.loc[df["is_default"], "Test ROC-AUC"].iloc[0]
    spread = df["Test ROC-AUC"].max() - df["Test ROC-AUC"].min()
    ci_width = (df.loc[df["is_default"], "95% CI upper"].iloc[0]
                - df.loc[df["is_default"], "95% CI lower"].iloc[0])
    worst = df.loc[(df["Test ROC-AUC"] - base).abs().idxmax()]

    print("\n" + "=" * 74)
    print(f"  Default AUC                      : {base:.4f}")
    print(f"  Range across the whole grid      : {spread:.4f}")
    print(f"  Width of the default 95% CI      : {ci_width:.4f}")
    print(f"  Largest deviation from default   : {worst['Test ROC-AUC'] - base:+.4f} "
          f"(min_samples_leaf = {int(worst['min_samples_leaf'])}, "
          f"smoothing = {int(worst['smoothing'])})")
    if spread > ci_width:
        print("\n  MATERIALLY SENSITIVE: the spread induced by the encoding "
              "parameters exceeds the sampling uncertainty of a single fit.")
    else:
        print("\n  NOT MATERIALLY SENSITIVE: every configuration lies well inside "
              "the confidence interval of the default fit.")

    print(f"\n[Saved] {OUT}/encoding_sensitivity.csv")
    print(f"[Saved] {OUT}/a16_state_shrinkage.csv")


if __name__ == "__main__":
    main()
