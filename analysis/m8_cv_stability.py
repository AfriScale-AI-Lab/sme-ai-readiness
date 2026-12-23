"""
Cross-validation stability (Section 4.7.4, Table 6).

5-fold stratified cross-validation on the Training partition, matching the
notebook's CV_EVAL = StratifiedKFold(n_splits=5, shuffle=True, random_state=42).
Model constructors are imported from m5_delong_leaderboard, so both tables describe
identical pipelines.
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score

from paths import RESULTS_DIR as OUT, DATA_DIR, SPEC, RANDOM_STATE
from m5_delong_leaderboard import (
    make_knn, make_lgb, make_rf, make_et, make_hgb, make_svm, make_stack,
)


def main():
    X = pd.read_parquet(DATA_DIR / "X.parquet")
    y = pd.read_parquet(DATA_DIR / "y.parquet")["y"]

    # Same three-way split as every other script; CV runs on Training only.
    X_tv, X_test, y_tv, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y,
    )
    X_train, X_cv, y_train, y_cv = train_test_split(
        X_tv, y_tv, test_size=0.25, random_state=RANDOM_STATE, stratify=y_tv,
    )
    print(f"[SPEC = {SPEC}]  Train: {len(X_train):,}  CV: {len(X_cv):,}  "
          f"Test: {len(X_test):,}\n")

    cv_eval = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    base = {
        "k-NN": make_knn(), "LightGBM": make_lgb(), "Random Forest": make_rf(),
        "Extra Trees": make_et(), "HistGradientBoosting": make_hgb(),
        "SVM-RBF": make_svm(),
    }
    models = dict(base)
    models["Stacking Ensemble"] = make_stack(
        *(base[n] for n in ["k-NN", "LightGBM", "Random Forest",
                            "Extra Trees", "HistGradientBoosting", "SVM-RBF"]))

    rows = []
    for name, model in models.items():
        scores = cross_val_score(model, X_train, y_train, cv=cv_eval,
                                 scoring="roc_auc", n_jobs=-1)
        rows.append({"Model": name, "Mean ROC-AUC": scores.mean(),
                     "Std": scores.std(), "Min": scores.min(), "Max": scores.max()})
        print(f"  {name:>22} : {scores.mean():.4f} +/- {scores.std():.4f}   "
              f"[{scores.min():.4f}, {scores.max():.4f}]")

    df = pd.DataFrame(rows).sort_values("Mean ROC-AUC", ascending=False)
    df.to_csv(OUT / "m8_cv_stability.csv", index=False)
    print(f"\n[Saved] {OUT}/m8_cv_stability.csv")


if __name__ == "__main__":
    main()
