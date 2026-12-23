"""
Learning curves (Section 4.7.5, Figure 15).

The SVM is built with probability=False here. Scoring on roc_auc uses
decision_function when predict_proba is unavailable, which gives identical
rankings and therefore identical AUC, at a fraction of the cost of Platt
scaling at every training size.
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, learning_curve, StratifiedKFold
from sklearn.svm import SVC

from paths import RESULTS_DIR as OUT, DATA_DIR, SPEC, RANDOM_STATE
from m5_delong_leaderboard import (
    make_pipe, make_knn, make_lgb, make_rf, make_et, make_hgb, make_stack, make_svm,
)

TRAIN_SIZES = np.array([0.2, 0.4, 0.6, 0.8, 1.0])
N_FOLDS = 3


def make_svm_fast():
    return make_pipe(
        SVC(C=0.1, gamma=0.01, kernel="rbf", probability=False,
            class_weight="balanced", random_state=RANDOM_STATE),
        scaler=True,
    )


def main():
    X = pd.read_parquet(DATA_DIR / "X.parquet")
    y = pd.read_parquet(DATA_DIR / "y.parquet")["y"]
    X_tv, _, y_tv, _ = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y)
    X_tr, _, y_tr, _ = train_test_split(
        X_tv, y_tv, test_size=0.25, random_state=RANDOM_STATE, stratify=y_tv)
    print(f"[SPEC = {SPEC}]  learning curves on {len(X_tr):,} training rows\n")

    base = {"k-NN": make_knn(), "LightGBM": make_lgb(), "Random Forest": make_rf(),
            "Extra Trees": make_et(), "HistGradientBoosting": make_hgb(),
            "SVM-RBF": make_svm_fast()}
    models = dict(base)
    models["Stacking Ensemble"] = make_stack(
        make_knn(), make_lgb(), make_rf(), make_et(), make_hgb(), make_svm())

    cv = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    rows = []
    for name, model in models.items():
        sizes, train_sc, val_sc = learning_curve(
            model, X_tr, y_tr, train_sizes=TRAIN_SIZES, cv=cv,
            scoring="roc_auc", n_jobs=-1, shuffle=True,
            random_state=RANDOM_STATE)
        for s, tr, va in zip(sizes, train_sc, val_sc):
            rows.append({"Model": name, "n_train": int(s),
                         "train_auc": tr.mean(), "train_std": tr.std(),
                         "val_auc": va.mean(), "val_std": va.std()})
        print(f"  {name:>22}  train {train_sc.mean(axis=1)[-1]:.4f}  "
              f"val {val_sc.mean(axis=1)[-1]:.4f}  "
              f"gap {train_sc.mean(axis=1)[-1] - val_sc.mean(axis=1)[-1]:+.4f}")

    pd.DataFrame(rows).to_csv(OUT / "m12_learning_curves.csv", index=False)
    print(f"\n[Saved] {OUT}/m12_learning_curves.csv")


if __name__ == "__main__":
    main()
