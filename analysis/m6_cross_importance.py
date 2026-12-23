"""
Permutation importance across model families (Section 4.5.4, Figure 11).

SHAP values are computed for LightGBM only. Permutation importance works with any
classifier, so it checks whether the feature ranking also holds for other families:
  - k-NN               (proximity-based)
  - Random Forest      (bagged trees)
  - LightGBM           (boosted trees), the reference
  - SVM-RBF            (kernel-based)
"""
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.inspection import permutation_importance
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.metrics import roc_auc_score
from category_encoders import TargetEncoder
import lightgbm as lgb

RANDOM_STATE = 42
from paths import RESULTS_DIR as OUT, DATA_DIR, RAW_PATH

CAT_COLS = [
    "sector", "how_long", "state", "employees", "revenue",
    "ownership_type", "digital_proficiency", "company_digital_use",
]


def make_pipe(clf, scaler=False):
    steps = [
        ("encoder", TargetEncoder(cols=CAT_COLS)),
        ("imputer", SimpleImputer(strategy="median")),
    ]
    if scaler:
        steps.append(("scaler", StandardScaler()))
    steps.append(("clf", clf))
    return Pipeline(steps)


def main():
    X = pd.read_parquet(DATA_DIR / "X.parquet")
    y = pd.read_parquet(DATA_DIR / "y.parquet")["y"]

    X_tv, X_test, y_tv, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y,
    )
    X_train, X_cv, y_train, y_cv = train_test_split(
        X_tv, y_tv, test_size=0.25, random_state=RANDOM_STATE, stratify=y_tv,
    )
    X_fit = pd.concat([X_train, X_cv])
    y_fit = pd.concat([y_train, y_cv])
    print(f"Fit: {len(X_fit):,}, Test: {len(X_test):,}\n")

    models = {
        "k-NN": make_pipe(
            KNeighborsClassifier(n_neighbors=75, metric="manhattan", weights="uniform", n_jobs=-1),
            scaler=True,
        ),
        "Random Forest": make_pipe(
            RandomForestClassifier(
                n_estimators=200, max_depth=5, min_samples_split=2, max_features="sqrt",
                class_weight="balanced", random_state=RANDOM_STATE, n_jobs=1,
            )
        ),
        "LightGBM": make_pipe(
            lgb.LGBMClassifier(
                n_estimators=100, learning_rate=0.03, num_leaves=15, max_depth=-1,
                objective="binary", class_weight="balanced",
                random_state=RANDOM_STATE, verbose=-1, n_jobs=1,
            )
        ),
        "SVM-RBF": make_pipe(
            SVC(C=0.1, gamma=0.01, kernel="rbf", probability=True,
                class_weight="balanced", random_state=RANDOM_STATE),
            scaler=True,
        ),
    }

    imp_all = {}
    print("Computing permutation importance for each model...\n")
    for name, pipe in models.items():
        pipe.fit(X_fit, y_fit)
        auc = roc_auc_score(y_test, pipe.predict_proba(X_test)[:, 1])
        print(f"  {name} (test AUC = {auc:.4f}): running permutation importance...")
        result = permutation_importance(
            pipe, X_test, y_test,
            n_repeats=15, scoring="roc_auc",
            random_state=RANDOM_STATE, n_jobs=-1,
        )
        imp_all[name] = pd.Series(
            result.importances_mean, index=X_test.columns
        ).sort_values(ascending=False)

    # Build comparison table
    imp_df = pd.DataFrame(imp_all)
    imp_df.to_csv(OUT / "m6_permutation_importance.csv")

    print("\n" + "=" * 80)
    print("PERMUTATION IMPORTANCE (mean drop in ROC-AUC when feature is shuffled)")
    print("=" * 80)
    print(imp_df.round(4).to_string())

    # Rank correlations
    print("\n" + "=" * 60)
    print("Spearman rank correlation of feature importance across models")
    print("=" * 60)
    ranks = imp_df.rank(ascending=False)
    corr = ranks.corr(method="spearman")
    print(corr.round(3).to_string())
    corr.to_csv(OUT / "m6_rank_correlation.csv")

    mean_off_diag = (corr.values[np.triu_indices_from(corr.values, k=1)]).mean()
    print(f"\n  Mean off-diagonal Spearman rank corr: {mean_off_diag:.3f}")
    if mean_off_diag > 0.85:
        print("  ✓ Importance rankings transfer strongly across model families.")
    elif mean_off_diag > 0.60:
        print("  ~ Importance rankings largely transfer, with some divergence.")
    else:
        print("  ⚠ Importance rankings diverge across models.")


if __name__ == "__main__":
    main()
