"""
Weighting sensitivity (Appendix E.1, Table E1), threshold sensitivity and a
continuous formulation (Appendix E.2, Table E2, Figure E1), on the Test partition.
a28_repeated_cv_sensitivity.py repeats all three over repeated cross-validation.

Weighting schemes:
  (a) unit weights (used in the paper)
  (b) PCA first-component weights
  (c) standardised equal-variance weights (z-score each sub-score, then sum)

Thresholds:
  (a) median (used in the paper)
  (b) tertile extremes: top third against bottom third, middle dropped
  (c) 40th percentile
  (d) 60th percentile

Also fits a regression model to the continuous composite, to check that the
conclusions do not depend on dichotomising it. Reports R^2 and MAE with bootstrap
CIs.
"""
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score, r2_score, mean_absolute_error
from sklearn.decomposition import PCA
from category_encoders import TargetEncoder
import lightgbm as lgb

RANDOM_STATE = 42
from paths import RESULTS_DIR as OUT, DATA_DIR, RAW_PATH
from bootstrap_util import bootstrap_ci

LGB_CLF_PARAMS = dict(
    n_estimators=100, learning_rate=0.03, num_leaves=15, max_depth=-1,
    objective="binary", class_weight="balanced",
    random_state=RANDOM_STATE, verbose=-1, n_jobs=-1,
)

LGB_REG_PARAMS = dict(
    n_estimators=100, learning_rate=0.03, num_leaves=15, max_depth=-1,
    objective="regression", random_state=RANDOM_STATE, verbose=-1, n_jobs=-1,
)

CAT_COLS = [
    "sector", "how_long", "state", "employees", "revenue",
    "ownership_type", "digital_proficiency", "company_digital_use",
]


def build_clf_pipe():
    return Pipeline([
        ("encoder", TargetEncoder(cols=CAT_COLS)),
        ("imputer", SimpleImputer(strategy="median")),
        ("clf", lgb.LGBMClassifier(**LGB_CLF_PARAMS)),
    ])


def build_reg_pipe():
    return Pipeline([
        ("encoder", TargetEncoder(cols=CAT_COLS)),
        ("imputer", SimpleImputer(strategy="median")),
        ("reg", lgb.LGBMRegressor(**LGB_REG_PARAMS)),
    ])


def fit_and_eval_classifier(X, y):
    X_tv, X_test, y_tv, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y,
    )
    X_train, X_cv, y_train, y_cv = train_test_split(
        X_tv, y_tv, test_size=0.25, random_state=RANDOM_STATE, stratify=y_tv,
    )
    X_fit = pd.concat([X_train, X_cv])
    y_fit = pd.concat([y_train, y_cv])
    pipe = build_clf_pipe()
    pipe.fit(X_fit, y_fit)
    y_prob = pipe.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, y_prob)
    mean, lo, hi = bootstrap_ci(roc_auc_score, y_test.values, y_prob)
    return auc, lo, hi


def main():
    print("Loading data...")
    X = pd.read_parquet(DATA_DIR / "X.parquet")
    subs = pd.read_parquet(DATA_DIR / "subscores.parquet")
    sub_cols = ["S_usage_n", "S_awareness_n", "S_perception_n", "S_self_n"]

    # ══════════════════════════════════════════════════════════════════
    # ANALYSIS 2.3 — WEIGHTING SENSITIVITY
    # ══════════════════════════════════════════════════════════════════
    print("\n" + "=" * 70)
    print("ANALYSIS 2.3 — Weighting sensitivity")
    print("=" * 70)

    weighting_variants = {}

    # (a) Unit weights (current)
    comp_unit = subs[sub_cols].sum(axis=1)
    weighting_variants["Unit weights (current)"] = comp_unit

    # (b) PCA first-component weights
    pca = PCA(n_components=1)
    pca.fit(subs[sub_cols].values)
    pca_weights = pca.components_[0]
    # Ensure positive orientation (higher components should mean higher readiness)
    if pca_weights.sum() < 0:
        pca_weights = -pca_weights
    print(f"\n  PCA first-component weights:")
    for c, w in zip(sub_cols, pca_weights):
        print(f"    {c:>18}: {w:+.3f}")
    print(f"  Explained variance: {pca.explained_variance_ratio_[0]:.1%}")
    comp_pca = subs[sub_cols].values @ pca_weights
    weighting_variants["PCA first-component"] = pd.Series(comp_pca, index=subs.index)

    # (c) Standardised (z-score each sub-score then sum)
    std = subs[sub_cols].copy()
    for c in sub_cols:
        std[c] = (std[c] - std[c].mean()) / std[c].std()
    comp_std = std.sum(axis=1)
    weighting_variants["Standardised equal-var"] = comp_std

    weighting_results = []
    for name, comp in weighting_variants.items():
        thr = comp.median()
        y = (comp >= thr).astype(np.int8)
        auc, lo, hi = fit_and_eval_classifier(X, y)
        weighting_results.append({
            "Weighting": name,
            "Class balance %High": y.mean(),
            "Test ROC-AUC": auc,
            "95% CI lower": lo,
            "95% CI upper": hi,
        })
        print(f"\n  {name}: %High = {y.mean():.1%}, "
              f"Test ROC-AUC = {auc:.4f}  [{lo:.4f}, {hi:.4f}]")

    df_w = pd.DataFrame(weighting_results)
    df_w.to_csv(OUT / "a23_weighting_sensitivity.csv", index=False)

    # Rank correlation of label vectors across schemes (Spearman)
    print("\n  Rank correlation of composite scores across weighting schemes:")
    variant_scores = pd.DataFrame({k: v for k, v in weighting_variants.items()})
    print(variant_scores.corr(method="spearman").round(4).to_string())

    # ══════════════════════════════════════════════════════════════════
    # ANALYSIS 2.4 — THRESHOLD SENSITIVITY
    # ══════════════════════════════════════════════════════════════════
    print("\n" + "=" * 70)
    print("ANALYSIS 2.4 — Threshold sensitivity")
    print("=" * 70)
    comp_unit = subs[sub_cols].sum(axis=1)

    threshold_variants = {
        "Median (current)": (comp_unit >= comp_unit.median()).astype(np.int8),
        "40th percentile": (comp_unit >= comp_unit.quantile(0.40)).astype(np.int8),
        "60th percentile": (comp_unit >= comp_unit.quantile(0.60)).astype(np.int8),
    }

    # Tertile extremes: keep only bottom-third (0) and top-third (1), drop middle
    q33 = comp_unit.quantile(1/3)
    q67 = comp_unit.quantile(2/3)
    tertile_mask = (comp_unit <= q33) | (comp_unit >= q67)
    y_tertile = pd.Series(
        np.where(comp_unit >= q67, 1, 0), index=comp_unit.index, dtype=np.int8
    )[tertile_mask]

    threshold_results = []
    for name, y in threshold_variants.items():
        auc, lo, hi = fit_and_eval_classifier(X, y)
        threshold_results.append({
            "Threshold scheme": name,
            "n samples": len(y),
            "% High": y.mean(),
            "Test ROC-AUC": auc,
            "95% CI lower": lo,
            "95% CI upper": hi,
        })
        print(f"\n  {name}: n = {len(y):,}, %High = {y.mean():.1%}, "
              f"AUC = {auc:.4f}  [{lo:.4f}, {hi:.4f}]")

    # Tertile extremes needs subsetted X too
    X_tert = X.loc[tertile_mask]
    auc_t, lo_t, hi_t = fit_and_eval_classifier(X_tert, y_tertile)
    threshold_results.append({
        "Threshold scheme": "Tertile extremes",
        "n samples": len(y_tertile),
        "% High": y_tertile.mean(),
        "Test ROC-AUC": auc_t,
        "95% CI lower": lo_t,
        "95% CI upper": hi_t,
    })
    print(f"\n  Tertile extremes (bot 1/3 vs top 1/3, middle dropped): "
          f"n = {len(y_tertile):,}, %High = {y_tertile.mean():.1%}, "
          f"AUC = {auc_t:.4f}  [{lo_t:.4f}, {hi_t:.4f}]")

    df_t = pd.DataFrame(threshold_results)
    df_t.to_csv(OUT / "a24_threshold_sensitivity.csv", index=False)

    # ══════════════════════════════════════════════════════════════════
    # ANALYSIS 2.4b — CONTINUOUS REGRESSION FORMULATION
    # ══════════════════════════════════════════════════════════════════
    print("\n" + "=" * 70)
    print("ANALYSIS 2.4b — Continuous regression on composite score")
    print("=" * 70)

    y_cont = comp_unit.copy()
    X_tv, X_test, y_tv, y_test = train_test_split(
        X, y_cont, test_size=0.20, random_state=RANDOM_STATE,
    )
    X_train, X_cv, y_train, y_cv = train_test_split(
        X_tv, y_tv, test_size=0.25, random_state=RANDOM_STATE,
    )
    X_fit = pd.concat([X_train, X_cv])
    y_fit = pd.concat([y_train, y_cv])

    reg_pipe = build_reg_pipe()
    reg_pipe.fit(X_fit, y_fit)
    y_pred = reg_pipe.predict(X_test)

    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    r2_m, r2_lo, r2_hi = bootstrap_ci(r2_score, y_test.values, y_pred)
    mae_m, mae_lo, mae_hi = bootstrap_ci(mean_absolute_error, y_test.values, y_pred)

    print(f"\n  Continuous composite score prediction (LightGBM regression):")
    print(f"    R²  = {r2:.4f}  [{r2_lo:.4f}, {r2_hi:.4f}]")
    print(f"    MAE = {mae:.4f}  [{mae_lo:.4f}, {mae_hi:.4f}]")
    print(f"    Composite range: {y_cont.min():.2f} - {y_cont.max():.2f}, mean = {y_cont.mean():.2f}")

    with open(OUT / "a24_regression.txt", "w") as f:
        f.write(f"Continuous regression on composite score:\n")
        f.write(f"  R^2 = {r2:.4f}  [{r2_lo:.4f}, {r2_hi:.4f}]\n")
        f.write(f"  MAE = {mae:.4f}  [{mae_lo:.4f}, {mae_hi:.4f}]\n")

    print(f"\n[Saved] {OUT}/a23_weighting_sensitivity.csv")
    print(f"[Saved] {OUT}/a24_threshold_sensitivity.csv")
    print(f"[Saved] {OUT}/a24_regression.txt")


if __name__ == "__main__":
    main()
