"""
SHAP values for LightGBM (Section 4.5, Figures 6, 7, D2 and D3) and the meta-learner's
coefficients (Section 4.8, Figure D9).

Outputs
  m10_shap_global.csv       mean |SHAP| per feature
  m10_shap_baseline.csv     the model baseline (expected log-odds)
  m10_shap_dependence.csv   mean SHAP by category level, for the leading features
  m10_shap_cases.csv        per-feature contributions for the two extreme cases
  m10_meta_coefficients.csv stacking meta-learner logistic-regression weights
"""
import numpy as np
import pandas as pd
import shap
from sklearn.model_selection import train_test_split

from paths import RESULTS_DIR as OUT, DATA_DIR, SPEC, RANDOM_STATE
from m5_delong_leaderboard import (
    make_knn, make_lgb, make_rf, make_et, make_hgb, make_svm, make_stack,
)

BASE_ORDER = ["knn", "lgb", "rf", "et", "hgb", "svm"]
BASE_LABEL = {"knn": "k-NN", "lgb": "LightGBM", "rf": "Random Forest",
              "et": "Extra Trees", "hgb": "HistGradientBoosting", "svm": "SVM-RBF"}


def main():
    X = pd.read_parquet(DATA_DIR / "X.parquet")
    y = pd.read_parquet(DATA_DIR / "y.parquet")["y"]

    X_tv, X_test, y_tv, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y)
    X_train, X_cv, y_train, y_cv = train_test_split(
        X_tv, y_tv, test_size=0.25, random_state=RANDOM_STATE, stratify=y_tv)
    X_fit = pd.concat([X_train, X_cv])
    y_fit = pd.concat([y_train, y_cv])
    print(f"[SPEC = {SPEC}]  Fit: {len(X_fit):,}  Test: {len(X_test):,}\n")

    # ── SHAP on LightGBM ─────────────────────────────────────────────────────
    pipe = make_lgb()
    pipe.fit(X_fit, y_fit)

    # Push the test set through the pre-processing steps so the explainer sees
    # exactly what the booster sees.
    Z = X_test
    for name, step in pipe.steps[:-1]:
        Z = step.transform(Z)
    Z = pd.DataFrame(np.asarray(Z), columns=X_test.columns, index=X_test.index)

    clf = pipe.named_steps["clf"]
    explainer = shap.TreeExplainer(clf)
    sv = explainer.shap_values(Z)
    if isinstance(sv, list):          # older shap returns one array per class
        sv = sv[1]
    sv = np.asarray(sv)
    if sv.ndim == 3:                  # (n, features, classes)
        sv = sv[:, :, 1]
    base = explainer.expected_value
    base = float(np.ravel(base)[-1])

    mean_abs = pd.Series(np.abs(sv).mean(axis=0),
                         index=X_test.columns).sort_values(ascending=False)
    print("Global SHAP importance (mean |SHAP|)")
    print("=" * 52)
    for k, v in mean_abs.items():
        print(f"  {k:<22} {v:.4f}")
    print(f"\n  Model baseline E[f(X)] (log-odds): {base:+.4f}")
    print(f"  Implied prior probability        : {1/(1+np.exp(-base)):.4f}")

    out = mean_abs.rename("mean_abs_shap").to_frame()
    out["rank"] = range(1, len(out) + 1)
    out.to_csv(OUT / "m10_shap_global.csv")
    pd.DataFrame([{"expected_value_logodds": base,
                   "implied_prior_probability": 1 / (1 + np.exp(-base))}]
                 ).to_csv(OUT / "m10_shap_baseline.csv", index=False)

    # ── Dependence: mean SHAP by original category level ─────────────────────
    rows = []
    for feat in mean_abs.index[:4]:
        s = pd.Series(sv[:, X_test.columns.get_loc(feat)], index=X_test.index)
        for level, grp in s.groupby(X_test[feat].astype(str)):
            rows.append({"Feature": feat, "Level": level, "n": len(grp),
                         "mean_shap": grp.mean(), "min_shap": grp.min(),
                         "max_shap": grp.max()})
    dep = pd.DataFrame(rows)
    dep.to_csv(OUT / "m10_shap_dependence.csv", index=False)
    print("\nDependence, leading features (mean SHAP by level)")
    print("=" * 52)
    for feat in dep["Feature"].unique():
        sub = dep[dep.Feature == feat].sort_values("mean_shap")
        print(f"  {feat}:")
        for _, r in sub.iterrows():
            print(f"     {str(r['Level'])[:44]:<46} n={int(r['n']):>4}  "
                  f"{r['mean_shap']:+.3f}")

    # ── The two most confident cases ─────────────────────────────────────────
    proba = pipe.predict_proba(X_test)[:, 1]
    hi, lo = int(np.argmax(proba)), int(np.argmin(proba))
    case_rows = []
    for tag, pos in [("most confident High", hi), ("most confident Low", lo)]:
        print(f"\n{tag}: P = {proba[pos]:.4f}")
        contrib = pd.Series(sv[pos], index=X_test.columns).sort_values(
            key=np.abs, ascending=False)
        for feat, val in contrib.items():
            case_rows.append({"Case": tag, "P": proba[pos], "Feature": feat,
                              "Level": X_test.iloc[pos][feat],
                              "shap": val})
            if abs(val) > 0.01:
                print(f"     {feat:<22} {str(X_test.iloc[pos][feat])[:30]:<32} "
                      f"{val:+.3f}")
    pd.DataFrame(case_rows).to_csv(OUT / "m10_shap_cases.csv", index=False)

    # ── Stacking meta-learner coefficients ───────────────────────────────────
    print("\nFitting stacking ensemble for meta-learner coefficients...")
    base_models = {"knn": make_knn(), "lgb": make_lgb(), "rf": make_rf(),
                   "et": make_et(), "hgb": make_hgb(), "svm": make_svm()}
    stack = make_stack(*(base_models[k] for k in BASE_ORDER))
    stack.fit(X_fit, y_fit)
    meta_lr = stack.final_estimator_.named_steps["meta_lr"]
    coefs = pd.Series(meta_lr.coef_.ravel(),
                      index=[BASE_LABEL[k] for k in BASE_ORDER])
    print("\nMeta-learner logistic-regression coefficients")
    print("=" * 52)
    for k, v in coefs.sort_values(ascending=False).items():
        print(f"  {k:<22} {v:+.4f}")
    print(f"  {'intercept':<22} {meta_lr.intercept_[0]:+.4f}")
    coefs.rename("coefficient").to_frame().to_csv(OUT / "m10_meta_coefficients.csv")

    print(f"\n[Saved] {OUT}/m10_shap_global.csv")
    print(f"[Saved] {OUT}/m10_shap_dependence.csv")
    print(f"[Saved] {OUT}/m10_shap_cases.csv")
    print(f"[Saved] {OUT}/m10_meta_coefficients.csv")


if __name__ == "__main__":
    main()
