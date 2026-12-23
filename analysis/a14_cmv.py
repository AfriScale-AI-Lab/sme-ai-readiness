"""
Common-method-variance checks (Section 4.6).

digital_proficiency, company_digital_use and the label sub-scores are all
self-reports from one respondent, so they may share method variance. Runs:
  (a) Harman's single-factor test: an unrotated PCA of all self-report measures.
      A first component above 50% of the variance is the conventional warning sign.
  (b) A partial-correlation check that uses S_usage, the least subjective
      sub-score, as a stand-in marker. The paper reports only (a), because the
      survey contains no suitable marker variable (Section 4.6).
"""
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.decomposition import PCA
import scipy.stats as st

from paths import RESULTS_DIR as OUT, DATA_DIR, RAW_PATH


DIGITAL_PROF_ORDER = [
    ("very low", 0), ("low", 1), ("moderate", 2), ("high", 3), ("very high", 4),
]
COMPANY_USE_ORDER = [
    ("none", 0), ("just getting started", 1), ("developing", 2),
    ("established", 3), ("fully digital", 4),
]


def to_ordinal(series, ordered_keywords):
    kw_sorted = sorted(ordered_keywords, key=lambda t: -len(t[0]))

    def _map(x):
        if pd.isna(x):
            return np.nan
        s = str(x).lower()
        for kw, val in kw_sorted:
            if s.startswith(kw) or f" {kw}" in s or kw + " " in s:
                return val
        return np.nan
    return series.map(_map).astype(float)


def main():
    print("Loading data...")
    X = pd.read_parquet(DATA_DIR / "X.parquet")
    subs = pd.read_parquet(DATA_DIR / "subscores.parquet")

    dp = to_ordinal(X["digital_proficiency"], DIGITAL_PROF_ORDER)
    cdu = to_ordinal(X["company_digital_use"], COMPANY_USE_ORDER)

    # ── Harman's single-factor test ──
    # Include all self-report items: dp, cdu, and the four sub-scores
    self_report_items = pd.DataFrame({
        "digital_proficiency": dp,
        "company_digital_use": cdu,
        "S_usage_n": subs["S_usage_n"],
        "S_awareness_n": subs["S_awareness_n"],
        "S_perception_n": subs["S_perception_n"],
        "S_self_n": subs["S_self_n"],
    })
    # Only complete rows
    complete = self_report_items.dropna()
    print(f"\nComplete-row sample for Harman: n = {len(complete):,}")

    # Standardise
    z = (complete - complete.mean()) / complete.std()

    pca = PCA(n_components=len(z.columns))
    pca.fit(z.values)

    print("\n" + "=" * 60)
    print("Harman's Single-Factor Test")
    print("=" * 60)
    print(f"  Number of self-report items: {len(z.columns)}")
    print(f"  Explained variance ratios:")
    for i, r in enumerate(pca.explained_variance_ratio_, 1):
        print(f"    Component {i}: {r:.1%}")
    total_first = pca.explained_variance_ratio_[0]
    print(f"\n  First component explains {total_first:.1%} of total variance.")
    if total_first > 0.50:
        print(f"  ⚠️  CMV concern: > 50% threshold exceeded.")
    else:
        print(f"  ✓ Below 50% threshold — CMV unlikely to be a serious concern.")

    print(f"\n  Component 1 loadings:")
    loadings = pd.Series(pca.components_[0], index=z.columns).sort_values()
    print(loadings.to_string(float_format="{:+.3f}".format))

    # ── Correlation matrix of self-report items ──
    print("\n" + "=" * 60)
    print("Correlation matrix — all self-report items")
    print("=" * 60)
    corr_mat = complete.corr(method="spearman")
    print(corr_mat.round(3).to_string())
    corr_mat.to_csv(OUT / "a14_selfreport_correlation.csv")

    # ── Marker-variable check ──
    # Use S_usage_n as marker (it is countable/objective-ish behaviour)
    # Check whether dp-cdu correlation stays high after residualising both on S_usage
    print("\n" + "=" * 60)
    print("Marker-variable check")
    print("=" * 60)
    marker = complete["S_usage_n"]

    # dp residualised on marker
    from sklearn.linear_model import LinearRegression

    def residualise(y, x):
        reg = LinearRegression().fit(x.values.reshape(-1, 1), y.values)
        return y.values - reg.predict(x.values.reshape(-1, 1))

    dp_res = residualise(complete["digital_proficiency"], marker)
    cdu_res = residualise(complete["company_digital_use"], marker)
    sself_res = residualise(complete["S_self_n"], marker)

    print(f"  Raw corr(digital_proficiency, S_self_n): "
          f"{complete['digital_proficiency'].corr(complete['S_self_n']):+.3f}")
    print(f"  Partial corr (S_usage removed): "
          f"{np.corrcoef(dp_res, sself_res)[0,1]:+.3f}")

    print(f"\n  Raw corr(company_digital_use, S_self_n): "
          f"{complete['company_digital_use'].corr(complete['S_self_n']):+.3f}")
    print(f"  Partial corr (S_usage removed): "
          f"{np.corrcoef(cdu_res, sself_res)[0,1]:+.3f}")

    print(f"\n  Raw corr(digital_proficiency, company_digital_use): "
          f"{complete['digital_proficiency'].corr(complete['company_digital_use']):+.3f}")
    print(f"  Partial corr (S_usage removed): "
          f"{np.corrcoef(dp_res, cdu_res)[0,1]:+.3f}")

    with open(OUT / "a14_harman.txt", "w") as f:
        f.write("Harman's Single-Factor Test\n")
        f.write("=" * 60 + "\n")
        f.write(f"First component variance: {total_first:.1%}\n")
        f.write(f"CMV concern: {'YES' if total_first > 0.5 else 'NO'}\n\n")
        f.write("Component 1 loadings:\n")
        f.write(loadings.to_string() + "\n")

    print(f"\n[Saved] {OUT}/a14_harman.txt")
    print(f"[Saved] {OUT}/a14_selfreport_correlation.csv")


if __name__ == "__main__":
    main()
