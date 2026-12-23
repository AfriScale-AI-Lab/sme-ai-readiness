"""
Overlap between the two digital-maturity features and the label (Section 3.5.1,
Figure D1).

digital_proficiency and company_digital_use come from the same respondent as the
label, so part of what they predict is shared content. Reports:
  - Spearman rank correlations between the two features and each label sub-score,
    plus the composite
  - R^2 of a linear regression of the continuous composite on each feature alone,
    and on both together
  - normalised mutual information between each feature and the binary label (0-1)
"""
import numpy as np
import pandas as pd
from pathlib import Path
import scipy.stats as st
from sklearn.metrics import mutual_info_score
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import OrdinalEncoder

from paths import RESULTS_DIR as OUT, DATA_DIR, RAW_PATH

# Ordinal maps for the two self-rated columns.
# Actual values use descriptive phrases - match on the key ordinal word.
DIGITAL_PROF_ORDER = [
    ("very low", 0),
    ("low", 1),        # matches "Low (basic digital skills..."
    ("moderate", 2),
    ("high", 3),
    ("very high", 4),
]
COMPANY_USE_ORDER = [
    ("none", 0),
    ("just getting started", 1),
    ("developing", 2),
    ("established", 3),
    ("fully digital", 4),
]


def to_ordinal(series, ordered_keywords):
    """
    Map string category to integer based on which keyword appears (case-insensitive).
    Longer keywords are tried first to avoid 'low' matching 'very low'.
    """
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


def normalised_mi(x, y, bins=10):
    """Normalised MI between two vectors."""
    x = np.asarray(x)
    y = np.asarray(y)
    mask = ~(np.isnan(x) | np.isnan(y))
    x, y = x[mask], y[mask]
    if len(x) < 10:
        return np.nan
    # For continuous y, discretise
    if len(np.unique(y)) > 20:
        y_disc = np.digitize(y, np.quantile(y, np.linspace(0, 1, bins + 1)[1:-1]))
    else:
        y_disc = y.astype(int)
    if len(np.unique(x)) > 20:
        x_disc = np.digitize(x, np.quantile(x, np.linspace(0, 1, bins + 1)[1:-1]))
    else:
        x_disc = x.astype(int)
    mi = mutual_info_score(x_disc, y_disc)
    # Normalise by sqrt of entropies
    hx = mutual_info_score(x_disc, x_disc)
    hy = mutual_info_score(y_disc, y_disc)
    if hx == 0 or hy == 0:
        return np.nan
    return mi / np.sqrt(hx * hy)


def main():
    print("Loading data...")
    X = pd.read_parquet(DATA_DIR / "X.parquet")
    subs = pd.read_parquet(DATA_DIR / "subscores.parquet")
    y = pd.read_parquet(DATA_DIR / "y.parquet")["y"]

    # Peek at the values in the two key columns
    print("\ndigital_proficiency unique values:")
    print(X["digital_proficiency"].value_counts(dropna=False).head(10))
    print("\ncompany_digital_use unique values:")
    print(X["company_digital_use"].value_counts(dropna=False).head(10))

    # Convert to ordinal
    dp = to_ordinal(X["digital_proficiency"], DIGITAL_PROF_ORDER)
    cdu = to_ordinal(X["company_digital_use"], COMPANY_USE_ORDER)

    print(f"\ndigital_proficiency ordinal coverage: {dp.notna().mean():.1%}")
    print(f"company_digital_use ordinal coverage: {cdu.notna().mean():.1%}")

    # === Spearman correlations with all four sub-scores + composite ===
    label_cols = ["S_usage_n", "S_awareness_n", "S_perception_n", "S_self_n", "composite"]
    corr_rows = []
    for feat_name, feat in [("digital_proficiency", dp), ("company_digital_use", cdu)]:
        for label_name in label_cols:
            mask = feat.notna() & subs[label_name].notna()
            rho, p = st.spearmanr(feat[mask], subs.loc[mask, label_name])
            corr_rows.append({
                "Feature": feat_name,
                "Sub-score": label_name,
                "Spearman rho": rho,
                "p-value": p,
                "n": int(mask.sum()),
            })
    corr_df = pd.DataFrame(corr_rows)
    corr_df.to_csv(OUT / "a12_spearman_correlations.csv", index=False)

    print("\n" + "=" * 70)
    print("TABLE — Spearman correlations with label sub-scores")
    print("=" * 70)
    print(corr_df.to_string(index=False, float_format="{:.4f}".format))

    # === Single-feature R^2 onto continuous composite ===
    print("\n" + "=" * 70)
    print("TABLE — Single-feature R² onto continuous composite")
    print("=" * 70)
    r2_rows = []
    for feat_name, feat in [("digital_proficiency", dp), ("company_digital_use", cdu)]:
        mask = feat.notna()
        Xf = feat[mask].values.reshape(-1, 1)
        yf = subs.loc[mask, "composite"].values
        reg = LinearRegression().fit(Xf, yf)
        r2 = reg.score(Xf, yf)
        # Also for binary label
        yf_bin = y.loc[mask].values.astype(float)
        r2_bin = LinearRegression().fit(Xf, yf_bin).score(Xf, yf_bin)
        # NMI with binary label
        nmi_bin = normalised_mi(feat[mask].values, yf_bin)
        r2_rows.append({
            "Feature": feat_name,
            "R² (composite)": r2,
            "R² (binary label)": r2_bin,
            "NMI (binary label)": nmi_bin,
        })
        print(f"  {feat_name}:")
        print(f"    R² onto continuous composite = {r2:.4f}")
        print(f"    R² onto binary label         = {r2_bin:.4f}")
        print(f"    Normalised MI with binary    = {nmi_bin:.4f}")
    pd.DataFrame(r2_rows).to_csv(OUT / "a12_r2_nmi.csv", index=False)

    # === Combined single-feature explanation of composite ===
    print("\n" + "=" * 70)
    print("TABLE — Combined explanation (both dominant features)")
    print("=" * 70)
    mask = dp.notna() & cdu.notna()
    Xf = np.column_stack([dp[mask], cdu[mask]])
    yf = subs.loc[mask, "composite"].values
    reg = LinearRegression().fit(Xf, yf)
    r2_joint = reg.score(Xf, yf)
    print(f"  R² of composite regressed on both dominant features: {r2_joint:.4f}")
    print(f"  (Compare to sub-score-only R²s above)")

    with open(OUT / "a12_summary.txt", "w") as f:
        f.write(f"Joint R^2 of two dominant features onto continuous composite: {r2_joint:.4f}\n")

    print(f"\n[Saved] {OUT}/a12_spearman_correlations.csv")
    print(f"[Saved] {OUT}/a12_r2_nmi.csv")


if __name__ == "__main__":
    main()
