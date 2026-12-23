"""
Diagnostics for a formative index (Section 3.4.1).

The paper treats the readiness composite as formative. Reflective criteria (alpha,
omega, factor structure) do not apply to it; the diagnostics that do are:

  1. Collinearity among the formative indicators (variance inflation factors).
     High collinearity would mean the sub-dimensions duplicate one another's
     content rather than covering distinct facets.
  2. Indicator validity against an external criterion: each indicator should
     relate to a variable outside the index that the construct is expected to
     predict (Diamantopoulos & Winklhofer, 2001). The two anchors are the same
     ones used for convergent validity in a25: areas currently using AI and
     barriers reported. Each is correlated with each sub-dimension, and a
     MIMIC-style regression of each anchor on all four sub-dimensions gives the
     unique contribution of each.

The anchors are rebuilt with exactly the logic of a25_m4_validity.py; as a
consistency check the script reproduces a25's composite-anchor correlations
before reporting anything new.
"""
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import spearmanr

from paths import RESULTS_DIR as OUT, DATA_DIR, RAW_PATH, SPEC

SUBS = ["S_usage_n", "S_awareness_n", "S_perception_n", "S_self_n"]


def find_col(df, substring, must_also_contain=None):
    for c in df.columns:
        if substring.lower() in c.lower():
            if must_also_contain and not all(x.lower() in c.lower() for x in must_also_contain):
                continue
            return c
    return None


def build_anchor(df, parent, index):
    """Count of non-empty sub-columns of a multi-select question (a25 logic, verbatim)."""
    parent_idx = df.columns.get_loc(parent)
    if isinstance(parent_idx, np.ndarray):
        parent_idx = int(np.where(parent_idx)[0][0])
    end_idx = parent_idx + 1
    while end_idx < len(df.columns):
        next_col = str(df.columns[end_idx])
        if "?" in next_col and next_col != parent:
            break
        end_idx += 1
        if end_idx - parent_idx > 15:
            break
    sub_cols_raw = list(df.columns[parent_idx:end_idx])
    count = sum(df[c].notna().astype(int) for c in sub_cols_raw)
    return count.loc[index]


def vif_table(frame):
    """VIF_j = 1 / (1 - R^2_j), from regressing each indicator on the others."""
    rows = []
    for col in frame.columns:
        others = frame.drop(columns=col)
        fit = sm.OLS(frame[col], sm.add_constant(others)).fit()
        rows.append({"indicator": col, "R2_on_others": fit.rsquared, "VIF": 1.0 / (1.0 - fit.rsquared)})
    return pd.DataFrame(rows)


def main():
    subs = pd.read_parquet(DATA_DIR / "subscores.parquet")
    df = pd.read_excel(RAW_PATH, header=0)
    df = df.iloc[1:].reset_index(drop=True)

    areas_parent = find_col(df, "areas of your business", ["AI"])
    if areas_parent is None:
        areas_parent = find_col(df, "currently used")
    if areas_parent is None:
        areas_parent = find_col(df, "AI is currently")
    if areas_parent is None:
        areas_parent = find_col(df, "business areas")
    barrier_parent = find_col(df, "barriers")
    anchors = {
        "Areas currently using AI": build_anchor(df, areas_parent, subs.index),
        "Barriers reported": build_anchor(df, barrier_parent, subs.index),
    }

    # Consistency check against a25 (same anchors, same composite).
    a25 = pd.read_csv(OUT / "a25_external_validity.csv").set_index("Anchor")
    for name, anchor in anchors.items():
        rho = spearmanr(subs["composite"], anchor)[0]
        ref = float(a25.loc[name, "Spearman rho"])
        assert abs(rho - ref) < 1e-9, f"anchor mismatch for {name}: {rho} vs {ref}"

    # 1. Collinearity among formative indicators.
    vif = vif_table(subs[SUBS])

    # 2a. Indicator validity: each indicator against each external anchor.
    corr_rows = []
    for name, anchor in anchors.items():
        for col in SUBS:
            rho, p = spearmanr(subs[col], anchor)
            corr_rows.append({"anchor": name, "indicator": col, "spearman_rho": rho, "p": p})
    corr = pd.DataFrame(corr_rows)

    # 2b. MIMIC-style regression: anchor on the four standardised indicators (HC3 SEs).
    z = (subs[SUBS] - subs[SUBS].mean()) / subs[SUBS].std(ddof=0)
    reg_rows = []
    for name, anchor in anchors.items():
        ya = (anchor - anchor.mean()) / anchor.std(ddof=0)
        fit = sm.OLS(ya.astype(float), sm.add_constant(z)).fit(cov_type="HC3")
        for col in SUBS:
            reg_rows.append({"anchor": name, "indicator": col, "std_beta": fit.params[col],
                             "p": fit.pvalues[col], "model_R2": fit.rsquared})
    reg = pd.DataFrame(reg_rows)

    vif.to_csv(OUT / "a26_formative_vif.csv", index=False)
    corr.to_csv(OUT / "a26_indicator_validity.csv", index=False)
    reg.to_csv(OUT / "a26_indicator_mimic.csv", index=False)

    lines = [
        "Diagnostics for the formative readiness index",
        "=" * 60,
        f"Specification: {SPEC}   n = {len(subs):,}",
        "",
        "Collinearity among the four indicators (VIF):",
    ]
    lines += [f"  {r.indicator:<16} R2 on others = {r.R2_on_others:.3f}   VIF = {r.VIF:.2f}"
              for r in vif.itertuples()]
    lines += ["", "Indicator validity (Spearman rho with each external anchor):"]
    lines += [f"  {r.anchor:<26} {r.indicator:<16} rho = {r.spearman_rho:+.3f}   p = {r.p:.1e}"
              for r in corr.itertuples()]
    lines += ["", "MIMIC-style regression of each anchor on the standardised indicators (HC3):"]
    lines += [f"  {r.anchor:<26} {r.indicator:<16} beta = {r.std_beta:+.3f}   p = {r.p:.1e}   R2 = {r.model_R2:.3f}"
              for r in reg.itertuples()]
    (OUT / "a26_summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
