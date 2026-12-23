"""
External validity of the composite (Section 3.4.2), and readiness rates by state
and sector with Wilson 95% CIs (Section 4.3, Figure 4).

The composite is correlated with two counts that are not used to build it: the
number of business areas in which the firm applies AI, and the number of barriers
to adoption it reports. The script also tests whether the highest-ranked state
differs from Lagos, the largest.
"""
import numpy as np
import pandas as pd
from pathlib import Path
import scipy.stats as st
from scipy.stats import spearmanr

from paths import RESULTS_DIR as OUT, DATA_DIR, RAW_PATH


def find_col(df, substring, must_also_contain=None):
    for c in df.columns:
        if substring.lower() in c.lower():
            if must_also_contain and not all(x.lower() in c.lower() for x in must_also_contain):
                continue
            return c
    return None


def wilson_ci(count, total, ci=0.95):
    """Wilson score interval for a proportion."""
    if total == 0:
        return np.nan, np.nan
    z = st.norm.ppf(1 - (1 - ci) / 2)
    p = count / total
    denom = 1 + z**2 / total
    center = (p + z**2 / (2 * total)) / denom
    half = z * np.sqrt(p * (1 - p) / total + z**2 / (4 * total**2)) / denom
    return center - half, center + half


def main():
    # ── Load raw data to access anchor variables ──
    print("Loading raw survey...")
    df = pd.read_excel(RAW_PATH, header=0)
    df = df.iloc[1:].reset_index(drop=True)
    print(f"  Shape: {df.shape}")

    subs = pd.read_parquet(DATA_DIR / "subscores.parquet")
    X = pd.read_parquet(DATA_DIR / "X.parquet")
    y = pd.read_parquet(DATA_DIR / "y.parquet")["y"]

    # ══════════════════════════════════════════════════════════════════
    # 2.5 — External validity: known-groups
    # ══════════════════════════════════════════════════════════════════
    print("\n" + "=" * 70)
    print("ANALYSIS 2.5 — External validity via anchor variables")
    print("=" * 70)

    # Anchor 1: "areas of business currently using AI" — count of areas selected
    areas_parent = find_col(df, "areas of your business", ["AI"])
    if areas_parent is None:
        areas_parent = find_col(df, "currently used")
    if areas_parent is None:
        areas_parent = find_col(df, "AI is currently")
    if areas_parent is None:
        areas_parent = find_col(df, "business areas")
    print(f"\n  Anchor 1 (business areas using AI): {areas_parent}")

    # Anchor 2: "training you want on AI" — count of training areas
    train_parent = find_col(df, "training", ["want", "AI"])
    if train_parent is None:
        train_parent = find_col(df, "AI training")
    print(f"  Anchor 2 (AI training desired): {train_parent}")

    # Anchor 3: "how would AI benefit" — separate from the S_perception construct
    barrier_parent = find_col(df, "barriers")
    print(f"  Anchor 3 (barriers to AI adoption): {barrier_parent}")

    anchors_found = []
    for name, parent in [
        ("Areas currently using AI", areas_parent),
        ("Training requested on AI", train_parent),
        ("Barriers reported", barrier_parent),
    ]:
        if parent is None:
            continue
        parent_idx = df.columns.get_loc(parent)
        if isinstance(parent_idx, np.ndarray):
            parent_idx = int(np.where(parent_idx)[0][0])
        # Take next ~10 columns and count non-NA cells (multi-select checkbox pattern)
        # But stop at the next "?" that indicates a new question
        end_idx = parent_idx + 1
        while end_idx < len(df.columns):
            next_col = str(df.columns[end_idx])
            # A new question typically has a ? or starts with a capital letter
            if "?" in next_col and next_col != parent:
                break
            end_idx += 1
            if end_idx - parent_idx > 15:
                break
        sub_cols_raw = df.columns[parent_idx:end_idx]
        if isinstance(sub_cols_raw, pd.MultiIndex):
            sub_cols_raw = list(sub_cols_raw)
        else:
            sub_cols_raw = list(sub_cols_raw)
        count = sum(df[c].notna().astype(int) for c in sub_cols_raw)
        # Align the anchor to the retained subsample under the current spec.
        count = count.loc[subs.index]
        anchors_found.append((name, count, len(sub_cols_raw)))
        print(f"    → captured {len(sub_cols_raw)} sub-columns, non-null-count anchor built")

    print("\n  Correlations of composite score with anchor variables:")
    print(f"    (higher composite score should → higher anchor count if valid)")
    anchor_rows = []
    for name, anchor, k in anchors_found:
        rho, p = spearmanr(subs["composite"], anchor)
        print(f"    {name:<32}  ρ = {rho:+.3f}   p = {p:.2e}   n = {(~anchor.isna()).sum()}, "
              f"sub-cols={k}")
        anchor_rows.append({
            "Anchor": name, "Spearman rho": rho, "p": p,
            "n": int((~anchor.isna()).sum()), "sub-cols": k,
        })
    pd.DataFrame(anchor_rows).to_csv(OUT / "a25_external_validity.csv", index=False)

    # ══════════════════════════════════════════════════════════════════
    # m4 — Wilson CIs on state and sector readiness rates
    # ══════════════════════════════════════════════════════════════════
    print("\n" + "=" * 70)
    print("MINOR-m4 — Wilson CIs on state and sector readiness rates")
    print("=" * 70)

    # State rates
    print("\n  STATE-level readiness rates (n >= 30 firms):")
    state_df = pd.DataFrame({"state": X["state"], "y": y})
    grouped = state_df.groupby("state")["y"]
    state_stats = pd.DataFrame({
        "n": grouped.count(),
        "n_high": grouped.sum(),
        "rate": grouped.mean(),
    }).query("n >= 30").sort_values("rate", ascending=False)
    state_stats["CI_lo"], state_stats["CI_hi"] = zip(*[
        wilson_ci(nh, n) for nh, n in zip(state_stats["n_high"], state_stats["n"])
    ])
    state_stats["CI"] = state_stats.apply(
        lambda r: f"[{r['CI_lo']:.2f}, {r['CI_hi']:.2f}]", axis=1
    )

    print(state_stats.head(15)[["n", "n_high", "rate", "CI"]].to_string(
        float_format="{:.3f}".format))
    state_stats.to_csv(OUT / "m4_state_wilson_ci.csv")

    # Is the highest-ranked state significantly above the largest state?
    # The top state is whichever ranks first under the current specification,
    # not a hardcoded name, and the result is saved rather than printed only.
    top_name = state_stats.index[0]
    ref_name = state_stats["n"].idxmax()
    print(f"\n  Test: is {top_name} (top rate) above {ref_name} (largest sample)?")
    if top_name != ref_name:
        a = state_stats.loc[top_name]
        b = state_stats.loc[ref_name]
        p1, p2 = a["rate"], b["rate"]
        n1, n2 = a["n"], b["n"]
        p_pool = (a["n_high"] + b["n_high"]) / (n1 + n2)
        z = (p1 - p2) / np.sqrt(p_pool * (1 - p_pool) * (1 / n1 + 1 / n2))
        p_val = 2 * (1 - st.norm.cdf(abs(z)))
        overlaps = a["CI_lo"] <= b["CI_hi"] and b["CI_lo"] <= a["CI_hi"]
        print(f"    {top_name}:  n={n1:.0f}, rate={p1:.3f}, CI={a['CI']}")
        print(f"    {ref_name}:  n={n2:.0f}, rate={p2:.3f}, CI={b['CI']}")
        print(f"    Two-proportion z-test: z = {z:.2f}, p = {p_val:.3f}, "
              f"{'sig' if p_val < 0.05 else 'ns'}")
        print(f"    CIs overlap: {'YES' if overlaps else 'NO'}")
        pd.DataFrame([{
            "Top state": top_name, "Top n": int(n1), "Top rate": p1,
            "Top CI": a["CI"], "Reference state": ref_name,
            "Reference n": int(n2), "Reference rate": p2, "Reference CI": b["CI"],
            "z": z, "p": p_val, "CIs overlap": overlaps,
        }]).to_csv(OUT / "m4_top_state_test.csv", index=False)

    # Sector rates too
    print("\n  SECTOR-level readiness rates (n >= 30):")
    sec_df = pd.DataFrame({"sector": X["sector"], "y": y})
    sgrouped = sec_df.groupby("sector")["y"]
    sec_stats = pd.DataFrame({
        "n": sgrouped.count(),
        "n_high": sgrouped.sum(),
        "rate": sgrouped.mean(),
    }).query("n >= 30").sort_values("rate", ascending=False)
    sec_stats["CI_lo"], sec_stats["CI_hi"] = zip(*[
        wilson_ci(nh, n) for nh, n in zip(sec_stats["n_high"], sec_stats["n"])
    ])
    sec_stats["CI"] = sec_stats.apply(
        lambda r: f"[{r['CI_lo']:.2f}, {r['CI_hi']:.2f}]", axis=1
    )
    print(sec_stats[["n", "n_high", "rate", "CI"]].to_string(float_format="{:.3f}".format))
    sec_stats.to_csv(OUT / "m4_sector_wilson_ci.csv")

    print(f"\n[Saved] {OUT}/a25_external_validity.csv")
    print(f"[Saved] {OUT}/m4_state_wilson_ci.csv")
    print(f"[Saved] {OUT}/m4_sector_wilson_ci.csv")


if __name__ == "__main__":
    main()
