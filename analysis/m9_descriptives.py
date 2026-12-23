"""
Descriptive statistics (Sections 4.1 and 4.2, Figure 4): the distribution of the
composite, and readiness rates by firm group with Wilson 95% intervals.
"""
import numpy as np
import pandas as pd
import scipy.stats as st

from paths import RESULTS_DIR as OUT, DATA_DIR, SPEC

GROUPS = ["employees", "revenue", "how_long", "ownership_type",
          "digital_proficiency", "company_digital_use"]


def wilson_ci(count, total, ci=0.95):
    if total == 0:
        return np.nan, np.nan
    z = st.norm.ppf(1 - (1 - ci) / 2)
    p = count / total
    denom = 1 + z**2 / total
    centre = (p + z**2 / (2 * total)) / denom
    half = z * np.sqrt(p * (1 - p) / total + z**2 / (4 * total**2)) / denom
    return centre - half, centre + half


def main():
    X = pd.read_parquet(DATA_DIR / "X.parquet")
    y = pd.read_parquet(DATA_DIR / "y.parquet")["y"]
    subs = pd.read_parquet(DATA_DIR / "subscores.parquet")
    comp = subs["composite"]

    print(f"Descriptives  [SPEC = {SPEC}]")
    print("=" * 70)
    print(f"  n                  : {len(y):,}")
    print(f"  Composite min      : {comp.min():.4f}")
    print(f"  Composite max      : {comp.max():.4f}")
    print(f"  Composite mean     : {comp.mean():.4f}")
    print(f"  Composite median   : {comp.median():.4f}")
    print(f"  Composite std      : {comp.std():.4f}")
    print(f"  % High             : {y.mean():.4%}")
    print(f"  n High / n Low     : {int(y.sum()):,} / {int((1-y).sum()):,}")

    pd.DataFrame([{
        "n": len(y),
        "composite_min": comp.min(), "composite_max": comp.max(),
        "composite_mean": comp.mean(), "composite_median": comp.median(),
        "composite_std": comp.std(),
        "pct_high": y.mean(),
        "n_high": int(y.sum()), "n_low": int((1 - y).sum()),
    }]).to_csv(OUT / "m9_composite_distribution.csv", index=False)

    # Deciles, so the shape of the distribution is documented rather than
    # described only from the figure.
    dec = comp.quantile(np.arange(0, 1.01, 0.1)).rename("composite")
    dec.to_frame().to_csv(OUT / "m9_composite_deciles.csv")

    rows = []
    for g in GROUPS:
        grouped = pd.DataFrame({"g": X[g], "y": y}).groupby("g")["y"]
        stats = pd.DataFrame({
            "n": grouped.count(), "n_high": grouped.sum(), "rate": grouped.mean(),
        }).sort_values("rate", ascending=False)
        stats["CI_lo"], stats["CI_hi"] = zip(*[
            wilson_ci(nh, n) for nh, n in zip(stats["n_high"], stats["n"])
        ])
        print(f"\n  --- readiness rate by {g} ---")
        print(stats.assign(CI=stats.apply(
            lambda r: f"[{r['CI_lo']:.2f}, {r['CI_hi']:.2f}]", axis=1))
            [["n", "n_high", "rate", "CI"]].to_string(float_format="{:.3f}".format))
        for level, r in stats.iterrows():
            rows.append({"Group": g, "Level": level, "n": int(r["n"]),
                         "n_high": int(r["n_high"]), "rate": r["rate"],
                         "CI_lo": r["CI_lo"], "CI_hi": r["CI_hi"]})

    pd.DataFrame(rows).to_csv(OUT / "m9_group_readiness_rates.csv", index=False)
    print(f"\n[Saved] {OUT}/m9_composite_distribution.csv")
    print(f"[Saved] {OUT}/m9_composite_deciles.csv")
    print(f"[Saved] {OUT}/m9_group_readiness_rates.csv")


if __name__ == "__main__":
    main()
