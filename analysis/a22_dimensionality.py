"""
Dimensionality and internal consistency of the composite (Section 3.4.1,
Appendix B, Figure B1).

Reports:
  - Spearman correlations between the four sub-scores
  - Cronbach's alpha
  - McDonald's omega, approximated from first-principal-component loadings
    (a29_one_factor_omega.py fits a one-factor model instead)
  - PCA eigenvalues, the Kaiser rule (>1) and parallel analysis

These are reflective criteria. The paper treats the composite as a formative
index and reports them as descriptive statistics.
"""
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.decomposition import PCA

from paths import RESULTS_DIR as OUT, DATA_DIR, RAW_PATH


def cronbach_alpha(items_df):
    """Cronbach's alpha for a matrix of items."""
    items_df = items_df.dropna()
    k = items_df.shape[1]
    item_vars = items_df.var(axis=0, ddof=1)
    total_var = items_df.sum(axis=1).var(ddof=1)
    if total_var == 0:
        return np.nan
    return (k / (k - 1)) * (1 - item_vars.sum() / total_var)


def mcdonalds_omega_approx(items_df):
    """
    Approximation of McDonald's omega from first-principal-component loadings:
    omega = (sum of loadings)^2 / [(sum of loadings)^2 + sum of unique variances]
    """
    items = items_df.dropna().values
    z = (items - items.mean(axis=0)) / items.std(axis=0)
    pca = PCA(n_components=1)
    scores = pca.fit_transform(z)
    # Loadings (approximation): correlations of z-scored items with component 1
    loadings = np.array([np.corrcoef(z[:, j], scores[:, 0])[0, 1] for j in range(z.shape[1])])
    lam_sum_sq = loadings.sum() ** 2
    unique_var = (1 - loadings ** 2).sum()
    return lam_sum_sq / (lam_sum_sq + unique_var), loadings


def parallel_analysis(items_df, n_iter=1000, seed=42):
    """
    Parallel analysis (Horn 1965): compare observed eigenvalues to those
    from random data with the same shape.
    """
    items = items_df.dropna().values
    n, k = items.shape
    z = (items - items.mean(axis=0)) / items.std(axis=0)
    obs_eig = np.linalg.eigvalsh(np.corrcoef(z, rowvar=False))[::-1]

    rng = np.random.default_rng(seed)
    rand_eigs = np.empty((n_iter, k))
    for i in range(n_iter):
        r = rng.standard_normal((n, k))
        rand_eigs[i] = np.linalg.eigvalsh(np.corrcoef(r, rowvar=False))[::-1]
    rand_eig_mean = rand_eigs.mean(axis=0)
    rand_eig_95 = np.percentile(rand_eigs, 95, axis=0)
    return obs_eig, rand_eig_mean, rand_eig_95


def main():
    print("Loading data...")
    subs = pd.read_parquet(DATA_DIR / "subscores.parquet")
    sub_cols = ["S_usage_n", "S_awareness_n", "S_perception_n", "S_self_n"]
    items = subs[sub_cols]

    # ── Inter-dimension correlation ──
    print("\n" + "=" * 60)
    print("Inter-dimension correlation (Spearman)")
    print("=" * 60)
    corr = items.corr(method="spearman")
    print(corr.round(3).to_string())
    corr.to_csv(OUT / "a22_subscore_correlation.csv")

    # ── Cronbach's alpha ──
    alpha = cronbach_alpha(items)
    print(f"\nCronbach's alpha: {alpha:.4f}")
    if alpha >= 0.70:
        print("  ✓ Acceptable (>= 0.70)")
    elif alpha >= 0.60:
        print("  ~ Marginal (0.60 - 0.70)")
    else:
        print(f"  ⚠ Below conventional threshold (< 0.60): the four sub-scores do "
              f"not form a highly reliable single scale")

    # ── McDonald's omega ──
    omega, loadings = mcdonalds_omega_approx(items)
    print(f"\nMcDonald's omega (principal-component approximation): {omega:.4f}")
    print("  Loadings:")
    for c, l in zip(sub_cols, loadings):
        print(f"    {c:>18}: {l:+.3f}")

    # ── PCA eigenvalues ──
    print("\n" + "=" * 60)
    print("Principal-Component Analysis")
    print("=" * 60)
    z = (items - items.mean()) / items.std()
    pca = PCA()
    pca.fit(z.dropna().values)
    eigenvalues = pca.explained_variance_
    print(f"  Eigenvalues:")
    for i, ev in enumerate(eigenvalues, 1):
        marker = " ← Kaiser (>1)" if ev > 1 else ""
        print(f"    Component {i}: eigenvalue = {ev:.3f}  "
              f"explained = {pca.explained_variance_ratio_[i-1]:.1%}{marker}")

    n_kaiser = int((eigenvalues > 1).sum())
    print(f"\n  Kaiser rule suggests {n_kaiser} component(s)")

    # ── Parallel analysis ──
    print("\n" + "=" * 60)
    print("Parallel Analysis (Horn 1965)")
    print("=" * 60)
    obs_eig, rand_mean, rand_95 = parallel_analysis(items)
    par_df = pd.DataFrame({
        "Component": range(1, len(obs_eig) + 1),
        "Observed eigenvalue": obs_eig,
        "Random data mean": rand_mean,
        "Random data 95%": rand_95,
        "Retain?": obs_eig > rand_95,
    })
    print(par_df.to_string(index=False, float_format="{:.3f}".format))
    par_df.to_csv(OUT / "a22_parallel_analysis.csv", index=False)

    n_pa = int((obs_eig > rand_95).sum())
    print(f"\n  Parallel analysis suggests {n_pa} component(s)")

    with open(OUT / "a22_summary.txt", "w") as f:
        f.write("Dimensionality and internal consistency of composite label\n")
        f.write("=" * 60 + "\n\n")
        f.write(f"Cronbach's alpha: {alpha:.4f}\n")
        f.write(f"McDonald's omega (principal-component approximation): {omega:.4f}\n\n")
        f.write("Loadings (first principal component):\n")
        for c, l in zip(sub_cols, loadings):
            f.write(f"  {c}: {l:+.3f}\n")
        f.write(f"\nKaiser rule: {n_kaiser} component(s)\n")
        f.write(f"Parallel analysis: {n_pa} component(s)\n\n")

        if alpha < 0.60 and n_pa > 1:
            f.write("The four sub-scores do not form one reflective scale. The paper treats the "
                    "composite as a formative index (Section 3.4.1).\n")
        elif alpha < 0.70:
            f.write("Internal consistency is low for a reflective scale. The paper treats the "
                    "composite as a formative index (Section 3.4.1).\n")
        else:
            f.write("The composite is internally consistent as a scale.\n")

    print(f"\n[Saved] {OUT}/a22_summary.txt")


if __name__ == "__main__":
    main()
