"""
Correlation between base-learner predictions (Section 4.8.1, Figure 16) and the
stacking gain, from the Test probabilities saved by m5_delong_leaderboard.py.
"""
import numpy as np
import pandas as pd

from paths import RESULTS_DIR as OUT

BASE_LEARNERS = ["k-NN", "LightGBM", "Random Forest", "Extra Trees",
                 "HistGradientBoosting", "SVM-RBF"]


def main():
    probs = pd.read_csv(OUT / "m5_test_probabilities.csv", index_col=0)
    P = probs[BASE_LEARNERS]

    corr = P.corr(method="pearson")
    corr.to_csv(OUT / "m7_base_learner_correlation.csv")

    off = corr.values[np.triu_indices_from(corr.values, k=1)]

    print("Pairwise Pearson correlation of base-learner probabilities (Test set)")
    print("=" * 70)
    print(corr.round(4).to_string())
    print(f"\n  n pairs : {len(off)}")
    print(f"  min     : {off.min():.4f}")
    print(f"  max     : {off.max():.4f}")
    print(f"  mean    : {off.mean():.4f}")

    # Stacking gain over the best single base learner.
    lb = pd.read_csv(OUT / "m5_leaderboard_with_ci.csv")
    best_base = lb[lb["Model"].isin(BASE_LEARNERS)]["ROC-AUC"].max()
    stack = lb[lb["Model"] == "Stacking Ensemble"]["ROC-AUC"].iloc[0]
    print(f"\n  Best single base learner ROC-AUC : {best_base:.4f}")
    print(f"  Stacking Ensemble ROC-AUC        : {stack:.4f}")
    print(f"  Stacking gain                    : {stack - best_base:+.4f}")

    pd.DataFrame([{
        "n_pairs": len(off),
        "min_corr": off.min(),
        "max_corr": off.max(),
        "mean_corr": off.mean(),
        "best_base_auc": best_base,
        "stacking_auc": stack,
        "stacking_gain": stack - best_base,
    }]).to_csv(OUT / "m7_base_learner_summary.csv", index=False)

    print(f"\n[Saved] {OUT}/m7_base_learner_correlation.csv")
    print(f"[Saved] {OUT}/m7_base_learner_summary.csv")


if __name__ == "__main__":
    main()
