"""
Uncertainty of the structural share of the lift above chance (Section 4.4).

    structural share = (AUC_S - 0.5) / (AUC_full - 0.5)

Both terms are estimated with error and the numerator is small, so the ratio can
be far less stable than either AUC. Computes a 95% interval by paired bootstrap
over the Test partition, reusing the probabilities saved by a11_ablation.py so
that the resampling is paired across feature sets.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from paths import RESULTS_DIR as OUT, SPEC
from bootstrap_util import N_BOOTSTRAP as N_BOOT, BOOTSTRAP_SEED

# The quantity bootstrapped here is a ratio of AUC differences, not a metric of
# (y_true, y_pred), so it cannot use bootstrap_util.bootstrap_ci directly. It
# uses the same replicate count and seed.

SET_S = "S (structural only)"
SET_SU = "S+U (+company_digital_use)"
SET_FULL = "S+U+P (+digital_proficiency, full)"


def main():
    df = pd.read_csv(OUT / "a11_probas.csv", index_col=0)
    y = df["y_test"].values
    p_s, p_su, p_full = df[SET_S].values, df[SET_SU].values, df[SET_FULL].values

    def shares(idx):
        a_s = roc_auc_score(y[idx], p_s[idx])
        a_su = roc_auc_score(y[idx], p_su[idx])
        a_f = roc_auc_score(y[idx], p_full[idx])
        lift = a_f - 0.5
        if lift <= 0:
            return np.nan, np.nan, np.nan, np.nan
        return (a_s - 0.5) / lift, (a_f - a_s) / lift, (a_su - a_s) / lift, lift

    point = shares(np.arange(len(y)))
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    n = len(y)
    boot = np.empty((N_BOOT, 4))
    for i in range(N_BOOT):
        boot[i] = shares(rng.integers(0, n, size=n))
    boot = boot[~np.isnan(boot).any(axis=1)]

    names = ["Structural share", "Digital-pair share",
             "company_digital_use share", "Lift above chance"]
    rows = []
    print(f"Lift decomposition with 2,000-replicate paired bootstrap  [SPEC = {SPEC}]")
    print("=" * 78)
    for j, nm in enumerate(names):
        lo, hi = np.percentile(boot[:, j], [2.5, 97.5])
        fmt = "{:.4f}" if nm == "Lift above chance" else "{:.1%}"
        print(f"  {nm:<28} {fmt.format(point[j]):>8}   "
              f"95% CI [{fmt.format(lo)}, {fmt.format(hi)}]   "
              f"width {fmt.format(hi - lo)}")
        rows.append({"Quantity": nm, "Point estimate": point[j],
                     "CI lower": lo, "CI upper": hi, "CI width": hi - lo})

    # How often does the qualitative reading flip across bootstrap replicates?
    struct_major = (boot[:, 0] > 0.5).mean()
    print(f"\n  Replicates in which structural features supply the majority "
          f"of the lift: {struct_major:.1%}")
    rows.append({"Quantity": "P(structural share > 50%)",
                 "Point estimate": struct_major,
                 "CI lower": np.nan, "CI upper": np.nan, "CI width": np.nan})

    pd.DataFrame(rows).to_csv(OUT / "a15_lift_decomposition.csv", index=False)
    print(f"\n[Saved] {OUT}/a15_lift_decomposition.csv")


if __name__ == "__main__":
    main()
