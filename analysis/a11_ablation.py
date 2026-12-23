"""
Nested feature-set ablation (Section 4.4, Table 2, Figure 5).

Fits LightGBM on three nested feature sets:
  S       structural features only: sector, state, employees, revenue, how_long,
          ownership_type, gender_female, gender_male
  S+U     adds company_digital_use
  S+U+P   adds digital_proficiency (the full set)

Reports Test ROC-AUC with 2,000-replicate bootstrap 95% CIs, and DeLong tests
between adjacent sets. Hyperparameters are held at the values in Table 3, so the
comparison isolates the effect of the features.
"""
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score, average_precision_score
from category_encoders import TargetEncoder
import lightgbm as lgb
import scipy.stats as st

RANDOM_STATE = 42
from paths import RESULTS_DIR as OUT, DATA_DIR, RAW_PATH
from bootstrap_util import bootstrap_ci_auc

# Fixed hyperparameters (Table 3)
LGB_PARAMS = dict(
    n_estimators=100,
    learning_rate=0.03,
    num_leaves=15,
    max_depth=-1,
    objective="binary",
    class_weight="balanced",
    random_state=RANDOM_STATE,
    verbose=-1,
    n_jobs=-1,
)

FEATURE_SETS = {
    "S (structural only)": {
        "cats": ["sector", "state", "employees", "revenue", "how_long", "ownership_type"],
        "bins": ["gender_female", "gender_male"],
    },
    "S+U (+company_digital_use)": {
        "cats": ["sector", "state", "employees", "revenue", "how_long", "ownership_type",
                 "company_digital_use"],
        "bins": ["gender_female", "gender_male"],
    },
    "S+U+P (+digital_proficiency, full)": {
        "cats": ["sector", "state", "employees", "revenue", "how_long", "ownership_type",
                 "company_digital_use", "digital_proficiency"],
        "bins": ["gender_female", "gender_male"],
    },
}


def build_pipe(cats):
    return Pipeline([
        ("encoder", TargetEncoder(cols=cats)),
        ("imputer", SimpleImputer(strategy="median")),
        ("clf", lgb.LGBMClassifier(**LGB_PARAMS)),
    ])


def delong_test(y_true, prob_a, prob_b):
    """
    DeLong's test for two correlated ROC-AUCs.
    Standard implementation following Sun & Xu (2014) fast-DeLong.
    Returns (auc_a, auc_b, z, p_value).
    """
    y_true = np.asarray(y_true).astype(int)
    prob_a = np.asarray(prob_a, dtype=float)
    prob_b = np.asarray(prob_b, dtype=float)

    order = np.argsort(-y_true, kind="stable")  # positives first
    y_sorted = y_true[order]
    a_sorted = prob_a[order]
    b_sorted = prob_b[order]

    m = int(np.sum(y_sorted == 1))
    n = int(np.sum(y_sorted == 0))
    if m == 0 or n == 0:
        return np.nan, np.nan, np.nan, np.nan

    def compute_midrank(x):
        J = np.argsort(x, kind="stable")
        Z = x[J]
        N = len(x)
        T = np.zeros(N)
        i = 0
        while i < N:
            j = i
            while j < N and Z[j] == Z[i]:
                j += 1
            T[i:j] = 0.5 * (i + j - 1) + 1
            i = j
        T2 = np.empty(N)
        T2[J] = T
        return T2

    # Stack predictions from both classifiers
    preds = np.vstack([a_sorted, b_sorted])
    tx = np.empty((2, m))
    ty = np.empty((2, n))
    tz = np.empty((2, m + n))
    for r in range(2):
        tx[r] = compute_midrank(preds[r, :m])
        ty[r] = compute_midrank(preds[r, m:])
        tz[r] = compute_midrank(preds[r])

    aucs = (tz[:, :m].sum(axis=1) / m - (m + 1.0) / 2.0) / n

    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m

    sx = np.cov(v01)
    sy = np.cov(v10)
    delta_var = sx / m + sy / n

    if delta_var.ndim == 0:
        var = delta_var * 2
    else:
        L = np.array([1.0, -1.0])
        var = L @ delta_var @ L

    if var <= 0:
        auc_a = roc_auc_score(y_true, prob_a)
        auc_b = roc_auc_score(y_true, prob_b)
        return auc_a, auc_b, np.nan, np.nan

    z = (aucs[0] - aucs[1]) / np.sqrt(var)
    p = 2 * (1 - st.norm.cdf(abs(z)))
    return float(aucs[0]), float(aucs[1]), float(z), float(p)


def main():
    print("Loading data...")
    X_full = pd.read_parquet(DATA_DIR / "X.parquet")
    y = pd.read_parquet(DATA_DIR / "y.parquet")["y"]

    # Same 3-way split as the paper (Train 60% / CV 20% / Test 20%, stratified)
    X_tv, X_test, y_tv, y_test = train_test_split(
        X_full, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y,
    )
    X_train, X_cv, y_train, y_cv = train_test_split(
        X_tv, y_tv, test_size=0.25, random_state=RANDOM_STATE, stratify=y_tv,
    )
    print(f"  Train: {len(X_train):,} | CV: {len(X_cv):,} | Test: {len(X_test):,}\n")

    # For fairness, we fit on Train+CV combined (paper's protocol for final refit)
    X_fit = pd.concat([X_train, X_cv])
    y_fit = pd.concat([y_train, y_cv])
    print(f"  Fit (Train+CV): {len(X_fit):,}   Test: {len(X_test):,}\n")

    results = []
    probas = {}

    for name, spec in FEATURE_SETS.items():
        cols = spec["cats"] + spec["bins"]
        X_fit_sub = X_fit[cols]
        X_test_sub = X_test[cols]

        pipe = build_pipe(spec["cats"])
        pipe.fit(X_fit_sub, y_fit)

        y_prob = pipe.predict_proba(X_test_sub)[:, 1]
        auc = roc_auc_score(y_test, y_prob)
        pr_auc = average_precision_score(y_test, y_prob)

        boot_mean, boot_lo, boot_hi = bootstrap_ci_auc(y_test, y_prob)

        results.append({
            "Feature set": name,
            "n_features": len(cols),
            "Test ROC-AUC": auc,
            "PR-AUC": pr_auc,
            "Bootstrap mean": boot_mean,
            "95% CI lower": boot_lo,
            "95% CI upper": boot_hi,
        })
        probas[name] = y_prob

        print(f"  {name}")
        print(f"    n_features = {len(cols):>2}   Test ROC-AUC = {auc:.4f}   "
              f"95% CI [{boot_lo:.4f}, {boot_hi:.4f}]   PR-AUC = {pr_auc:.4f}\n")

    df_results = pd.DataFrame(results)
    df_results.to_csv(OUT / "a11_ablation_leaderboard.csv", index=False)
    print("=" * 70)
    print("TABLE — Nested feature-set ablation (LightGBM, fixed hyperparameters)")
    print("=" * 70)
    print(df_results.to_string(index=False, float_format="{:.4f}".format))

    # DeLong tests between adjacent rungs
    names = list(FEATURE_SETS.keys())
    print("\n" + "=" * 70)
    print("DeLong tests (adjacent rungs)")
    print("=" * 70)
    delong_rows = []
    for i in range(len(names) - 1):
        baseline, richer = names[i], names[i + 1]
        # Sign convention (see bootstrap_util): the higher-AUC set is passed as A,
        # so delta and z are both positive and both read as the gain from adding
        # the feature.
        auc_a, auc_b, z, p = delong_test(
            y_test.values, probas[richer], probas[baseline])
        delta = auc_a - auc_b
        print(f"  {richer}  vs  {baseline}")
        print(f"    AUC_A = {auc_a:.4f}   AUC_B = {auc_b:.4f}   "
              f"delta = {delta:+.4f}   z = {z:+.3f}   p = {p:.2e}\n")
        delong_rows.append({
            "Set A (richer)": richer, "Set B (baseline)": baseline,
            "AUC A": auc_a, "AUC B": auc_b,
            "Delta (A - B)": delta, "z": z, "p": p,
        })
    pd.DataFrame(delong_rows).to_csv(OUT / "a11_delong.csv", index=False)

    # Save probabilities for downstream analyses
    prob_df = pd.DataFrame(probas, index=y_test.index)
    prob_df["y_test"] = y_test.values
    prob_df.to_csv(OUT / "a11_probas.csv")

    print(f"\n[Saved] {OUT}/a11_ablation_leaderboard.csv")
    print(f"[Saved] {OUT}/a11_delong.csv")
    print(f"[Saved] {OUT}/a11_probas.csv")


if __name__ == "__main__":
    main()
