"""
Fairness by founder gender (Section 4.10).

  1. The raw readiness gap by founder gender, with a two-proportion test.
  2. The gap adjusted for sector, state, firm size, revenue, and firm age, as an
     odds ratio with a confidence interval, so the compositional share of the raw
     gap is visible.
  3. The cost of dropping gender from the feature set: Test ROC-AUC with and
     without it, and a DeLong test between the two fits.
  4. The gap in each sub-dimension.
  5. Error rates and calibration of the model for each group.
"""
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from category_encoders import TargetEncoder
import lightgbm as lgb
import scipy.stats as st

from paths import RESULTS_DIR as OUT, DATA_DIR, SPEC, RANDOM_STATE
from bootstrap_util import bootstrap_ci_auc
from a11_ablation import delong_test

LGB_PARAMS = dict(n_estimators=100, learning_rate=0.03, num_leaves=15,
                  max_depth=-1, objective="binary", class_weight="balanced",
                  random_state=RANDOM_STATE, verbose=-1, n_jobs=-1)

CATS = ["sector", "state", "employees", "revenue", "how_long", "ownership_type",
        "company_digital_use", "digital_proficiency"]
ADJUST_FOR = ["sector", "state", "employees", "revenue", "how_long"]


def main():
    X = pd.read_parquet(DATA_DIR / "X.parquet")
    y = pd.read_parquet(DATA_DIR / "y.parquet")["y"]
    print(f"Founder gender evidence  [SPEC = {SPEC}]   n = {len(y):,}")
    print("=" * 74)

    # ── 1. Raw gap ──────────────────────────────────────────────────────────
    fem = X["gender_female"] == 1
    mal = X["gender_male"] == 1
    unk = ~(fem | mal)
    print(f"\n  coding check: female {fem.sum():,}  male {mal.sum():,}  "
          f"neither {unk.sum():,}")

    p1, p2 = y[fem].mean(), y[mal].mean()
    n1, n2 = int(fem.sum()), int(mal.sum())
    pool = (y[fem].sum() + y[mal].sum()) / (n1 + n2)
    z = (p1 - p2) / np.sqrt(pool * (1 - pool) * (1 / n1 + 1 / n2))
    p_raw = 2 * (1 - st.norm.cdf(abs(z)))
    print(f"\n  RAW readiness rate")
    print(f"    female-founded : {p1:.1%}  (n = {n1:,})")
    print(f"    male-founded   : {p2:.1%}  (n = {n2:,})")
    print(f"    difference     : {p1 - p2:+.1%}   z = {z:.2f}   p = {p_raw:.2e}")

    # Raw odds ratio, for comparability with the adjusted estimate
    or_raw = (p1 / (1 - p1)) / (p2 / (1 - p2))
    se_log_or = np.sqrt(1 / (y[fem].sum()) + 1 / ((1 - y[fem]).sum())
                        + 1 / (y[mal].sum()) + 1 / ((1 - y[mal]).sum()))
    lo_raw = np.exp(np.log(or_raw) - 1.96 * se_log_or)
    hi_raw = np.exp(np.log(or_raw) + 1.96 * se_log_or)
    print(f"    unadjusted OR  : {or_raw:.3f}  [{lo_raw:.3f}, {hi_raw:.3f}]")

    # ── 2. Adjusted logistic regression ─────────────────────────────────────
    keep = fem | mal
    D = pd.get_dummies(X.loc[keep, ADJUST_FOR].astype(str),
                       drop_first=True, dtype=float)
    D.insert(0, "gender_female", X.loc[keep, "gender_female"].astype(float))
    D = sm.add_constant(D)
    yk = y.loc[keep].astype(float)

    res = sm.Logit(yk, D).fit(disp=0, maxiter=200)
    beta = res.params["gender_female"]
    ci = res.conf_int().loc["gender_female"]
    or_adj, lo_adj, hi_adj = np.exp(beta), np.exp(ci[0]), np.exp(ci[1])
    print(f"\n  ADJUSTED for {', '.join(ADJUST_FOR)}  "
          f"({D.shape[1] - 1} terms, n = {len(yk):,})")
    print(f"    adjusted OR    : {or_adj:.3f}  [{lo_adj:.3f}, {hi_adj:.3f}]   "
          f"p = {res.pvalues['gender_female']:.2e}")
    shrink = (or_raw - or_adj) / (or_raw - 1) if or_raw != 1 else np.nan
    print(f"    the adjustment removes {shrink:.0%} of the raw odds-ratio excess")

    # ── 3. Cost of dropping gender ──────────────────────────────────────────
    X_tv, X_te, y_tv, y_te = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y)
    X_tr, X_cv, y_tr, y_cv = train_test_split(
        X_tv, y_tv, test_size=0.25, random_state=RANDOM_STATE, stratify=y_tv)
    X_fit, y_fit = pd.concat([X_tr, X_cv]), pd.concat([y_tr, y_cv])

    probs, aucs = {}, {}
    for tag, bins in [("with gender", ["gender_female", "gender_male"]),
                      ("without gender", [])]:
        cols = CATS + bins
        pipe = Pipeline([("encoder", TargetEncoder(cols=CATS)),
                         ("imputer", SimpleImputer(strategy="median")),
                         ("clf", lgb.LGBMClassifier(**LGB_PARAMS))])
        pipe.fit(X_fit[cols], y_fit)
        pr = pipe.predict_proba(X_te[cols])[:, 1]
        auc = roc_auc_score(y_te, pr)
        _, lo, hi = bootstrap_ci_auc(y_te, pr)
        probs[tag], aucs[tag] = pr, (auc, lo, hi)
        print(f"\n  {tag:<15} ROC-AUC = {auc:.4f}  [{lo:.4f}, {hi:.4f}]")

    a, b, zz, pp = delong_test(y_te.values, probs["with gender"],
                               probs["without gender"])
    print(f"\n  DeLong, with vs without gender: dAUC = {a - b:+.4f}   "
          f"z = {zz:+.3f}   p = {pp:.3f}   "
          f"{'significant' if pp < 0.05 else 'not significant'}")

    # ── 4. Where does the gap sit? ──────────────────────────────────────────
    # The outcome is a self-reported composite, so a gap could reflect genuine
    # differences in readiness or differential self-appraisal. Behavioural
    # sub-dimensions (tool adoption) and subjective ones (self-assessed
    # capability) separate the two readings.
    subs = pd.read_parquet(DATA_DIR / "subscores.parquet")
    print("\n  Standardised gap by sub-dimension (female minus male, in SD units)")
    gap_rows = []
    for col, kind in [("S_usage_n", "behavioural"), ("S_awareness_n", "knowledge"),
                      ("S_perception_n", "attitudinal"),
                      ("S_self_n", "self-appraisal")]:
        a_, b_ = subs.loc[fem, col], subs.loc[mal, col]
        d = (a_.mean() - b_.mean()) / subs[col].std()
        t, pv = st.ttest_ind(a_, b_, equal_var=False)
        print(f"    {col:<16} ({kind:<14}) d = {d:+.3f}   p = {pv:.2e}")
        gap_rows.append({"Sub-dimension": col, "Kind": kind,
                         "Cohen d": d, "p": pv})
    pd.DataFrame(gap_rows).to_csv(OUT / "m11_gender_subdimension_gap.csv",
                                  index=False)

    # ── 5. Subgroup error profile of the with-gender model ──────────────────
    pred = (probs["with gender"] >= 0.5).astype(int)
    fem_te, mal_te = X_te["gender_female"] == 1, X_te["gender_male"] == 1
    print("\n  Subgroup performance of the with-gender model (Test set)")
    perf_rows = []
    for tag, msk in [("female-founded", fem_te), ("male-founded", mal_te)]:
        yt, yp, pr = y_te[msk], pred[msk.values], probs["with gender"][msk.values]
        tpr = yp[yt == 1].mean() if (yt == 1).any() else np.nan
        fpr = yp[yt == 0].mean() if (yt == 0).any() else np.nan
        sel = yp.mean()
        auc_g = roc_auc_score(yt, pr) if yt.nunique() > 1 else np.nan
        # Calibration: in-the-large (mean predicted against observed) plus the
        # slope from regressing the outcome on the predicted log-odds. A slope
        # near 1 and an intercept near 0 indicate calibrated probabilities.
        brier = np.mean((pr - yt.values) ** 2)
        cal_large = pr.mean() - yt.mean()
        eps = 1e-9
        logit_p = np.log(np.clip(pr, eps, 1 - eps) / np.clip(1 - pr, eps, 1 - eps))
        cal = sm.Logit(yt.values.astype(float),
                       sm.add_constant(logit_p)).fit(disp=0, maxiter=200)
        slope, intercept = cal.params[1], cal.params[0]
        print(f"    {tag:<16} n = {int(msk.sum()):>4}   TPR {tpr:.3f}   "
              f"FPR {fpr:.3f}   selection rate {sel:.3f}   AUC {auc_g:.3f}")
        print(f"    {'':<16}   Brier {brier:.3f}   calibration-in-the-large "
              f"{cal_large:+.3f}   slope {slope:.3f}   intercept {intercept:+.3f}")
        perf_rows.append({"Group": tag, "n": int(msk.sum()), "TPR": tpr,
                          "FPR": fpr, "selection_rate": sel, "AUC": auc_g,
                          "Brier": brier, "calibration_in_the_large": cal_large,
                          "calibration_slope": slope,
                          "calibration_intercept": intercept})
    pf = pd.DataFrame(perf_rows)
    pf.to_csv(OUT / "m11_gender_subgroup_performance.csv", index=False)
    print(f"    equal-opportunity gap (TPR): "
          f"{pf['TPR'].iloc[0] - pf['TPR'].iloc[1]:+.3f}")
    print(f"    demographic-parity gap     : "
          f"{pf['selection_rate'].iloc[0] - pf['selection_rate'].iloc[1]:+.3f}")

    pd.DataFrame([{
        "n": len(y), "n_female": n1, "n_male": n2,
        "rate_female": p1, "rate_male": p2, "raw_difference": p1 - p2,
        "raw_z": z, "raw_p": p_raw,
        "unadjusted_OR": or_raw, "unadjusted_OR_lo": lo_raw,
        "unadjusted_OR_hi": hi_raw,
        "adjusted_OR": or_adj, "adjusted_OR_lo": lo_adj, "adjusted_OR_hi": hi_adj,
        "adjusted_p": res.pvalues["gender_female"],
        "auc_with_gender": aucs["with gender"][0],
        "auc_without_gender": aucs["without gender"][0],
        "auc_delta": aucs["with gender"][0] - aucs["without gender"][0],
        "delong_z": zz, "delong_p": pp,
    }]).to_csv(OUT / "m11_gender_evidence.csv", index=False)
    print(f"\n[Saved] {OUT}/m11_gender_evidence.csv")


if __name__ == "__main__":
    main()
