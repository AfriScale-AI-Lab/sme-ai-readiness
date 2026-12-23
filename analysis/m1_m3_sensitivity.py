"""
Raw readiness gap by founder gender (Section 4.10) and missing-data sensitivity
(Section 4.9.3).

Missing-data variants:
  (a) the paper's handling: missing agreement item = 3 (Neutral), blank
      multi-select = 0
  (b) listwise deletion: drop rows with any missing feature
  (c) missing agreement item = the most common answer instead of Neutral
  (d) drop rows where the agreement item is missing
"""
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from category_encoders import TargetEncoder
import lightgbm as lgb
import scipy.stats as st

RANDOM_STATE = 42
from paths import RESULTS_DIR as OUT, DATA_DIR, RAW_PATH, SELF_NORM

LGB_PARAMS = dict(
    n_estimators=100, learning_rate=0.03, num_leaves=15, max_depth=-1,
    objective="binary", class_weight="balanced",
    random_state=RANDOM_STATE, verbose=-1, n_jobs=-1,
)

CAT_COLS = [
    "sector", "how_long", "state", "employees", "revenue",
    "ownership_type", "digital_proficiency", "company_digital_use",
]


def build_pipe():
    pipe = Pipeline([
        ("encoder", TargetEncoder(cols=CAT_COLS)),
        ("imputer", SimpleImputer(strategy="median")),
        ("clf", lgb.LGBMClassifier(**LGB_PARAMS)),
    ])
    pipe.named_steps["imputer"].set_output(transform="pandas")
    pipe.named_steps["encoder"].set_output(transform="pandas")
    return pipe


def fit_eval(X, y):
    X_tv, X_test, y_tv, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y,
    )
    X_train, X_cv, y_train, y_cv = train_test_split(
        X_tv, y_tv, test_size=0.25, random_state=RANDOM_STATE, stratify=y_tv,
    )
    X_fit = pd.concat([X_train, X_cv])
    y_fit = pd.concat([y_train, y_cv])
    pipe = build_pipe()
    pipe.fit(X_fit, y_fit)
    pp = pipe.predict_proba(X_test)[:, 1]
    return roc_auc_score(y_test, pp), pipe, X_test, y_test


def main():
    X = pd.read_parquet(DATA_DIR / "X.parquet")
    y = pd.read_parquet(DATA_DIR / "y.parquet")["y"]
    subs = pd.read_parquet(DATA_DIR / "subscores.parquet")

    # ═══════ m1 — Gender interpretation ═══════
    print("=" * 70)
    print("MINOR-m1 — Gender_female interpretation")
    print("=" * 70)

    # Marginal readiness rates
    female_mask = X["gender_female"] == 1
    male_mask = X["gender_male"] == 1
    unknown_mask = ~(female_mask | male_mask)

    print(f"\n  Marginal readiness rate by respondent gender:")
    print(f"    Female respondents: n = {female_mask.sum():>4,}, "
          f"%High = {y[female_mask].mean():.1%}")
    print(f"    Male respondents  : n = {male_mask.sum():>4,}, "
          f"%High = {y[male_mask].mean():.1%}")
    print(f"    Unknown           : n = {unknown_mask.sum():>4,}, "
          f"%High = {y[unknown_mask].mean() if unknown_mask.sum()>0 else np.nan:.1%}")

    # Two-proportion test
    p1 = y[female_mask].mean()
    p2 = y[male_mask].mean()
    n1, n2 = int(female_mask.sum()), int(male_mask.sum())
    p_pool = (y[female_mask].sum() + y[male_mask].sum()) / (n1 + n2)
    z = (p1 - p2) / np.sqrt(p_pool * (1 - p_pool) * (1/n1 + 1/n2))
    p = 2 * (1 - st.norm.cdf(abs(z)))
    print(f"\n  Two-proportion test (female vs male):")
    print(f"    z = {z:.2f}, p = {p:.2e}, "
          f"{'SIGNIFICANT' if p < 0.05 else 'ns'}")
    print(f"    Difference: {p1-p2:+.3f} ({(p1-p2)/p2*100:+.1f}% relative)")

    pd.DataFrame([
        {"Group": "Female", "n": n1, "n_high": int(y[female_mask].sum()),
         "pct_high": p1},
        {"Group": "Male", "n": n2, "n_high": int(y[male_mask].sum()),
         "pct_high": p2},
        {"Group": "Unknown", "n": int(unknown_mask.sum()),
         "n_high": int(y[unknown_mask].sum()),
         "pct_high": y[unknown_mask].mean() if unknown_mask.sum() else np.nan},
        {"Group": "Female vs Male (two-proportion z-test)", "n": n1 + n2,
         "n_high": np.nan, "pct_high": np.nan, "diff": p1 - p2, "z": z, "p": p},
    ]).to_csv(OUT / "m1_gender_gap.csv", index=False)

    if p < 0.05:
        print(f"\n  → Statistically significant gender difference: female respondents "
              f"are associated with {'higher' if p1>p2 else 'lower'} readiness.")
        print("  → This is a raw gap. m11_gender.py adjusts it for sector, state, "
              "firm size, revenue and firm age.")

    # ═══════ m3 — Missing-data sensitivity ═══════
    print("\n" + "=" * 70)
    print("MINOR-m3 — Missing-data sensitivity")
    print("=" * 70)

    # (a) Baseline: the paper's handling
    auc_a, _, _, _ = fit_eval(X, y)
    print(f"\n  (a) Current handling (Likert=3, multi-blank=0):")
    print(f"      Test ROC-AUC = {auc_a:.4f}")

    # (b) Listwise deletion — drop rows with missing in ANY firmographic column
    missing_mask = X.isna().any(axis=1)
    X_lw = X.loc[~missing_mask]
    y_lw = y.loc[~missing_mask]
    print(f"\n  (b) Listwise deletion (drop {missing_mask.sum()} rows with any missing):")
    print(f"      n = {len(y_lw):,}")
    if len(y_lw) > 100:
        auc_b, _, _, _ = fit_eval(X_lw, y_lw)
        print(f"      Test ROC-AUC = {auc_b:.4f}   Δ = {auc_b-auc_a:+.4f}")

    # (c) Alternative Likert imputation: use MODE instead of Neutral
    # This is easiest to demonstrate on the composite score directly
    # since the imputation happens at label-construction time
    from build_data import load_and_build  # not needed; do it in place
    df = pd.read_excel(RAW_PATH, header=0).iloc[1:].reset_index(drop=True)

    def find_col(sub):
        for c in df.columns:
            if sub.lower() in str(c).lower():
                return c
        return None

    AGREE_COL = find_col("rate your level of agreement")
    likert_raw = df[AGREE_COL].map({
        "Strongly Disagree": 1, "Disagree": 2, "Neutral": 3,
        "Agree": 4, "Strongly Agree": 5,
    })
    # Align to the retained subsample under the current specification.
    likert_raw = likert_raw.loc[subs.index]

    def normalise_self(v):
        """Same self-assessment normalisation as build_data under this spec."""
        return (v - 1) / 4 if SELF_NORM == "minmax" else v / 5.0

    # (c) Use mode (most common) instead of Neutral for missing
    mode_val = likert_raw.mode().iloc[0]
    likert_mode = likert_raw.fillna(mode_val).astype(float)
    print(f"\n  (c) Likert missing = mode ({int(mode_val)}) instead of Neutral (3):")
    print(f"      Only {likert_raw.isna().sum()} rows affected")

    # Rebuild composite with modified S_self
    S_self_new = normalise_self(likert_mode)
    composite_c = subs["S_usage_n"] + subs["S_awareness_n"] + subs["S_perception_n"] + S_self_new
    y_c = (composite_c >= composite_c.median()).astype(np.int8)
    auc_c, _, _, _ = fit_eval(X, y_c)
    print(f"      Test ROC-AUC = {auc_c:.4f}   Δ = {auc_c-auc_a:+.4f}")

    # (d) Drop rows where AGREE_KNOW_AI is actually missing (no imputation)
    known_mask = likert_raw.notna()
    X_d = X.loc[known_mask]
    subs_d = subs.loc[known_mask]
    # Rebuild composite without imputed self-assessment
    S_self_actual = normalise_self(likert_raw[known_mask])
    composite_d = (subs_d["S_usage_n"] + subs_d["S_awareness_n"]
                   + subs_d["S_perception_n"] + S_self_actual)
    y_d = (composite_d >= composite_d.median()).astype(np.int8)
    print(f"\n  (d) Drop rows with missing self-assessment (n = {(~known_mask).sum()} dropped):")
    print(f"      n = {len(y_d):,}")
    if len(y_d) > 100:
        auc_d, _, _, _ = fit_eval(X_d, y_d)
        print(f"      Test ROC-AUC = {auc_d:.4f}   Δ = {auc_d-auc_a:+.4f}")

    # Save summary
    summary = pd.DataFrame([
        {"Scheme": "Current (Likert=3, multi=0)", "n": len(y), "AUC": auc_a},
        {"Scheme": "Listwise deletion", "n": len(y_lw), "AUC": auc_b},
        {"Scheme": "Likert missing = mode", "n": len(y), "AUC": auc_c},
        {"Scheme": "Drop missing self-assess", "n": len(y_d), "AUC": auc_d},
    ])
    summary.to_csv(OUT / "m3_missing_sensitivity.csv", index=False)

    print(f"\n[Saved] {OUT}/m3_missing_sensitivity.csv")


if __name__ == "__main__":
    main()
