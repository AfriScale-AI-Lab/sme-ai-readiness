"""
Effect of excluding respondents who left the whole AI section blank.

Their usage, awareness and perception sub-scores are all zero, so they are Low by
construction. The paper's primary sample excludes them. Run this with
SME_SPEC=inclusive or SME_SPEC=notebook, which keep them. Reports, with and
without them:
  - class balance
  - Test ROC-AUC on the full feature set
  - feature importance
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

RANDOM_STATE = 42
from paths import RESULTS_DIR as OUT, DATA_DIR, RAW_PATH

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


def fit_and_report(X, y, tag):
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
    y_prob = pipe.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, y_prob)
    pr = average_precision_score(y_test, y_prob)

    booster = pipe.named_steps["clf"].booster_
    imp = pd.Series(
        booster.feature_importance(importance_type="gain"),
        index=booster.feature_name(),
    ).sort_values(ascending=False)
    return {
        "tag": tag,
        "n_total": len(y),
        "n_train": len(y_train),
        "n_cv": len(y_cv),
        "n_test": len(y_test),
        "pct_high": y.mean(),
        "auc": auc,
        "pr_auc": pr,
        "top_features": imp.head(4),
        "importance": imp,
    }


def main():
    print("Loading data...")
    X_full = pd.read_parquet(DATA_DIR / "X.parquet")
    y_full = pd.read_parquet(DATA_DIR / "y.parquet")["y"]
    subs = pd.read_parquet(DATA_DIR / "subscores.parquet")

    # A blank-AI respondent has S_usage=0, S_awareness=0, S_perception=0
    # (a missing self-assessment is imputed to Neutral)
    blank_mask = (
        (subs["S_usage_n"] == 0)
        & (subs["S_awareness_n"] == 0)
        & (subs["S_perception_n"] == 0)
    )
    n_blanks = int(blank_mask.sum())
    print(f"Blank-AI-section respondents: {n_blanks} ({n_blanks/len(subs):.1%})")

    # Baseline: full sample
    print("\n" + "=" * 60)
    print("Baseline (all respondents)")
    print("=" * 60)
    base = fit_and_report(X_full, y_full, "full")
    print(f"  n = {base['n_total']:,}   %High = {base['pct_high']:.1%}   "
          f"AUC = {base['auc']:.4f}   PR-AUC = {base['pr_auc']:.4f}")
    print(f"  Top 4 features by gain:")
    for c, v in base["top_features"].items():
        print(f"    {c:>20}: {v/base['importance'].sum():.1%}")

    # Excluded: drop the blank respondents and re-derive the label from the rest
    keep_mask = ~blank_mask
    X_kept = X_full.loc[keep_mask]
    subs_kept = subs.loc[keep_mask]

    # New label from the kept sample (re-threshold on new median)
    composite_kept = subs_kept[["S_usage_n", "S_awareness_n", "S_perception_n", "S_self_n"]].sum(axis=1)
    new_threshold = composite_kept.median()
    y_kept = (composite_kept >= new_threshold).astype(np.int8)

    print(f"\n" + "=" * 60)
    print(f"After excluding {n_blanks} blank-AI respondents")
    print("=" * 60)
    print(f"  New composite range: {composite_kept.min():.2f} - {composite_kept.max():.2f}")
    print(f"  New median threshold: {new_threshold:.3f}")
    excl = fit_and_report(X_kept, y_kept, "excl_blanks")
    print(f"  n = {excl['n_total']:,}   %High = {excl['pct_high']:.1%}   "
          f"AUC = {excl['auc']:.4f}   PR-AUC = {excl['pr_auc']:.4f}")
    print(f"  Top 4 features by gain:")
    for c, v in excl["top_features"].items():
        print(f"    {c:>20}: {v/excl['importance'].sum():.1%}")

    delta_auc = excl["auc"] - base["auc"]
    print(f"\n  Change in AUC: {delta_auc:+.4f}")
    print(f"  Change in digital_proficiency importance share: "
          f"{excl['importance']['digital_proficiency']/excl['importance'].sum() - base['importance']['digital_proficiency']/base['importance'].sum():+.1%}")

    # Save results
    summary = pd.DataFrame([
        {
            "Scenario": "Baseline (all 5,314)",
            "n": base["n_total"], "%High": base["pct_high"],
            "Test AUC": base["auc"], "Test PR-AUC": base["pr_auc"],
        },
        {
            "Scenario": f"Exclude {n_blanks} blank-AI respondents",
            "n": excl["n_total"], "%High": excl["pct_high"],
            "Test AUC": excl["auc"], "Test PR-AUC": excl["pr_auc"],
        },
    ])
    summary.to_csv(OUT / "m2_blanks_comparison.csv", index=False)

    # Save importance comparison
    imp_df = pd.DataFrame({
        "Baseline": base["importance"] / base["importance"].sum(),
        "Exclude blanks": excl["importance"] / excl["importance"].sum(),
    }).fillna(0).sort_values("Baseline", ascending=False)
    imp_df.to_csv(OUT / "m2_importance_shift.csv")

    print(f"\n[Saved] {OUT}/m2_blanks_comparison.csv")
    print(f"[Saved] {OUT}/m2_importance_shift.csv")


if __name__ == "__main__":
    main()
