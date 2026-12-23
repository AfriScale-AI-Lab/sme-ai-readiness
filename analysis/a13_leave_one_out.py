"""
Leave-one-dimension-out versions of the label.

Rebuilds the composite without each sub-dimension in turn, re-thresholds at the
new median, refits LightGBM on the full feature set, and records how Test ROC-AUC
and the importance of the two digital-maturity features change. This is an extra
check that the paper does not report.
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


def main():
    X = pd.read_parquet(DATA_DIR / "X.parquet")
    subs = pd.read_parquet(DATA_DIR / "subscores.parquet")

    sub_cols = ["S_usage_n", "S_awareness_n", "S_perception_n", "S_self_n"]
    results = []

    # Baseline (all four sub-scores, current label)
    compositions = [
        ("Full composite (baseline)", sub_cols),
        ("Exclude S_usage", [c for c in sub_cols if c != "S_usage_n"]),
        ("Exclude S_awareness", [c for c in sub_cols if c != "S_awareness_n"]),
        ("Exclude S_perception", [c for c in sub_cols if c != "S_perception_n"]),
        ("Exclude S_self_assess", [c for c in sub_cols if c != "S_self_n"]),
    ]

    for name, cols in compositions:
        composite = subs[cols].sum(axis=1)
        threshold = composite.median()
        y = (composite >= threshold).astype(np.int8)

        # Same 3-way split, using this new y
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
        pr_auc = average_precision_score(y_test, y_prob)

        # Get LightGBM feature importance (by gain)
        booster = pipe.named_steps["clf"].booster_
        imp = pd.Series(
            booster.feature_importance(importance_type="gain"),
            index=booster.feature_name(),
        ).sort_values(ascending=False)
        top_feat = imp.index[0]
        top_share = imp.iloc[0] / imp.sum()

        # Where do the two digital-maturity features rank?
        rank_dp = list(imp.index).index("digital_proficiency") + 1 if "digital_proficiency" in imp.index else None
        rank_cdu = list(imp.index).index("company_digital_use") + 1 if "company_digital_use" in imp.index else None
        share_dp = imp.get("digital_proficiency", 0) / imp.sum()
        share_cdu = imp.get("company_digital_use", 0) / imp.sum()

        results.append({
            "Label variant": name,
            "n sub-scores": len(cols),
            "Threshold": threshold,
            "% High": y.mean(),
            "Test ROC-AUC": auc,
            "Test PR-AUC": pr_auc,
            "Top feature": top_feat,
            "Top feature share": top_share,
            "digital_proficiency rank": rank_dp,
            "digital_proficiency share": share_dp,
            "company_digital_use rank": rank_cdu,
            "company_digital_use share": share_cdu,
        })

        print(f"\n{name} (n_sub={len(cols)}, %High={y.mean():.1%})")
        print(f"  Test ROC-AUC = {auc:.4f}   PR-AUC = {pr_auc:.4f}")
        print(f"  digital_proficiency: rank #{rank_dp}, share = {share_dp:.1%}")
        print(f"  company_digital_use: rank #{rank_cdu}, share = {share_cdu:.1%}")

    df = pd.DataFrame(results)
    df.to_csv(OUT / "a13_leave_one_out.csv", index=False)
    print("\n" + "=" * 80)
    print("SUMMARY — Leave-one-subdimension-out label rebuild")
    print("=" * 80)
    print(df[["Label variant", "Test ROC-AUC", "digital_proficiency share",
              "company_digital_use share"]].to_string(index=False,
              float_format="{:.4f}".format))

    print(f"\n[Saved] {OUT}/a13_leave_one_out.csv")


if __name__ == "__main__":
    main()
