"""
Does adding the four unused agreement items change the composite? (Section 4.9.4)

The survey's agreement grid has five items, of which the composite uses only the
first ("We know how AI could be used in our business"). The other four are
recognisable organisational-readiness constructs (export column in front):

  139  We have some experience working quickly and flexibly to create digital products
  140  We regularly collect good quality data from different parts of our business
  141  We have the right data and technology in place to start using AI
  142  We make decisions based on data and encourage this across our business

Including them cuts both ways. It would improve content coverage and internal
consistency, since the present self-assessment dimension is a single item. It
would also deepen the overlap between the label and the two dominant predictors,
which are themselves self-rated digital capability.

Two variants are compared against the composite used in the paper:

  A  extended self-assessment: the fourth dimension becomes the mean of items
     138-142, keeping four equally weighted dimensions
  B  fifth dimension: items 139-142 form a separate data-and-technology
     capability dimension, giving five equally weighted dimensions

For each, the script reports label movement, measurement properties, the variance
in the composite explained by the two dominant predictors, and the full ablation.
"""
import numpy as np
import pandas as pd
import warnings
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from category_encoders import TargetEncoder
import lightgbm as lgb
import scipy.stats as st

from paths import RESULTS_DIR as OUT, DATA_DIR, RAW_PATH, SPEC, RANDOM_STATE
from bootstrap_util import bootstrap_ci_auc

warnings.filterwarnings("ignore")

AGREEMENT_MAP = {"Strongly Disagree": 1, "Disagree": 2, "Neutral": 3,
                 "Agree": 4, "Strongly Agree": 5}
EXTRA_ITEMS = {
    139: "digital_agility", 140: "data_quality",
    141: "data_tech_infra", 142: "data_driven_culture",
}
BASE_COLS = ["S_usage_n", "S_awareness_n", "S_perception_n", "S_self_n"]

LGB_PARAMS = dict(n_estimators=100, learning_rate=0.03, num_leaves=15,
                  max_depth=-1, objective="binary", class_weight="balanced",
                  random_state=RANDOM_STATE, verbose=-1, n_jobs=-1)
STRUCTURAL = ["sector", "state", "employees", "revenue", "how_long", "ownership_type"]
FEATURE_SETS = {
    "S": (STRUCTURAL, ["gender_female", "gender_male"]),
    "S+U": (STRUCTURAL + ["company_digital_use"], ["gender_female", "gender_male"]),
    "S+U+P": (STRUCTURAL + ["company_digital_use", "digital_proficiency"],
              ["gender_female", "gender_male"]),
}


def cronbach_alpha(items):
    items = items.dropna()
    k = items.shape[1]
    return (k / (k - 1)) * (1 - items.var(ddof=1).sum() /
                            items.sum(axis=1).var(ddof=1))


def mcdonalds_omega(items):
    z = ((items - items.mean()) / items.std()).dropna().values
    scores = PCA(n_components=1).fit_transform(z)
    load = np.array([np.corrcoef(z[:, j], scores[:, 0])[0, 1]
                     for j in range(z.shape[1])])
    return load.sum() ** 2 / (load.sum() ** 2 + (1 - load ** 2).sum())


def ablation(X, y):
    X_tv, X_te, y_tv, y_te = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y)
    X_tr, X_cv, y_tr, y_cv = train_test_split(
        X_tv, y_tv, test_size=0.25, random_state=RANDOM_STATE, stratify=y_tv)
    X_fit, y_fit = pd.concat([X_tr, X_cv]), pd.concat([y_tr, y_cv])
    out = {}
    for name, (cats, bins) in FEATURE_SETS.items():
        pipe = Pipeline([("encoder", TargetEncoder(cols=cats)),
                         ("imputer", SimpleImputer(strategy="median")),
                         ("clf", lgb.LGBMClassifier(**LGB_PARAMS))])
        pipe.fit(X_fit[cats + bins], y_fit)
        prob = pipe.predict_proba(X_te[cats + bins])[:, 1]
        auc = roc_auc_score(y_te, prob)
        _, lo, hi = bootstrap_ci_auc(y_te, prob)
        out[name] = (auc, lo, hi)
    return out


def main():
    X = pd.read_parquet(DATA_DIR / "X.parquet")
    subs = pd.read_parquet(DATA_DIR / "subscores.parquet")

    raw = pd.read_excel(RAW_PATH, header=0).iloc[1:].reset_index(drop=True)
    extra = pd.DataFrame(
        {name: raw.iloc[:, idx].map(AGREEMENT_MAP)
         for idx, name in EXTRA_ITEMS.items()}
    ).loc[subs.index]                      # align to the retained subsample

    print(f"Extended-composite test  [SPEC = {SPEC}]   n = {len(subs):,}")
    print("=" * 76)
    print("\nMissingness of the four unused items, within the analytic sample:")
    for c in extra.columns:
        print(f"  {c:<22} missing {extra[c].isna().sum():>5,} "
              f"({extra[c].isna().mean():>5.1%})")
    all_missing = extra.isna().all(axis=1).sum()
    print(f"  all four missing       {all_missing:>5,} ({all_missing/len(extra):.1%})")
    print("\n  Item correlations with the two dominant predictors "
          "(Spearman, ordinal-coded):")
    dp_map = {"very low": 0, "low": 1, "moderate": 2, "high": 3, "very high": 4}

    def to_ord(s, keys):
        kw = sorted(keys, key=lambda t: -len(t))
        def m(x):
            if pd.isna(x):
                return np.nan
            t = str(x).lower()
            for k in kw:
                if t.startswith(k):
                    return keys[k]
            return np.nan
        return s.map(m)

    dp = to_ord(X["digital_proficiency"], dp_map)
    for c in extra.columns:
        msk = dp.notna() & extra[c].notna()
        rho, _ = st.spearmanr(dp[msk], extra[c][msk])
        print(f"    corr({c}, digital_proficiency) = {rho:+.3f}")

    # Items are 1-5; impute to Neutral exactly as item 138 is, then min-max.
    extra_f = extra.fillna(3).astype(float)

    variants = {}
    variants["Baseline (4 dimensions)"] = (subs[BASE_COLS].copy(), BASE_COLS)

    a = subs[BASE_COLS].copy()
    item138 = subs["S_self_n"] * 4 + 1                     # invert min-max
    a["S_self_n"] = (pd.concat([item138, extra_f], axis=1).mean(axis=1) - 1) / 4
    variants["A: extended self-assessment"] = (a, BASE_COLS)

    b = subs[BASE_COLS].copy()
    b["S_datacap_n"] = (extra_f.mean(axis=1) - 1) / 4
    variants["B: fifth dimension"] = (b, BASE_COLS + ["S_datacap_n"])

    base_comp = subs[BASE_COLS].sum(axis=1)
    base_y = (base_comp >= base_comp.median()).astype(np.int8)

    rows = []
    for name, (frame, cols) in variants.items():
        comp = frame[cols].sum(axis=1)
        thr = comp.median()
        y = (comp >= thr).astype(np.int8)
        rho, _ = st.spearmanr(comp, base_comp)
        flipped = (y != base_y).mean()
        alpha, omega = cronbach_alpha(frame[cols]), mcdonalds_omega(frame[cols])

        # Circularity: variance of the composite explained by the two dominant,
        # self-reported predictors.
        cdu = to_ord(X["company_digital_use"],
                     {"none": 0, "just getting started": 1, "developing": 2,
                      "established": 3, "fully digital": 4})
        msk = dp.notna() & cdu.notna()
        r2 = LinearRegression().fit(
            np.column_stack([dp[msk], cdu[msk]]), comp[msk]).score(
            np.column_stack([dp[msk], cdu[msk]]), comp[msk])

        abl = ablation(X, y)
        rows.append({
            "Variant": name, "n dimensions": len(cols), "Threshold": thr,
            "% High": y.mean(), "Spearman vs baseline": rho,
            "% labels flipped": flipped, "Cronbach alpha": alpha,
            "McDonald omega": omega, "R2 of two dominant features": r2,
            "AUC S": abl["S"][0], "AUC S CI lo": abl["S"][1], "AUC S CI hi": abl["S"][2],
            "AUC S+U": abl["S+U"][0],
            "AUC full": abl["S+U+P"][0], "AUC full CI lo": abl["S+U+P"][1],
            "AUC full CI hi": abl["S+U+P"][2],
        })
        print(f"\n{name}")
        print(f"  dimensions {len(cols)}   threshold {thr:.4f}   %High {y.mean():.1%}")
        print(f"  Spearman vs baseline composite {rho:.4f}   "
              f"labels flipped {flipped:.1%}")
        print(f"  Cronbach alpha {alpha:.4f}   McDonald omega {omega:.4f}")
        print(f"  R2 of two dominant predictors onto composite {r2:.4f}")
        print(f"  ablation  S {abl['S'][0]:.4f} [{abl['S'][1]:.3f}, {abl['S'][2]:.3f}]"
              f"   S+U {abl['S+U'][0]:.4f}"
              f"   full {abl['S+U+P'][0]:.4f} "
              f"[{abl['S+U+P'][1]:.3f}, {abl['S+U+P'][2]:.3f}]")

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "a17_extended_composite.csv", index=False)

    # ── Is the structural share stable across defensible label choices? ──────
    # The four unused items are missing for 12% of the analytic sample and are
    # imputed to Neutral above, exactly as item 138 is. That imputation could by
    # itself blur the label, so the comparison is repeated on complete cases.
    complete = extra.notna().all(axis=1)
    print("\n" + "=" * 76)
    print("Stability of the lift decomposition across label and sample choices")
    print("=" * 76)
    share_rows = []
    for tag, msk in [("all rows (missing imputed to Neutral)",
                      pd.Series(True, index=extra.index)),
                     ("complete cases on all four items", complete)]:
        s, Xs = subs.loc[msk], X.loc[msk]
        ex = extra_f.loc[msk]
        for name, frame, cols in [
            ("Baseline (4 dimensions)", s[BASE_COLS].copy(), BASE_COLS),
            ("B: fifth dimension",
             s[BASE_COLS].assign(S_datacap_n=(ex.mean(axis=1) - 1) / 4),
             BASE_COLS + ["S_datacap_n"]),
        ]:
            comp = frame[cols].sum(axis=1)
            yv = (comp >= comp.median()).astype(np.int8)
            ab = ablation(Xs, yv)
            share = (ab["S"][0] - 0.5) / (ab["S+U+P"][0] - 0.5)
            share_rows.append({
                "Sample": tag, "Composite": name, "n": int(msk.sum()),
                "AUC S": ab["S"][0], "AUC S+U": ab["S+U"][0],
                "AUC full": ab["S+U+P"][0], "Structural share of lift": share,
            })
            print(f"  {tag:<40} {name:<24} S {ab['S'][0]:.4f}  "
                  f"full {ab['S+U+P'][0]:.4f}   structural share {share:.1%}")

    sh = pd.DataFrame(share_rows)
    sh.to_csv(OUT / "a17_share_stability.csv", index=False)
    lo, hi = sh["Structural share of lift"].min(), sh["Structural share of lift"].max()
    fl, fh = sh["AUC full"].min(), sh["AUC full"].max()
    print(f"\n  structural share ranges {lo:.1%} to {hi:.1%} "
          f"across four defensible choices")
    print(f"  full-model AUC ranges {fl:.4f} to {fh:.4f} across the same four")

    print(f"\n[Saved] {OUT}/a17_extended_composite.csv")
    print(f"[Saved] {OUT}/a17_share_stability.csv")


if __name__ == "__main__":
    main()
