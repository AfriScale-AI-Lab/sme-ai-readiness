"""
Sensitivity analyses over repeated cross-validation (Sections 4.9 and 4.10).

The sensitivity results in Section 4.9, the fairness comparison in Section 4.10 and
the encoding grid in Table A2 are also scored on the single Test partition (954
firms). This script re-scores each of them over the same 10 x 5 repeated stratified
cross-validation of the whole analytic sample that Section 4.4 uses for the ablation
(a27, part D), so no sensitivity conclusion depends on one partition.

Protocol, identical to a27 part D: RepeatedStratifiedKFold(n_splits=5, n_repeats=10,
random_state=42) over each variant's own sample and label; LightGBM with the fixed
configuration (100 estimators, learning rate 0.03, 15 leaves, unlimited depth,
class_weight balanced, n_jobs 1, seed 42); target encoder and median imputer fitted
inside each training fold. The baseline must reproduce a27's fold values exactly.

  1. Weighting (Table 7): unit, PCA first-component, standardised equal-variance.
  2. Threshold (Table 8): median, 40th and 60th percentiles, tertile extremes.
  3. Continuous formulation (Section 4.9.2): LightGBM regression, R^2 over 10 x 5 KFold.
  4. Missing data (Section 4.9.3): Likert mode imputation, listwise deletion, dropping
     imputed self-assessments, and the inclusive sample (blank-AI firms retained).
  5. Composite content (Section 4.9.4): fifth dimension, and the structural share of the
     lift above chance across the four constructions of a17.
  6. Fairness (Section 4.10): with and without the gender indicators; per-fold AUC,
     true-positive-rate gap and selection-rate gap (female minus male, threshold 0.5).
  7. Encoding smoothing (Table A2): the 15-cell grid.
"""
import numpy as np
import pandas as pd
import lightgbm as lgb
from category_encoders import TargetEncoder
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score, r2_score
from sklearn.model_selection import RepeatedStratifiedKFold, RepeatedKFold
from sklearn.pipeline import Pipeline

from paths import RESULTS_DIR as OUT, DATA_DIR, RAW_PATH, REPO, SELF_NORM, SPEC
from a17_extended_composite import AGREEMENT_MAP, EXTRA_ITEMS, BASE_COLS

assert SPEC == "primary", "run under SME_SPEC=primary (the inclusive sample is read directly)"
RS = 42
FIXED_LGB = dict(n_estimators=100, learning_rate=0.03, num_leaves=15, max_depth=-1)
STRUCT = ["sector", "state", "employees", "revenue", "how_long", "ownership_type"]
FULL_CATS = STRUCT + ["company_digital_use", "digital_proficiency"]
BINS = ["gender_female", "gender_male"]
SUBS = ["S_usage_n", "S_awareness_n", "S_perception_n", "S_self_n"]


def pipe(cats, encoder_kw=None, regression=False):
    if regression:
        model = lgb.LGBMRegressor(objective="regression", n_jobs=1, random_state=RS, verbose=-1, **FIXED_LGB)
    else:
        model = lgb.LGBMClassifier(objective="binary", class_weight="balanced", n_jobs=1,
                                   random_state=RS, verbose=-1, **FIXED_LGB)
    return Pipeline([("encoder", TargetEncoder(cols=list(cats), **(encoder_kw or {}))),
                     ("imputer", SimpleImputer(strategy="median")),
                     ("clf", model)])


def cv_folds(X, y, cats=FULL_CATS, bins=BINS, encoder_kw=None, extra=None):
    """Per-fold ROC-AUC (and optional per-fold extras) over 10 x 5 repeated stratified CV."""
    cols = list(cats) + list(bins)
    rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=RS)
    rows = []
    for k, (tr, te) in enumerate(rskf.split(X, y)):
        m = pipe(cats, encoder_kw).fit(X.iloc[tr][cols], y.iloc[tr])
        p = m.predict_proba(X.iloc[te][cols])[:, 1]
        row = {"fold": k, "auc": roc_auc_score(y.iloc[te], p)}
        if extra is not None:
            row.update(extra(X.iloc[te], y.iloc[te].values, p))
        rows.append(row)
    return pd.DataFrame(rows)


def summ(f, col="auc"):
    return f[col].mean(), f[col].std(ddof=1)


def main():
    X = pd.read_parquet(DATA_DIR / "X.parquet")
    y = pd.read_parquet(DATA_DIR / "y.parquet")["y"]
    subs = pd.read_parquet(DATA_DIR / "subscores.parquet")
    assert (X.index == y.index).all() and (subs.index == y.index).all()
    rows, folds_out = [], []

    def record(section, variant, n, f, single=None, **kw):
        mean, sd = summ(f)
        rows.append({"section": section, "variant": variant, "n": n, "cv_mean": mean, "cv_sd": sd,
                     "cv_min": f.auc.min(), "cv_max": f.auc.max(), "single_split_test_auc": single, **kw})
        folds_out.append(f.assign(section=section, variant=variant))
        print(f"  {section:<10} {variant:<44} n={n:>5,}  CV {mean:.4f} ({sd:.4f})"
              + (f"   single split {single:.4f}" if single is not None else ""))
        return mean

    # ── baseline: must equal a27 part D, fixed S+U+P, fold by fold ───────────────────────
    base = cv_folds(X, y)
    a27 = pd.read_csv(OUT / "a27_repeated_cv_folds.csv")
    a27 = a27[(a27.config == "fixed") & (a27.feature_set == "S+U+P")].sort_values("fold").auc.values
    assert np.allclose(base.auc.values, a27, atol=1e-12), "baseline does not reproduce a27"
    print("Baseline reproduces a27 part D fold by fold.")
    record("baseline", "Primary specification (unit weights, median)", len(y), base, 0.711520)

    # ── 1. weighting (a23) ──────────────────────────────────────────────────────────────
    w = pd.read_csv(OUT / "a23_weighting_sensitivity.csv").set_index("Weighting")["Test ROC-AUC"]
    pca = PCA(n_components=1).fit(subs[SUBS].values)
    pw = pca.components_[0]
    pw = -pw if pw.sum() < 0 else pw
    z = (subs[SUBS] - subs[SUBS].mean()) / subs[SUBS].std()
    for name, comp in [("Unit weights (current)", subs[SUBS].sum(axis=1)),
                       ("PCA first-component", pd.Series(subs[SUBS].values @ pw, index=subs.index)),
                       ("Standardised equal-var", z.sum(axis=1))]:
        yy = (comp >= comp.median()).astype(np.int8)
        if name.startswith("Unit"):
            assert (yy.values == y.values).all()
        record("weighting", name, len(yy), base if name.startswith("Unit") else cv_folds(X, yy), w[name])

    # ── 2. threshold (a24) ──────────────────────────────────────────────────────────────
    t = pd.read_csv(OUT / "a24_threshold_sensitivity.csv").set_index("Threshold scheme")["Test ROC-AUC"]
    comp = subs[SUBS].sum(axis=1)
    for name, q in [("40th percentile", 0.40), ("60th percentile", 0.60)]:
        yy = (comp >= comp.quantile(q)).astype(np.int8)
        record("threshold", name, len(yy), cv_folds(X, yy), t[name])
    q33, q67 = comp.quantile(1 / 3), comp.quantile(2 / 3)
    msk = (comp <= q33) | (comp >= q67)
    yy = pd.Series(np.where(comp >= q67, 1, 0), index=comp.index, dtype=np.int8)[msk]
    record("threshold", "Tertile extremes", len(yy), cv_folds(X.loc[msk], yy), t["Tertile extremes"])

    # ── 3. continuous formulation (a24b) ────────────────────────────────────────────────
    cols = FULL_CATS + BINS
    r2 = []
    for k, (tr, te) in enumerate(RepeatedKFold(n_splits=5, n_repeats=10, random_state=RS).split(X)):
        m = pipe(FULL_CATS, regression=True).fit(X.iloc[tr][cols], comp.iloc[tr])
        r2.append(r2_score(comp.iloc[te], m.predict(X.iloc[te][cols])))
    r2 = np.array(r2)
    rows.append({"section": "continuous", "variant": "LightGBM regression R2", "n": len(comp),
                 "cv_mean": r2.mean(), "cv_sd": r2.std(ddof=1), "cv_min": r2.min(), "cv_max": r2.max(),
                 "single_split_test_auc": np.nan})
    print(f"  continuous LightGBM regression R2  CV {r2.mean():.4f} ({r2.std(ddof=1):.4f})")

    # ── 4. missing data (m3) and the inclusive sample (m2) ───────────────────────────────
    m3 = pd.read_csv(OUT / "m3_missing_sensitivity.csv").set_index("Scheme")["AUC"]
    raw = pd.read_excel(RAW_PATH, header=0).iloc[1:].reset_index(drop=True)
    agree = next(c for c in raw.columns if "rate your level of agreement" in str(c).lower())
    likert = raw[agree].map({"Strongly Disagree": 1, "Disagree": 2, "Neutral": 3,
                             "Agree": 4, "Strongly Agree": 5}).loc[subs.index]
    norm = (lambda v: (v - 1) / 4) if SELF_NORM == "minmax" else (lambda v: v / 5.0)
    assert np.allclose(norm(likert.fillna(3).astype(float)), subs["S_self_n"]), "Likert column mismatch"
    rest = subs["S_usage_n"] + subs["S_awareness_n"] + subs["S_perception_n"]
    c_mode = rest + norm(likert.fillna(likert.mode().iloc[0]).astype(float))
    record("missing", "Likert missing = mode", len(y), cv_folds(X, (c_mode >= c_mode.median()).astype(np.int8)),
           m3["Likert missing = mode"])
    lw = ~X.isna().any(axis=1)
    record("missing", "Listwise deletion", int(lw.sum()), cv_folds(X.loc[lw], y.loc[lw]), m3["Listwise deletion"])
    kn = likert.notna()
    c_kn = rest[kn] + norm(likert[kn].astype(float))
    record("missing", "Drop missing self-assess", int(kn.sum()),
           cv_folds(X.loc[kn], (c_kn >= c_kn.median()).astype(np.int8)), m3["Drop missing self-assess"])
    inc = REPO / "analysis" / "data_inclusive"
    Xi, yi = pd.read_parquet(inc / "X.parquet"), pd.read_parquet(inc / "y.parquet")["y"]
    li = pd.read_csv(REPO / "analysis" / "results_inclusive" / "m5_leaderboard_with_ci.csv").set_index("Model")
    record("missing", "Inclusive sample (blank-AI firms retained)", len(yi), cv_folds(Xi, yi),
           li.loc["LightGBM", "ROC-AUC"])

    # ── 5. composite content (a17) ──────────────────────────────────────────────────────
    a17 = pd.read_csv(OUT / "a17_share_stability.csv")
    extra = pd.DataFrame({nm: raw.iloc[:, ix].map(AGREEMENT_MAP) for ix, nm in EXTRA_ITEMS.items()}).loc[subs.index]
    extra_f = extra.fillna(3).astype(float)
    complete = extra.notna().all(axis=1)
    for tag, msk in [("all rows (missing imputed to Neutral)", pd.Series(True, index=extra.index)),
                     ("complete cases on all four items", complete)]:
        s, Xs, ex = subs.loc[msk], X.loc[msk], extra_f.loc[msk]
        for name, frame, cs in [("Baseline (4 dimensions)", s[BASE_COLS].copy(), BASE_COLS),
                                ("B: fifth dimension", s[BASE_COLS].assign(S_datacap_n=(ex.mean(axis=1) - 1) / 4),
                                 BASE_COLS + ["S_datacap_n"])]:
            cc = frame[cs].sum(axis=1)
            yv = (cc >= cc.median()).astype(np.int8)
            ref = a17[(a17.Sample == tag) & (a17.Composite == name)].iloc[0]
            if tag.startswith("all") and name.startswith("Baseline"):
                f_full = base
                f_s = cv_folds(Xs, yv, cats=STRUCT)
                assert np.allclose(f_s.auc.values, pd.read_csv(OUT / "a27_repeated_cv_folds.csv").query(
                    "config == 'fixed' and feature_set == 'S'").sort_values("fold").auc.values, atol=1e-12)
            else:
                f_full, f_s = cv_folds(Xs, yv), cv_folds(Xs, yv, cats=STRUCT)
            ms, mf = summ(f_s)[0], summ(f_full)[0]
            share = (ms - 0.5) / (mf - 0.5)
            fold_share = ((f_s.auc.values - 0.5) / (f_full.auc.values - 0.5))
            record("composite", f"{name} | {tag} | full set", int(msk.sum()), f_full, ref["AUC full"],
                   cv_structural_mean=ms, cv_structural_share=share,
                   single_split_share=ref["Structural share of lift"],
                   fold_share_mean=fold_share.mean(), fold_share_sd=fold_share.std(ddof=1))

    # ── 6. fairness (m11) ───────────────────────────────────────────────────────────────
    ev = pd.read_csv(OUT / "m11_gender_evidence.csv").iloc[0]

    def gaps(Xte, yte, p):
        pred = (p >= 0.5).astype(int)
        fem, mal = (Xte["gender_female"] == 1).values, (Xte["gender_male"] == 1).values
        tpr = lambda g: pred[g & (yte == 1)].mean()
        return {"tpr_female": tpr(fem), "tpr_male": tpr(mal), "tpr_gap": tpr(fem) - tpr(mal),
                "sel_female": pred[fem].mean(), "sel_male": pred[mal].mean(),
                "sel_gap": pred[fem].mean() - pred[mal].mean()}
    with_g = cv_folds(X, y, extra=gaps)
    assert np.allclose(with_g.auc.values, base.auc.values, atol=1e-12)
    without_g = cv_folds(X, y, bins=[], extra=gaps)
    for name, f, single in [("with gender", with_g, ev["auc_with_gender"]),
                            ("without gender", without_g, ev["auc_without_gender"])]:
        record("fairness", name, len(y), f, single,
               tpr_gap_mean=f.tpr_gap.mean(), tpr_gap_sd=f.tpr_gap.std(ddof=1),
               sel_gap_mean=f.sel_gap.mean(), sel_gap_sd=f.sel_gap.std(ddof=1),
               tpr_female=f.tpr_female.mean(), tpr_male=f.tpr_male.mean())
    d = with_g.auc.values - without_g.auc.values
    from a27_review_robustness import nadeau_bengio
    n_test = len(y) // 5
    t_, p_ = nadeau_bengio(d, len(y) - n_test, n_test)
    print(f"  fairness  AUC cost of dropping gender: mean {d.mean():+.4f}, positive in {(d > 0).mean():.0%} "
          f"of folds, corrected t = {t_:.2f}, p = {p_:.4f}")
    rows.append({"section": "fairness", "variant": "with minus without gender", "n": len(y),
                 "cv_mean": d.mean(), "cv_sd": d.std(ddof=1), "cv_min": d.min(), "cv_max": d.max(),
                 "share_positive": (d > 0).mean(), "nb_t": t_, "nb_p": p_})

    # ── 7. encoding grid (a16, Table A2) ────────────────────────────────────────────────
    enc = pd.read_csv(OUT / "encoding_sensitivity.csv")
    for _, r in enc.iterrows():
        kw = dict(min_samples_leaf=int(r.min_samples_leaf), smoothing=float(r.smoothing))
        f = base if r.is_default else cv_folds(X, y, encoder_kw=kw)
        if r.is_default:
            assert np.allclose(cv_folds(X, y, encoder_kw=kw).auc.values, base.auc.values, atol=1e-12)
        record("encoding", f"min_samples_leaf={kw['min_samples_leaf']}, smoothing={int(kw['smoothing'])}",
               len(y), f, r["Test ROC-AUC"], min_samples_leaf=kw["min_samples_leaf"],
               smoothing=kw["smoothing"], is_default=bool(r.is_default))

    res = pd.DataFrame(rows)
    res.to_csv(OUT / "a28_repeated_cv_sensitivity.csv", index=False)
    pd.concat(folds_out).to_csv(OUT / "a28_repeated_cv_folds.csv", index=False)
    e = res[res.section == "encoding"]
    with open(OUT / "a28_summary.txt", "w") as fh:
        fh.write(f"Specification: {SPEC}   n = {len(y):,}   10 x 5 repeated stratified CV, LightGBM fixed\n\n")
        fh.write(res.drop(columns=["cv_min", "cv_max"]).to_string(index=False, float_format=lambda v: f"{v:.4f}"))
        fh.write(f"\n\nEncoding grid: CV mean ranges {e.cv_mean.min():.4f} to {e.cv_mean.max():.4f} "
                 f"(max deviation from default {(e.cv_mean - base.auc.mean()).abs().max():.4f}); "
                 f"single-split range {e.single_split_test_auc.min():.4f} to {e.single_split_test_auc.max():.4f}\n")
        fh.write(f"Fairness: dropping gender costs {d.mean():+.4f} AUC (positive in {(d > 0).mean():.0%} of folds; "
                 f"corrected t = {t_:.2f}, p = {p_:.4f})\n")
    print(f"\n[Saved] {OUT}/a28_repeated_cv_sensitivity.csv, a28_repeated_cv_folds.csv, a28_summary.txt")


if __name__ == "__main__":
    main()
