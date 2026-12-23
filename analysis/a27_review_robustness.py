"""
Robustness of the feature-set ablation (Section 4.4, Table 2).

  A. Per-feature-set retuning. The main ablation holds the hyperparameters fixed.
     Here each feature set is retuned with exactly the notebook's protocol
     (HalvingRandomSearchCV, 50 candidates, factor 3, min_resources 300,
     PredefinedSplit on the validation partition, ROC-AUC, seed 42, refit on
     Train + Validation), then evaluated once on the same Test partition.
  B. Every model family on the structural set. The six base learners are each
     retuned on S with their own notebook search (k-NN 20, LightGBM 50,
     Random Forest 40, Extra Trees 30, HistGradientBoosting 30, SVM-RBF 6) and
     evaluated on Test.
  C. Reverse-order ablation: P, then P+U, then P+U+S (= the full set).
  D. Beyond one split: 10 x 5 repeated stratified cross-validation over the
     whole primary sample, LightGBM, fixed and per-set retuned configurations.
     Increments are tested with the corrected resampled t-test (Nadeau and
     Bengio, 2003), which accounts for the overlap between training sets.
  E. Ordinal encoding: the five ordinal variables (employees, revenue, years in
     operation, digital proficiency, company digital use) entered as integer
     ranks instead of target encoding; nominal variables stay target-encoded.
  F. The in-sample R^2 of 0.229 (Section 3.5.1): definition and sample size.
"""
import numpy as np
import pandas as pd
import lightgbm as lgb
import scipy.stats as st
from category_encoders import TargetEncoder
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.experimental import enable_halving_search_cv  # noqa: F401
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.model_selection import (train_test_split, PredefinedSplit, RandomizedSearchCV,
                                     HalvingRandomSearchCV, RepeatedStratifiedKFold)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from paths import RESULTS_DIR as OUT, DATA_DIR, SPEC
from bootstrap_util import bootstrap_ci_auc
from a11_ablation import delong_test
from a12_overlap import to_ordinal, DIGITAL_PROF_ORDER, COMPANY_USE_ORDER

RS = 42
STRUCT_CATS = ["sector", "state", "employees", "revenue", "how_long", "ownership_type"]
BINS = ["gender_female", "gender_male"]
SETS = {                                   # name -> (categorical columns, binary columns)
    "S": (STRUCT_CATS, BINS),
    "S+U": (STRUCT_CATS + ["company_digital_use"], BINS),
    "S+U+P": (STRUCT_CATS + ["company_digital_use", "digital_proficiency"], BINS),
    "P": (["digital_proficiency"], []),
    "P+U": (["digital_proficiency", "company_digital_use"], []),
}
FIXED_LGB = dict(n_estimators=100, learning_rate=0.03, num_leaves=15, max_depth=-1)

GRIDS = {   # the notebook's grids and budgets (cells 23 to 33)
    "k-NN": ({"clf__n_neighbors": [15, 25, 35, 50, 75], "clf__weights": ["uniform", "distance"],
              "clf__metric": ["minkowski", "manhattan"]}, 20, False),
    "LightGBM": ({"clf__n_estimators": [100, 200, 400, 800], "clf__learning_rate": [0.01, 0.03, 0.05, 0.1],
                  "clf__num_leaves": [15, 31, 63], "clf__max_depth": [-1, 5, 10],
                  "clf__min_child_samples": [10, 20, 50], "clf__reg_alpha": [0.0, 0.1, 1.0],
                  "clf__reg_lambda": [0.0, 0.1, 1.0]}, 50, True),
    "Random Forest": ({"clf__n_estimators": [100, 200, 400], "clf__max_depth": [None, 5, 10, 20],
                       "clf__min_samples_split": [2, 5, 10, 20], "clf__min_samples_leaf": [1, 5, 10],
                       "clf__max_features": ["sqrt", 0.5, 0.75]}, 40, True),
    "Extra Trees": ({"clf__n_estimators": [200, 400, 600], "clf__max_depth": [None, 8, 15, 25],
                     "clf__min_samples_split": [2, 5, 10], "clf__max_features": ["sqrt", 0.5, 0.75]}, 30, True),
    "HistGradientBoosting": ({"clf__max_iter": [100, 200, 400], "clf__learning_rate": [0.01, 0.03, 0.1],
                              "clf__max_leaf_nodes": [15, 31, 63], "clf__max_depth": [None, 5, 10],
                              "clf__l2_regularization": [0.0, 0.1, 1.0],
                              "clf__min_samples_leaf": [20, 50, 100]}, 30, True),
    "SVM-RBF": ({"clf__C": [0.1, 1.0, 10.0], "clf__kernel": ["rbf"], "clf__gamma": ["scale", 0.01, 0.1]}, 6, False),
}


def base_clf(model, **kw):
    if model == "k-NN":
        return KNeighborsClassifier(n_jobs=1, **kw)
    if model == "LightGBM":
        return lgb.LGBMClassifier(objective="binary", class_weight="balanced", n_jobs=1,
                                  random_state=RS, verbose=-1, **kw)
    if model == "Random Forest":
        return RandomForestClassifier(class_weight="balanced", n_jobs=1, random_state=RS, **kw)
    if model == "Extra Trees":
        return ExtraTreesClassifier(class_weight="balanced", n_jobs=1, random_state=RS, **kw)
    if model == "HistGradientBoosting":
        return HistGradientBoostingClassifier(random_state=RS, **kw)
    if model == "SVM-RBF":
        return SVC(probability=True, class_weight="balanced", random_state=RS, **kw)
    raise ValueError(model)


def pipe(model, cats, encoder="target", ordinal_cols=(), **kw):
    steps = []
    if encoder == "target":
        steps.append(("encoder", TargetEncoder(cols=list(cats))))
    else:                                    # ordinal: only the nominal columns are target-encoded
        steps.append(("encoder", TargetEncoder(cols=[c for c in cats if c not in ordinal_cols])))
    steps.append(("imputer", SimpleImputer(strategy="median")))
    if model in ("k-NN", "SVM-RBF"):
        steps.append(("scaler", StandardScaler()))
    steps.append(("clf", base_clf(model, **kw)))
    return Pipeline(steps)


def search(model, cats, X_tune, y_tune, cv_tune):
    grid, budget, halving = GRIDS[model]
    common = dict(scoring="roc_auc", cv=cv_tune, n_jobs=-1, verbose=0, random_state=RS, refit=True)
    if halving:
        s = HalvingRandomSearchCV(pipe(model, cats), param_distributions=grid, n_candidates=budget,
                                  min_resources=300, factor=3, **common)
    else:
        s = RandomizedSearchCV(pipe(model, cats), param_distributions=grid, n_iter=budget, **common)
    s.fit(X_tune, y_tune)
    return s


def nadeau_bengio(d, n_train, n_test):
    """Corrected resampled t-test for the mean of k x r paired CV differences."""
    d = np.asarray(d, float)
    J = len(d)
    var = d.var(ddof=1)
    t = d.mean() / np.sqrt((1.0 / J + n_test / n_train) * var)
    p = 2 * st.t.sf(abs(t), df=J - 1)
    return t, p


def main():
    X = pd.read_parquet(DATA_DIR / "X.parquet")
    y = pd.read_parquet(DATA_DIR / "y.parquet")["y"]
    X_tv, X_test, y_tv, y_test = train_test_split(X, y, test_size=0.20, random_state=RS, stratify=y)
    X_train, X_cv, y_train, y_cv = train_test_split(X_tv, y_tv, test_size=0.25, random_state=RS, stratify=y_tv)
    X_tune = pd.concat([X_train, X_cv])
    y_tune = pd.concat([y_train, y_cv])
    cv_tune = PredefinedSplit(np.concatenate([np.full(len(X_train), -1), np.zeros(len(X_cv))]).astype(int))

    rows, probs, best = [], {}, {}

    def record(part, model, name, config, p, best_params=None, val_auc=None):
        auc = roc_auc_score(y_test, p)
        _, lo, hi = bootstrap_ci_auc(y_test, p)
        rows.append({"part": part, "model": model, "feature_set": name, "config": config,
                     "test_auc": auc, "ci_lo": lo, "ci_hi": hi, "pr_auc": average_precision_score(y_test, p),
                     "val_auc": val_auc, "best_params": best_params})
        probs[(model, name, config)] = p

    # A and C: LightGBM, fixed and retuned, forward and reverse rungs
    for name, (cats, bins) in SETS.items():
        cols = cats + bins
        fixed = pipe("LightGBM", cats, **FIXED_LGB).fit(X_tune[cols], y_tune)
        record("A/C", "LightGBM", name, "fixed", fixed.predict_proba(X_test[cols])[:, 1])
        s = search("LightGBM", cats, X_tune[cols], y_tune, cv_tune)
        bp = {k.replace("clf__", ""): v for k, v in s.best_params_.items()}
        best[name] = bp
        record("A/C", "LightGBM", name, "retuned", s.predict_proba(X_test[cols])[:, 1], bp, s.best_score_)
        print(f"LightGBM {name:6s} fixed {rows[-2]['test_auc']:.4f}   retuned {rows[-1]['test_auc']:.4f}  {bp}")

    # B: every model family on the structural set, each retuned with its own search
    cats, bins = SETS["S"]
    cols = cats + bins
    for model in GRIDS:
        if model == "LightGBM":
            continue
        s = search(model, cats, X_tune[cols], y_tune, cv_tune)
        bp = {k.replace("clf__", ""): v for k, v in s.best_params_.items()}
        record("B", model, "S", "retuned", s.predict_proba(X_test[cols])[:, 1], bp, s.best_score_)
        print(f"{model:22s} S retuned {rows[-1]['test_auc']:.4f}  {bp}")

    res = pd.DataFrame(rows)
    res.to_csv(OUT / "a27_test_results.csv", index=False)

    # DeLong between adjacent rungs (forward and reverse), fixed and retuned
    dl = []
    for config in ("fixed", "retuned"):
        for a, b in [("S+U", "S"), ("S+U+P", "S+U"), ("S+U+P", "S"), ("P+U", "P"), ("S+U+P", "P+U")]:
            pa, pb = probs[("LightGBM", a, config)], probs[("LightGBM", b, config)]
            auc_a, auc_b, z, p = delong_test(y_test.values, pa, pb)
            dl.append({"config": config, "richer": a, "baseline": b, "auc_richer": auc_a,
                       "auc_baseline": auc_b, "delta": auc_a - auc_b, "z": z, "p": p})
    # every model family on S against LightGBM S (fixed hyperparameters, as in Table 2)
    for model in GRIDS:
        if model == "LightGBM":
            continue
        pa, pb = probs[(model, "S", "retuned")], probs[("LightGBM", "S", "fixed")]
        auc_a, auc_b, z, p = delong_test(y_test.values, pa, pb)
        dl.append({"config": "S across families", "richer": model, "baseline": "LightGBM (fixed)",
                   "auc_richer": auc_a, "auc_baseline": auc_b, "delta": auc_a - auc_b, "z": z, "p": p})
    dlt = pd.DataFrame(dl)
    pd.DataFrame({"|".join(k): v for k, v in probs.items()}, index=y_test.index).assign(y_test=y_test.values).to_csv(
        OUT / "a27_test_probabilities.csv")
    dlt.to_csv(OUT / "a27_delong.csv", index=False)

    # D: repeated stratified CV over the whole primary sample
    rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=RS)
    fold_rows = []
    for k, (tr, te) in enumerate(rskf.split(X, y)):
        for name, (cats, bins) in SETS.items():
            cols = cats + bins
            for config, params in (("fixed", FIXED_LGB), ("retuned", best[name])):
                m = pipe("LightGBM", cats, **params).fit(X.iloc[tr][cols], y.iloc[tr])
                fold_rows.append({"fold": k, "feature_set": name, "config": config,
                                  "auc": roc_auc_score(y.iloc[te], m.predict_proba(X.iloc[te][cols])[:, 1])})
    folds = pd.DataFrame(fold_rows)
    folds.to_csv(OUT / "a27_repeated_cv_folds.csv", index=False)
    n_test = len(y) // 5
    n_train = len(y) - n_test
    cv_summary, cv_steps = [], []
    for config in ("fixed", "retuned"):
        f = folds[folds.config == config].pivot(index="fold", columns="feature_set", values="auc")
        for name in SETS:
            single = res[(res.model == "LightGBM") & (res.feature_set == name) & (res.config == config)].test_auc.iloc[0]
            cv_summary.append({"config": config, "feature_set": name, "mean": f[name].mean(),
                               "sd": f[name].std(ddof=1), "min": f[name].min(), "max": f[name].max(),
                               "single_split_test_auc": single,
                               "single_split_percentile": (f[name] < single).mean() * 100})
        for a, b in [("S+U", "S"), ("S+U+P", "S+U"), ("S+U+P", "S"), ("P+U", "P"), ("S+U+P", "P+U")]:
            d = f[a] - f[b]
            t, p = nadeau_bengio(d, n_train, n_test)
            cv_steps.append({"config": config, "richer": a, "baseline": b, "mean_delta": d.mean(),
                             "sd_delta": d.std(ddof=1), "share_positive": (d > 0).mean(), "t": t, "p": p})
    pd.DataFrame(cv_summary).to_csv(OUT / "a27_repeated_cv_summary.csv", index=False)
    pd.DataFrame(cv_steps).to_csv(OUT / "a27_repeated_cv_steps.csv", index=False)

    # E: ordinal encoding of the five ordinal variables (LightGBM, fixed configuration)
    ords = {
        "employees": {"Micro (less than 10 employees)": 0, "Small (10-50 employees)": 1,
                      "Medium (51-200 employees)": 2, "Large (more than 200 employees)": 3},
        "revenue": {"less than 5 million": 0, "5 â€“ 10 million": 1, "10-100 million": 2,
                    "100million and above": 3},
        "how_long": {"(a) Less than 1 year": 0, "b) 1-2 years": 1, "c) 3-5 years": 2, "d) 6-10 years": 3,
                     "e) More than 10 years)": 4},          # "Other (please specify)" -> missing
    }
    Xo = X.copy()
    for c, mp in ords.items():
        unmapped = set(Xo[c].dropna().unique()) - set(mp) - {"Other (please specify)"}
        assert not unmapped, (c, unmapped)
        Xo[c] = Xo[c].map(mp).astype(float)
    Xo["digital_proficiency"] = to_ordinal(X["digital_proficiency"], DIGITAL_PROF_ORDER)
    Xo["company_digital_use"] = to_ordinal(X["company_digital_use"], COMPANY_USE_ORDER)
    assert Xo["digital_proficiency"].notna().sum() == X["digital_proficiency"].notna().sum()
    assert Xo["company_digital_use"].notna().sum() == X["company_digital_use"].notna().sum()
    ord_cols = ["employees", "revenue", "how_long", "digital_proficiency", "company_digital_use"]
    cats, bins = SETS["S+U+P"]
    cols = cats + bins
    Xo_tune, Xo_test = Xo.loc[X_tune.index], Xo.loc[X_test.index]
    m = pipe("LightGBM", cats, encoder="ordinal", ordinal_cols=ord_cols, **FIXED_LGB).fit(Xo_tune[cols], y_tune)
    p_ord = m.predict_proba(Xo_test[cols])[:, 1]
    auc_ord = roc_auc_score(y_test, p_ord)
    _, lo_o, hi_o = bootstrap_ci_auc(y_test, p_ord)
    p_tgt = probs[("LightGBM", "S+U+P", "fixed")]
    _, _, z_o, p_o = delong_test(y_test.values, p_tgt, p_ord)
    ord_cv = []
    for k, (tr, te) in enumerate(rskf.split(X, y)):
        mo = pipe("LightGBM", cats, encoder="ordinal", ordinal_cols=ord_cols, **FIXED_LGB).fit(Xo.iloc[tr][cols], y.iloc[tr])
        ord_cv.append(roc_auc_score(y.iloc[te], mo.predict_proba(Xo.iloc[te][cols])[:, 1]))
    f_fixed = folds[(folds.config == "fixed") & (folds.feature_set == "S+U+P")].sort_values("fold").auc.values
    d_ord = np.array(ord_cv) - f_fixed
    t_od, p_od = nadeau_bengio(d_ord, n_train, n_test)
    pd.DataFrame([{"test_auc_ordinal": auc_ord, "ci_lo": lo_o, "ci_hi": hi_o,
                   "test_auc_target": roc_auc_score(y_test, p_tgt), "delong_z": z_o, "delong_p": p_o,
                   "cv_mean_ordinal": np.mean(ord_cv), "cv_mean_target": f_fixed.mean(),
                   "cv_mean_delta": d_ord.mean(), "cv_t": t_od, "cv_p": p_od}]).to_csv(
        OUT / "a27_ordinal_encoding.csv", index=False)

    # F: the in-sample R^2 of 0.229
    subs = pd.read_parquet(DATA_DIR / "subscores.parquet")
    dp = to_ordinal(X["digital_proficiency"], DIGITAL_PROF_ORDER)
    cdu = to_ordinal(X["company_digital_use"], COMPANY_USE_ORDER)
    mask = dp.notna() & cdu.notna()
    Xf = np.column_stack([dp[mask], cdu[mask]])
    r2 = LinearRegression().fit(Xf, subs.loc[mask, "composite"]).score(Xf, subs.loc[mask, "composite"])

    with open(OUT / "a27_summary.txt", "w") as fh:
        fh.write(f"Specification: {SPEC}   n = {len(y):,}\n\nTest-set results (single split)\n")
        fh.write(res.drop(columns=["best_params"]).to_string(index=False, float_format="{:.4f}".format))
        fh.write("\n\nBest parameters\n" + "\n".join(f"  {r.model} {r.feature_set}: {r.best_params}"
                                                       for r in res.itertuples() if r.best_params))
        fh.write("\n\nDeLong (single split)\n" + dlt.to_string(index=False, float_format="{:.4f}".format))
        fh.write("\n\nRepeated 10 x 5 CV\n" + pd.DataFrame(cv_summary).to_string(index=False, float_format="{:.4f}".format))
        fh.write("\n\n" + pd.DataFrame(cv_steps).to_string(index=False, float_format="{:.4f}".format))
        fh.write(f"\n\nOrdinal encoding: test AUC {auc_ord:.4f} [{lo_o:.4f}, {hi_o:.4f}] vs target "
                 f"{roc_auc_score(y_test, p_tgt):.4f}; DeLong z = {z_o:.3f}, p = {p_o:.3f}; repeated CV "
                 f"{np.mean(ord_cv):.4f} vs {f_fixed.mean():.4f} (mean delta {d_ord.mean():+.4f}, t = {t_od:.2f}, "
                 f"p = {p_od:.3f})\n")
        fh.write(f"\nIn-sample OLS R^2 of composite on the two ordinal-coded features: {r2:.4f}  (n = {int(mask.sum()):,})\n")
    print(open(OUT / "a27_summary.txt").read())


if __name__ == "__main__":
    main()
