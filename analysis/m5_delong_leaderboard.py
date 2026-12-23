"""
Model comparison on the held-out Test partition (Section 4.7, Tables 4 and 5,
Figures D4 to D6).

Fits all seven models with the settings in Table 3 and reports:
  - 2,000-replicate bootstrap 95% CIs for each metric
  - DeLong tests for each pair of the top four models by ROC-AUC
  - confusion matrices at a predicted probability of 0.5

SVM-RBF with probability estimates takes most of the run time.
"""
import time
import numpy as np
import pandas as pd
from pathlib import Path
import scipy.stats as st

from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import (
    RandomForestClassifier, ExtraTreesClassifier,
    StackingClassifier, HistGradientBoostingClassifier,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    roc_auc_score, average_precision_score, accuracy_score,
    f1_score, precision_score, recall_score,
)
from category_encoders import TargetEncoder
import lightgbm as lgb

RANDOM_STATE = 42
from paths import RESULTS_DIR as OUT, DATA_DIR, RAW_PATH
from bootstrap_util import bootstrap_ci as bootstrap_ci_metric

CAT_COLS = [
    "sector", "how_long", "state", "employees", "revenue",
    "ownership_type", "digital_proficiency", "company_digital_use",
]


def make_pipe(clf, scaler=False):
    steps = [
        ("encoder", TargetEncoder(cols=CAT_COLS)),
        ("imputer", SimpleImputer(strategy="median")),
    ]
    if scaler:
        steps.append(("scaler", StandardScaler()))
    steps.append(("clf", clf))
    return Pipeline(steps)


# Hyperparameters (Table 3)
def make_knn():
    return make_pipe(
        KNeighborsClassifier(n_neighbors=75, metric="manhattan", weights="uniform", n_jobs=-1),
        scaler=True,
    )


def make_lgb():
    return make_pipe(
        lgb.LGBMClassifier(
            n_estimators=100, learning_rate=0.03, num_leaves=15, max_depth=-1,
            objective="binary", class_weight="balanced",
            random_state=RANDOM_STATE, verbose=-1, n_jobs=1,
        )
    )


def make_rf():
    return make_pipe(
        RandomForestClassifier(
            n_estimators=200, max_depth=5, min_samples_split=2, max_features="sqrt",
            class_weight="balanced", random_state=RANDOM_STATE, n_jobs=1,
        )
    )


def make_et():
    return make_pipe(
        ExtraTreesClassifier(
            n_estimators=200, max_depth=8, min_samples_split=2, max_features="sqrt",
            class_weight="balanced", random_state=RANDOM_STATE, n_jobs=1,
        )
    )


def make_hgb():
    return make_pipe(
        HistGradientBoostingClassifier(
            max_iter=200, learning_rate=0.01, max_leaf_nodes=15,
            min_samples_leaf=20, random_state=RANDOM_STATE,
        )
    )


def make_svm():
    return make_pipe(
        SVC(C=0.1, gamma=0.01, kernel="rbf", probability=True,
            class_weight="balanced", random_state=RANDOM_STATE),
        scaler=True,
    )


META_LR_C = 10.0          # the notebook's tuned value (Table 3)


def make_meta_learner(C=META_LR_C):
    """
    The meta-learner exactly as notebook cell 35 defines it: a pipeline whose
    logistic regression is preceded by a StandardScaler, using the liblinear
    solver with balanced class weights.

    Both m5 and m10 build the stack from this one definition.
    """
    return Pipeline([
        ("scaler", StandardScaler()),
        ("meta_lr", LogisticRegression(
            solver="liblinear", class_weight="balanced",
            max_iter=1000, C=C, random_state=RANDOM_STATE,
        )),
    ])


def make_stack(knn_p, lgb_p, rf_p, et_p, hgb_p, svm_p):
    """Stacking ensemble replicating notebook cell 35 architecture."""
    knn_cal = CalibratedClassifierCV(knn_p, method="isotonic", cv=3, n_jobs=1)
    lgb_cal = CalibratedClassifierCV(lgb_p, method="isotonic", cv=3, n_jobs=1)
    rf_cal = CalibratedClassifierCV(rf_p, method="isotonic", cv=3, n_jobs=1)
    et_cal = CalibratedClassifierCV(et_p, method="isotonic", cv=3, n_jobs=1)
    hgb_cal = CalibratedClassifierCV(hgb_p, method="isotonic", cv=3, n_jobs=1)

    stack = StackingClassifier(
        estimators=[
            ("knn", knn_cal), ("lgb", lgb_cal), ("rf", rf_cal),
            ("et", et_cal), ("hgb", hgb_cal), ("svm", svm_p),
        ],
        final_estimator=make_meta_learner(),
        cv=5, stack_method="predict_proba", n_jobs=1, passthrough=False,
    )
    return stack


def delong_test(y_true, prob_a, prob_b):
    y_true = np.asarray(y_true).astype(int)
    prob_a = np.asarray(prob_a, dtype=float)
    prob_b = np.asarray(prob_b, dtype=float)

    order = np.argsort(-y_true, kind="stable")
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
        return roc_auc_score(y_true, prob_a), roc_auc_score(y_true, prob_b), np.nan, np.nan
    z = (aucs[0] - aucs[1]) / np.sqrt(var)
    p = 2 * (1 - st.norm.cdf(abs(z)))
    return float(aucs[0]), float(aucs[1]), float(z), float(p)


def main():
    print("Loading data...")
    X = pd.read_parquet(DATA_DIR / "X.parquet")
    y = pd.read_parquet(DATA_DIR / "y.parquet")["y"]

    X_tv, X_test, y_tv, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y,
    )
    X_train, X_cv, y_train, y_cv = train_test_split(
        X_tv, y_tv, test_size=0.25, random_state=RANDOM_STATE, stratify=y_tv,
    )
    X_fit = pd.concat([X_train, X_cv])
    y_fit = pd.concat([y_train, y_cv])
    print(f"  Fit: {len(X_fit):,}, Test: {len(X_test):,}\n")

    # Retrain all 6 base learners + stack
    models = {
        "k-NN":                make_knn(),
        "LightGBM":            make_lgb(),
        "Random Forest":       make_rf(),
        "Extra Trees":         make_et(),
        "HistGradientBoosting": make_hgb(),
        "SVM-RBF":             make_svm(),
    }

    predictions = {}
    print("Training base models...")
    for name, m in models.items():
        t0 = time.time()
        m.fit(X_fit, y_fit)
        pp = m.predict_proba(X_test)[:, 1]
        # Threshold metrics classify at predicted probability >= 0.5 for every model, the same
        # rule the confusion matrices (Figure D5) use. SVC.predict() thresholds the decision
        # function, not the Platt-scaled probability, so for the SVM the two rules disagree on a
        # few firms.
        pred = (pp >= 0.5).astype(int)
        elapsed = time.time() - t0
        auc = roc_auc_score(y_test, pp)
        predictions[name] = (pp, pred)
        print(f"  {name:>22} : AUC = {auc:.4f}   ({elapsed:.0f}s)")

    print("\nTraining Stacking Ensemble...")
    t0 = time.time()
    stack = make_stack(*(models[n] for n in ["k-NN", "LightGBM", "Random Forest",
                                             "Extra Trees", "HistGradientBoosting", "SVM-RBF"]))
    stack.fit(X_fit, y_fit)
    stack_pp = stack.predict_proba(X_test)[:, 1]
    stack_pred = (stack_pp >= 0.5).astype(int)
    predictions["Stacking Ensemble"] = (stack_pp, stack_pred)
    elapsed = time.time() - t0
    print(f"  Stacking Ensemble : AUC = {roc_auc_score(y_test, stack_pp):.4f}   ({elapsed:.0f}s)")

    # Build leaderboard with CIs
    print("\nComputing bootstrap CIs (2000 replicates)...")
    rows = []
    for name in list(models.keys()) + ["Stacking Ensemble"]:
        pp, pred = predictions[name]
        row = {"Model": name}
        for metric_name, scorer, arg in [
            ("ROC-AUC", roc_auc_score, pp),
            ("PR-AUC", average_precision_score, pp),
            ("F1", f1_score, pred),
            ("Precision", precision_score, pred),
            ("Recall", recall_score, pred),
            ("Accuracy", accuracy_score, pred),
        ]:
            pt = scorer(y_test, arg)
            m, lo, hi = bootstrap_ci_metric(scorer, y_test.values, arg)
            row[metric_name] = pt
            row[f"{metric_name} CI"] = f"[{lo:.4f}, {hi:.4f}]"
        rows.append(row)

    lb = pd.DataFrame(rows).sort_values("ROC-AUC", ascending=False)
    lb.to_csv(OUT / "m5_leaderboard_with_ci.csv", index=False)

    print("\n" + "=" * 100)
    print("LEADERBOARD WITH BOOTSTRAP 95% CIs")
    print("=" * 100)
    display_cols = ["Model", "ROC-AUC", "ROC-AUC CI", "PR-AUC", "PR-AUC CI",
                    "F1", "F1 CI", "Precision", "Precision CI",
                    "Recall", "Recall CI", "Accuracy", "Accuracy CI"]
    print(lb[display_cols[:5]].to_string(index=False))

    # DeLong tests between top 4 models
    top4 = lb.head(4)["Model"].tolist()
    print(f"\n{'=' * 70}\nDeLong pairwise tests (top 4 models)\n{'=' * 70}")
    delong_rows = []
    for i in range(len(top4)):
        for j in range(i + 1, len(top4)):
            a, b = top4[i], top4[j]
            auc_a, auc_b, z, p = delong_test(y_test.values, predictions[a][0], predictions[b][0])
            # Sign convention (see bootstrap_util): Delta = AUC_A - AUC_B, the
            # same difference the z statistic is computed for. Models are ordered by
            # descending AUC, so A is the better model and both are positive.
            delta = auc_a - auc_b
            print(f"  {a:>22}  vs  {b:<22}  ΔAUC = {delta:+.4f}   "
                  f"z = {z:+.3f}   p = {p:.3f}   {'sig' if p<0.05 else 'ns'}")
            delong_rows.append({
                "Model A": a, "Model B": b,
                "AUC A": auc_a, "AUC B": auc_b,
                "Delta AUC": delta, "z": z, "p": p,
                "sig at 0.05": p < 0.05,
            })
    pd.DataFrame(delong_rows).to_csv(OUT / "m5_delong_pairwise.csv", index=False)

    # Save probabilities for downstream use
    prob_df = pd.DataFrame({n: predictions[n][0] for n in predictions.keys()},
                           index=y_test.index)
    prob_df["y_test"] = y_test.values
    prob_df.to_csv(OUT / "m5_test_probabilities.csv")
    # Confusion matrices from the same predictions as the leaderboard (Figure D5 / Table 4).
    cm_rows = []
    for n in predictions:
        pred = predictions[n][1]
        for a_ in (0, 1):
            for b_ in (0, 1):
                cm_rows.append({"Model": n, "actual": a_, "predicted": b_,
                                "count": int(((y_test.values == a_) & (pred == b_)).sum())})
    pd.DataFrame(cm_rows).to_csv(OUT / "m5_confusion_matrices.csv", index=False)

    print(f"\n[Saved] {OUT}/m5_leaderboard_with_ci.csv")
    print(f"[Saved] {OUT}/m5_delong_pairwise.csv")
    print(f"[Saved] {OUT}/m5_test_probabilities.csv")


if __name__ == "__main__":
    main()
