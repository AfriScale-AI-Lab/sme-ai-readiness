"""
What changes when the tool-use sub-score counts all nine AI tools (Section 4.9.4).

The paper's label counts the first eight tools in question 14 of the survey. This
script compares it with a label that also counts the ninth: how many firms change
label, ROC-AUC over 10 x 5 repeated cross-validation for the three nested feature
sets, and Test ROC-AUC on the redrawn split and on the original Test firms.

Needs build_data.py run with SME_SPEC=primary and with SME_SPEC=nine_tools.
Usage:  SME_SPEC=nine_tools python a31_nine_tools.py

Outputs
  a31_nine_tools.csv   ROC-AUC by label and feature set
  a31_summary.txt      label changes, and the score on the original Test firms
"""
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold, train_test_split

from paths import REPO, RESULTS_DIR as OUT, SPEC, RANDOM_STATE as RS
from a27_review_robustness import FIXED_LGB, SETS, pipe

assert SPEC == "nine_tools", "run under SME_SPEC=nine_tools (the primary sample is read directly)"

LABELS = {"primary": "eight tools (paper)", "nine_tools": "nine tools"}
STEPS = ["S", "S+U", "S+U+P"]


def load(spec):
    folder = REPO / "analysis" / f"data_{spec}"
    return (pd.read_parquet(folder / "X.parquet"), pd.read_parquet(folder / "y.parquet")["y"],
            pd.read_parquet(folder / "subscores.parquet"))


def split(y):
    """The paper's split: 80% to fit (Training, then Validation) and 20% to test."""
    fit, test = train_test_split(y.index, test_size=0.20, random_state=RS, stratify=y)
    train, val = train_test_split(fit, test_size=0.25, random_state=RS, stratify=y.loc[fit])
    return train.append(val), test


def auc(X, y, step, fit, test):
    cats, bins = SETS[step]
    cols = cats + bins
    model = pipe("LightGBM", cats, **FIXED_LGB).fit(X.loc[fit, cols], y.loc[fit])
    return roc_auc_score(y.loc[test], model.predict_proba(X.loc[test, cols])[:, 1])


def main():
    data = {spec: load(spec) for spec in LABELS}
    X, y8, _ = data["primary"]
    X9, y9, _ = data["nine_tools"]
    assert X.equals(X9), "the two labels must cover the same firms, with the same features"

    rows = []
    for spec, label in LABELS.items():
        y = data[spec][1]
        fit, test = split(y)
        folds = list(RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=RS).split(X, y))
        for step in STEPS:
            cv = pd.Series([auc(X, y, step, X.index[a], X.index[b]) for a, b in folds])
            rows.append({"label": label, "feature_set": step, "cv_mean": cv.mean(), "cv_sd": cv.std(ddof=1),
                         "test_auc": auc(X, y, step, fit, test)})
            print(f"  {label:<20} {step:<6} repeated CV {cv.mean():.4f} ({cv.std(ddof=1):.4f})   "
                  f"Test {rows[-1]['test_auc']:.4f}")
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "a31_nine_tools.csv", index=False)

    # The new label also redraws the Test partition. Keeping the paper's Test firms
    # separates the effect of the label from the effect of the split.
    fit, test = split(y8)
    same = {step: auc(X, y9, step, fit, test) for step in STEPS}

    changed = y8 != y9
    cv = res.pivot(index="feature_set", columns="label", values="cv_mean")
    shift = (cv["nine tools"] - cv["eight tools (paper)"]).abs().max()
    lines = [f"Firms: {len(y8):,}",
             f"Firms whose label changes: {changed.sum()} ({changed.mean():.1%}); "
             f"Low to High {int((changed & (y9 == 1)).sum())}, High to Low {int((changed & (y9 == 0)).sum())}",
             f"Largest change in mean ROC-AUC over the repeated splits: {shift:.4f}",
             "Nine tools, original Test firms: "
             + ", ".join(f"{step} {value:.4f}" for step, value in same.items())]
    for spec, label in LABELS.items():
        s = data[spec][2]
        lines.append(f"{label}: highest S_usage {s['S_usage_n'].max():.4f}, composite "
                     f"{s['composite'].min():.4f} to {s['composite'].max():.4f}, median {s['composite'].median():.4f}, "
                     f"High {int(data[spec][1].sum()):,}")
        part = cv[label]
        lines.append(f"{label}: structural share of the lift over the repeated splits "
                     f"{(part['S'] - 0.5) / (part['S+U+P'] - 0.5):.1%}")
    (OUT / "a31_summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(lines))
    print(f"\n[Saved] {OUT}/a31_nine_tools.csv, a31_summary.txt")


if __name__ == "__main__":
    main()
