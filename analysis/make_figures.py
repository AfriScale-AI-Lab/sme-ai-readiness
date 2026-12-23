"""
Draws Figures D1, 2, 3, 4, 5, 6, 7, D2, D3, 8, D4 to D9 and E1 and Figure B1 from the files in results_primary/.

The file numbers keep the order of an earlier draft: fig_01.png is Figure D1 and
fig_17.png is Figure E1. Figure 1 comes from make_workflow_figure.py. Figure 2 (fig_02.png) also
needs data_primary/subscores.parquet, which build_data.py writes.

Each figure is drawn at the aspect ratio of the space it fills in the paper.

Usage:  SME_SPEC=primary python make_figures.py
Output: analysis/figures/fig_01.png ... fig_17.png, fig_B1.png
"""
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from paths import RESULTS_DIR as RES, DATA_DIR, REPO, SPEC

warnings.filterwarnings("ignore")
OUT = REPO / "analysis" / "figures"
OUT.mkdir(exist_ok=True)

# Slot aspect ratios, measured from the document's inline extents.
AR = {1: 2.632, 2: 2.559, 3: 3.476, 4: 2.419, 5: 1.592, 6: 1.465, 7: 1.296,
      8: 1.307, 9: 1.284, 10: 1.296, 11: 1.888, 12: 1.923, 13: 2.579,
      14: 2.131, 15: 1.281, 16: 1.625, 17: 1.648, "B1": 1.657}

WIDTH = 9.0
BLUE, ORANGE, GREY = "#2c6fbb", "#e07b39", "#6b7280"
plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.dpi": 200, "savefig.bbox": "tight", "savefig.dpi": 200,
})


def new_fig(key, w=WIDTH):
    fig = plt.figure(figsize=(w, w / AR[key]))
    return fig


def finish(fig, key):
    path = OUT / (f"fig_{key}.png" if isinstance(key, str)
                  else f"fig_{key:02d}.png")
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    print(f"  wrote {path.name}")


def demojibake(s):
    """
    The SurveyMonkey export is UTF-8 that was decoded as cp1252 somewhere
    upstream, so category labels carry artefacts such as 'â€“' for an en dash.
    Round-tripping through cp1252 recovers the intended characters. En dashes
    are then flattened to hyphens so axis labels stay legible at small sizes.
    """
    s = str(s)
    try:
        s = s.encode("cp1252", errors="strict").decode("utf-8", errors="strict")
    except (UnicodeEncodeError, UnicodeDecodeError):
        pass
    return s.replace("–", "-").replace("—", "-").replace("’", "'")


def short(s, n=26):
    s = demojibake(s)
    return s if len(s) <= n else s[: n - 1] + "…"


# ── 1. Spearman correlations, dominant features vs sub-scores ───────────────
def fig1():
    d = pd.read_csv(RES / "a12_spearman_correlations.csv")
    d = d[d["Sub-score"] != "composite"]
    labels = {"S_usage_n": "Tool\nadoption", "S_awareness_n": "Technology\nawareness",
              "S_perception_n": "Perceived\nbenefit", "S_self_n": "Self-assessed\ncapability"}
    order = list(labels)
    fig = new_fig(1)
    ax = fig.add_subplot(111)
    x = np.arange(len(order))
    w = 0.38
    for i, (feat, c) in enumerate([("digital_proficiency", BLUE),
                                   ("company_digital_use", ORANGE)]):
        sub = d[d.Feature == feat].set_index("Sub-score").loc[order]
        ax.bar(x + (i - 0.5) * w, sub["Spearman rho"], w, color=c,
               label=feat.replace("_", " "))
        for xi, v in zip(x + (i - 0.5) * w, sub["Spearman rho"]):
            ax.text(xi, v + 0.012, f"{v:.2f}", ha="center", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels([labels[o] for o in order])
    ax.set_ylabel("Spearman ρ")
    ax.set_ylim(0, 0.58)
    ax.legend(frameon=False, ncol=2, loc="upper right")
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    finish(fig, 1)


# ── 2. Composite distribution and class balance ─────────────────────────────
def fig2():
    path = DATA_DIR / "subscores.parquet"
    if not path.exists():
        print("  SKIP fig_02 (needs the survey data: run build_data.py first)")
        return
    subs = pd.read_parquet(path)
    comp = subs["composite"]
    thr = comp.median()
    fig = new_fig(2)
    ax = fig.add_subplot(111)
    ax.hist(comp[comp < thr], bins=45, color=GREY, alpha=0.85, label="Low readiness")
    ax.hist(comp[comp >= thr], bins=45, color=BLUE, alpha=0.85, label="High readiness")
    ax.axvline(thr, color="black", lw=1.2, ls="--")
    ax.text(thr, ax.get_ylim()[1] * 0.94, f"  median = {thr:.3f}", fontsize=8, va="top")
    ax.set_xlabel("Composite readiness score")
    ax.set_ylabel("Firms")
    n_hi = int((comp >= thr).sum())
    ax.legend(frameon=False, title=f"n = {len(comp):,}   {n_hi:,} / {len(comp)-n_hi:,}",
              title_fontsize=8)
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    finish(fig, 2)


# ── 3. Readiness by firmographic group ──────────────────────────────────────
def fig3():
    d = pd.read_csv(RES / "m9_group_readiness_rates.csv")
    groups = [("employees", "Employees"), ("revenue", "Annual revenue"),
              ("how_long", "Years in operation")]
    fig = new_fig(3)
    axes = fig.subplots(1, 3)
    for ax, (g, title) in zip(axes, groups):
        sub = d[d.Group == g].sort_values("rate")
        y = np.arange(len(sub))
        err = np.vstack([sub["rate"] - sub["CI_lo"], sub["CI_hi"] - sub["rate"]])
        ax.barh(y, sub["rate"], color=BLUE, alpha=0.9)
        ax.errorbar(sub["rate"], y, xerr=err, fmt="none", ecolor="black",
                    elinewidth=0.9, capsize=2)
        ax.set_yticks(y)
        ax.set_yticklabels([short(s, 20) for s in sub["Level"]], fontsize=6.5)
        ax.set_xlim(0, 1.0)
        ax.set_title(title, fontsize=9)
        ax.axvline(0.5, color=GREY, lw=0.8, ls=":")
        ax.grid(axis="x", alpha=0.25)
        ax.set_axisbelow(True)
        ax.tick_params(axis="x", labelsize=7)
        for yi, (r, n) in enumerate(zip(sub["rate"], sub["n"])):
            ax.text(0.02, yi, f"n={n:,}", fontsize=6, va="center", color="white")
    axes[0].set_xlabel("High-readiness rate", fontsize=8)
    fig.tight_layout()
    finish(fig, 3)


# ── 4. Readiness by contextual group ────────────────────────────────────────
def fig4():
    sec = pd.read_csv(RES / "m4_sector_wilson_ci.csv").sort_values("rate").tail(12)
    sta = pd.read_csv(RES / "m4_state_wilson_ci.csv").sort_values("rate").tail(12)
    fig = new_fig(4)
    axes = fig.subplots(1, 2)
    for ax, d, key, title in [(axes[0], sec, "sector", "Sector"),
                              (axes[1], sta, "state", "State (top 12)")]:
        y = np.arange(len(d))
        err = np.vstack([d["rate"] - d["CI_lo"], d["CI_hi"] - d["rate"]])
        ax.barh(y, d["rate"], color=BLUE, alpha=0.9)
        ax.errorbar(d["rate"], y, xerr=err, fmt="none", ecolor="black",
                    elinewidth=0.9, capsize=2)
        ax.set_yticks(y)
        ax.set_yticklabels([short(s, 24) for s in d[key]], fontsize=7)
        ax.axvline(0.5, color=GREY, lw=0.8, ls=":")
        ax.set_xlim(0, 0.95)
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("High-readiness rate", fontsize=8)
        ax.tick_params(axis="x", labelsize=7)
        ax.grid(axis="x", alpha=0.25)
        ax.set_axisbelow(True)
    fig.tight_layout()
    finish(fig, 4)


# ── 5. Nested ablation ──────────────────────────────────────────────────────
def fig5():
    d = pd.read_csv(RES / "a11_ablation_leaderboard.csv")
    names = ["Structural only\n(S)", "+ company digital use\n(S+U)",
             "+ digital proficiency\n(S+U+P, full)"]
    fig = new_fig(5)
    ax = fig.add_subplot(111)
    x = np.arange(3)
    err = np.vstack([d["Test ROC-AUC"] - d["95% CI lower"],
                     d["95% CI upper"] - d["Test ROC-AUC"]])
    ax.bar(x, d["Test ROC-AUC"], 0.55, color=[GREY, BLUE, BLUE], alpha=0.9)
    ax.errorbar(x, d["Test ROC-AUC"], yerr=err, fmt="none", ecolor="black",
                elinewidth=1.1, capsize=4)
    for xi, v, hi in zip(x, d["Test ROC-AUC"], d["95% CI upper"]):
        ax.text(xi, hi + 0.012, f"{v:.4f}", ha="center", fontsize=9,
                fontweight="bold")
    ax.axhline(0.5, color="black", lw=0.9, ls="--")
    ax.text(2.42, 0.508, "chance", fontsize=7.5, color="black")
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=8)
    ax.set_ylabel("Test ROC-AUC")
    ax.set_ylim(0.45, 0.83)
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    finish(fig, 5)


# ── 6. Global SHAP importance ───────────────────────────────────────────────
def fig6():
    d = pd.read_csv(RES / "m10_shap_global.csv", index_col=0).sort_values("mean_abs_shap")
    fig = new_fig(6)
    ax = fig.add_subplot(111)
    y = np.arange(len(d))
    ax.barh(y, d["mean_abs_shap"], color=[BLUE if v > 0.2 else GREY
                                          for v in d["mean_abs_shap"]], alpha=0.9)
    ax.set_yticks(y)
    ax.set_yticklabels([s.replace("_", " ") for s in d.index], fontsize=8)
    for yi, v in zip(y, d["mean_abs_shap"]):
        ax.text(v + 0.006, yi, f"{v:.3f}", va="center", fontsize=7.5)
    ax.set_xlabel("mean |SHAP value|")
    ax.set_xlim(0, d["mean_abs_shap"].max() * 1.18)
    ax.grid(axis="x", alpha=0.25)
    ax.set_axisbelow(True)
    finish(fig, 6)


# ── 7. SHAP dependence ──────────────────────────────────────────────────────
def fig7():
    d = pd.read_csv(RES / "m10_shap_dependence.csv")
    feats = list(dict.fromkeys(d["Feature"]))[:4]
    fig = new_fig(7)
    axes = fig.subplots(2, 2)
    for ax, f in zip(axes.ravel(), feats):
        sub = d[d.Feature == f].sort_values("mean_shap")
        y = np.arange(len(sub))
        ax.barh(y, sub["mean_shap"],
                color=[BLUE if v > 0 else ORANGE for v in sub["mean_shap"]], alpha=0.9)
        ax.set_yticks(y)
        ax.set_yticklabels([short(s, 20) for s in sub["Level"]], fontsize=6)
        ax.axvline(0, color="black", lw=0.8)
        ax.set_title(f.replace("_", " "), fontsize=8.5)
        ax.tick_params(axis="x", labelsize=7)
        ax.grid(axis="x", alpha=0.25)
        ax.set_axisbelow(True)
    for ax in axes[1]:
        ax.set_xlabel("mean SHAP", fontsize=8)
    fig.tight_layout()
    finish(fig, 7)


# ── 8, 9. SHAP waterfalls ───────────────────────────────────────────────────
def waterfall(key, case_name):
    d = pd.read_csv(RES / "m10_shap_cases.csv")
    base = pd.read_csv(RES / "m10_shap_baseline.csv")["expected_value_logodds"][0]
    sub = d[d.Case == case_name].copy()
    sub["abs"] = sub["shap"].abs()
    sub = sub.sort_values("abs", ascending=True).tail(8)
    fig = new_fig(key, w=8.0)
    ax = fig.add_subplot(111)
    y = np.arange(len(sub))
    ax.barh(y, sub["shap"], color=[BLUE if v > 0 else ORANGE for v in sub["shap"]],
            alpha=0.9)
    ax.set_yticks(y)
    ax.set_yticklabels(
        [f"{r.Feature.replace('_',' ')} = {short(r.Level, 18)}"
         for r in sub.itertuples()], fontsize=7)
    for yi, v in zip(y, sub["shap"]):
        ax.text(v + (0.02 if v > 0 else -0.02), yi, f"{v:+.2f}",
                va="center", ha="left" if v > 0 else "right", fontsize=7)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("SHAP contribution (log-odds)")
    p = sub["P"].iloc[0]
    ax.set_title(f"E[f(X)] = {base:+.3f}    predicted P = {p:.3f}", fontsize=9)
    lim = max(sub["shap"].abs()) * 1.35
    ax.set_xlim(-lim, lim)
    ax.grid(axis="x", alpha=0.25)
    ax.set_axisbelow(True)
    finish(fig, key)


# ── 10. Cross-model permutation importance ──────────────────────────────────
def fig10():
    d = pd.read_csv(RES / "m6_permutation_importance.csv", index_col=0)
    d = d.loc[d.mean(axis=1).sort_values().index]
    fig = new_fig(10)
    ax = fig.add_subplot(111)
    y = np.arange(len(d))
    h = 0.2
    for i, col in enumerate(d.columns):
        ax.barh(y + (i - 1.5) * h, d[col], h, label=col)
    ax.set_yticks(y)
    ax.set_yticklabels([s.replace("_", " ") for s in d.index], fontsize=7.5)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("drop in ROC-AUC when shuffled")
    ax.legend(frameon=False, fontsize=7, loc="lower right")
    ax.grid(axis="x", alpha=0.25)
    ax.set_axisbelow(True)
    finish(fig, 10)


# ── 11. Leaderboard with CIs ────────────────────────────────────────────────
def fig11():
    d = pd.read_csv(RES / "m5_leaderboard_with_ci.csv").sort_values("ROC-AUC")
    ci = d["ROC-AUC CI"].str.strip("[]").str.split(", ", expand=True).astype(float)
    fig = new_fig(11)
    ax = fig.add_subplot(111)
    y = np.arange(len(d))
    err = np.vstack([d["ROC-AUC"].values - ci[0].values,
                     ci[1].values - d["ROC-AUC"].values])
    ax.axvspan(ci[0].max(), ci[1].min(), color=BLUE, alpha=0.10,
               label="region common to all models")
    ax.errorbar(d["ROC-AUC"], y, xerr=err, fmt="o", color=BLUE,
                ecolor="black", elinewidth=1.1, capsize=3, markersize=5)
    ax.set_yticks(y)
    ax.set_yticklabels(d["Model"], fontsize=8)
    for yi, v in zip(y, d["ROC-AUC"]):
        ax.text(v, yi + 0.22, f"{v:.4f}", ha="center", fontsize=7)
    ax.set_xlabel("Test ROC-AUC (2,000-replicate bootstrap 95% CI)")
    ax.set_ylim(-1.0, len(d) - 0.4)          # room for the legend below row 0
    ax.legend(frameon=False, fontsize=7.5, loc="lower right")
    ax.grid(axis="x", alpha=0.25)
    ax.set_axisbelow(True)
    finish(fig, 11)


# ── 12. Confusion matrices ──────────────────────────────────────────────────
def fig12():
    d = pd.read_csv(RES / "m5_test_probabilities.csv", index_col=0)
    y_true = d.pop("y_test").values
    fig = new_fig(12)
    axes = fig.subplots(2, 4)
    for ax, col in zip(axes.ravel(), d.columns):
        pred = (d[col].values >= 0.5).astype(int)
        cm = np.array([[((y_true == a) & (pred == b)).sum() for b in (0, 1)]
                       for a in (0, 1)])
        ax.imshow(cm, cmap="Blues", vmin=0, vmax=cm.max())
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{cm[i, j]}", ha="center", va="center",
                        fontsize=8,
                        color="white" if cm[i, j] > cm.max() * 0.6 else "black")
        ax.set_title(short(col, 20), fontsize=8)
        ax.set_xticks([0, 1]); ax.set_xticklabels(["Low", "High"], fontsize=7)
        ax.set_yticks([0, 1]); ax.set_yticklabels(["Low", "High"], fontsize=7)
        ax.set_xlabel("predicted", fontsize=7)
    axes[0, 0].set_ylabel("actual", fontsize=7)
    axes[1, 3].axis("off")
    fig.tight_layout()
    finish(fig, 12)


# ── 13. ROC and PR curves ───────────────────────────────────────────────────
def fig13():
    from sklearn.metrics import roc_curve, precision_recall_curve
    d = pd.read_csv(RES / "m5_test_probabilities.csv", index_col=0)
    y_true = d.pop("y_test").values
    fig = new_fig(13)
    ax1, ax2 = fig.subplots(1, 2)
    for col in d.columns:
        fpr, tpr, _ = roc_curve(y_true, d[col])
        ax1.plot(fpr, tpr, lw=1.1, label=short(col, 20))
        pr, rc, _ = precision_recall_curve(y_true, d[col])
        ax2.plot(rc, pr, lw=1.1)
    ax1.plot([0, 1], [0, 1], "k--", lw=0.8)
    ax1.set_xlabel("False-positive rate"); ax1.set_ylabel("True-positive rate")
    ax1.set_title("ROC", fontsize=9)
    ax1.legend(frameon=False, fontsize=6.5, loc="lower right")
    ax2.axhline(y_true.mean(), color="black", ls="--", lw=0.8)
    ax2.set_xlabel("Recall"); ax2.set_ylabel("Precision")
    ax2.set_title("Precision-recall", fontsize=9)
    for ax in (ax1, ax2):
        ax.grid(alpha=0.25); ax.set_axisbelow(True)
    fig.tight_layout()
    finish(fig, 13)


# ── 14. Learning curves ─────────────────────────────────────────────────────
def fig14():
    path = RES / "m12_learning_curves.csv"
    if not path.exists():
        print("  SKIP fig_14 (m12_learning_curves.csv not present yet)")
        return
    d = pd.read_csv(path)
    models = list(dict.fromkeys(d["Model"]))
    fig = new_fig(14)
    axes = fig.subplots(2, 4)
    for ax, m in zip(axes.ravel(), models):
        s = d[d.Model == m]
        ax.plot(s["n_train"], s["train_auc"], "-o", ms=3, color=ORANGE, label="train")
        ax.plot(s["n_train"], s["val_auc"], "-o", ms=3, color=BLUE, label="validation")
        ax.fill_between(s["n_train"], s["val_auc"] - s["val_std"],
                        s["val_auc"] + s["val_std"], color=BLUE, alpha=0.15)
        ax.set_title(short(m, 20), fontsize=8)
        ax.tick_params(labelsize=6.5)
        ax.grid(alpha=0.25); ax.set_axisbelow(True)
    axes[0, 0].legend(frameon=False, fontsize=6.5)
    axes[1, 0].set_xlabel("training size", fontsize=7)
    axes[0, 0].set_ylabel("ROC-AUC", fontsize=7)
    axes[1, 3].axis("off")
    fig.tight_layout()
    finish(fig, 14)


# ── 15. Base-learner correlation ────────────────────────────────────────────
def fig15():
    c = pd.read_csv(RES / "m7_base_learner_correlation.csv", index_col=0)
    fig = new_fig(15)
    ax = fig.add_subplot(111)
    im = ax.imshow(c.values, cmap="Blues", vmin=0.9, vmax=1.0)
    ax.set_xticks(range(len(c))); ax.set_xticklabels(c.columns, rotation=45,
                                                     ha="right", fontsize=7)
    ax.set_yticks(range(len(c))); ax.set_yticklabels(c.index, fontsize=7)
    for i in range(len(c)):
        for j in range(len(c)):
            v = c.values[i, j]
            ax.text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=6.5,
                    color="white" if v > 0.975 else "black")
    fig.colorbar(im, ax=ax, fraction=0.045, label="Pearson r")
    fig.tight_layout()
    finish(fig, 15)


# ── 16. Meta-learner coefficients ───────────────────────────────────────────
def fig16():
    c = pd.read_csv(RES / "m10_meta_coefficients.csv", index_col=0)["coefficient"]
    c = c.sort_values()
    fig = new_fig(16)
    ax = fig.add_subplot(111)
    y = np.arange(len(c))
    ax.barh(y, c.values, color=[BLUE if v > 0 else ORANGE for v in c.values], alpha=0.9)
    ax.set_yticks(y); ax.set_yticklabels(c.index, fontsize=8)
    for yi, v in zip(y, c.values):
        ax.text(v + (0.015 if v > 0 else -0.015), yi, f"{v:+.3f}", va="center",
                ha="left" if v > 0 else "right", fontsize=7.5)
    ax.axvline(0, color="black", lw=0.9)
    ax.set_xlabel("meta-learner coefficient")
    lim = max(abs(c.values)) * 1.4
    ax.set_xlim(-lim, lim)
    ax.grid(axis="x", alpha=0.25); ax.set_axisbelow(True)
    finish(fig, 16)


# ── 17. Threshold sensitivity ───────────────────────────────────────────────
def fig17():
    d = pd.read_csv(RES / "a24_threshold_sensitivity.csv")
    fig = new_fig(17)
    ax = fig.add_subplot(111)
    x = np.arange(len(d))
    err = np.vstack([d["Test ROC-AUC"] - d["95% CI lower"],
                     d["95% CI upper"] - d["Test ROC-AUC"]])
    ax.bar(x, d["Test ROC-AUC"], 0.55,
           color=[BLUE, GREY, GREY, ORANGE], alpha=0.9)
    ax.errorbar(x, d["Test ROC-AUC"], yerr=err, fmt="none", ecolor="black",
                elinewidth=1.1, capsize=4)
    for xi, v, hi, n in zip(x, d["Test ROC-AUC"], d["95% CI upper"],
                            d["n samples"]):
        ax.text(xi, hi + 0.010, f"{v:.4f}", ha="center", fontsize=8.5,
                fontweight="bold")
        ax.text(xi, 0.515, f"n={n:,}", ha="center", fontsize=7, color="white")
    ax.axhline(0.5, color="black", lw=0.9, ls="--")
    ax.set_xticks(x)
    ax.set_xticklabels([short(s, 18) for s in d["Threshold scheme"]], fontsize=7.5)
    ax.set_ylabel("Test ROC-AUC")
    ax.set_ylim(0.48, 0.88)
    ax.grid(axis="y", alpha=0.25); ax.set_axisbelow(True)
    finish(fig, 17)


# ── B1. Scree and parallel analysis ─────────────────────────────────────────
def figB1():
    d = pd.read_csv(RES / "a22_parallel_analysis.csv")
    fig = new_fig("B1")
    ax = fig.add_subplot(111)
    ax.plot(d["Component"], d["Observed eigenvalue"], "-o", color=BLUE,
            label="observed")
    ax.plot(d["Component"], d["Random data 95%"], "--s", color=ORANGE, ms=4,
            label="95th percentile, random data")
    ax.axhline(1.0, color=GREY, ls=":", lw=0.9, label="Kaiser criterion")
    ax.set_xticks(d["Component"])
    ax.set_xlabel("Component"); ax.set_ylabel("Eigenvalue")
    ax.legend(frameon=False, fontsize=7.5)
    ax.grid(alpha=0.25); ax.set_axisbelow(True)
    finish(fig, "B1")


if __name__ == "__main__":
    print(f"Regenerating figures  [SPEC = {SPEC}]")
    fig1(); fig2(); fig3(); fig4(); fig5(); fig6(); fig7()
    waterfall(8, "most confident High"); waterfall(9, "most confident Low")
    fig10(); fig11(); fig12(); fig13(); fig14(); fig15(); fig16(); fig17(); figB1()
    print(f"\nFigures written to {OUT}")
