"""
Reproducibility record (Section 3.10, Table A1, Appendix C).

Extracts the randomised-search configuration directly from
notebook/SME_AI_Readiness_v3_1__4_.ipynb rather than transcribing it, so the
reported grids cannot drift from the ones that were actually searched, and
records the library versions of the environment the analyses run in.

Outputs
  repro_search_config.csv   searcher, budget, and CV scheme per model
  repro_grids.csv           one row per hyperparameter, with its full grid
  repro_versions.csv        library versions
  repro_seeds.csv           every random seed in the pipeline
"""
import ast
import json
import platform
import re
from pathlib import Path

import pandas as pd

from paths import REPO, RESULTS_DIR as OUT

NOTEBOOK = REPO / "notebook" / "SME_AI_Readiness_v3_1__4_.ipynb"

# cell index -> (model label, variable prefix)
GRID_CELLS = {
    23: ("k-NN", "knn"),
    25: ("LightGBM", "lgb"),
    27: ("Random Forest", "rf"),
    29: ("Extra Trees", "et"),
    31: ("HistGradientBoosting", "hgb"),
    33: ("SVM-RBF", "svm"),
}


def cell_sources():
    nb = json.loads(NOTEBOOK.read_text())
    return ["".join(c.get("source", [])) for c in nb["cells"]]


def parse_grid(src, prefix):
    """Pull the `<prefix>_params = {...}` literal out of a cell."""
    m = re.search(rf"^{prefix}_params\s*=\s*(\{{.*?^\}})", src,
                  re.S | re.M)
    if not m:
        return None
    return ast.literal_eval(m.group(1))


def parse_search_call(src, label):
    """Recover the run_search(...) budget and searcher type for one model."""
    m = re.search(r"run_search\((.*?)\)\s*$", src, re.S | re.M)
    if not m:
        return {}
    call = m.group(1)
    n_iter = re.search(r"n_iter\s*=\s*(\d+)", call)
    halving = re.search(r"use_halving\s*=\s*(True|False)", call)
    min_res = re.search(r"min_resources\s*=\s*(\d+)", call)
    use_halving = halving.group(1) == "True" if halving else False
    return {
        "Model": label,
        "Searcher": ("HalvingRandomSearchCV (factor = 3)" if use_halving
                     else "RandomizedSearchCV"),
        "Budget": int(n_iter.group(1)) if n_iter else None,
        "Budget meaning": "n_candidates" if use_halving else "n_iter",
        "min_resources": int(min_res.group(1)) if min_res else None,
    }


def main():
    src = cell_sources()

    rows, grid_rows = [], []
    for idx, (label, prefix) in GRID_CELLS.items():
        cfg = parse_search_call(src[idx], label)
        grid = parse_grid(src[idx], prefix)
        if grid is None:
            raise SystemExit(f"[FATAL] could not parse grid for {label}")
        size = 1
        for v in grid.values():
            size *= len(v)
        cfg["Grid size (full factorial)"] = size
        cfg["Exhaustive?"] = "yes" if cfg["Budget"] >= size else "no"
        rows.append(cfg)
        for param, values in grid.items():
            grid_rows.append({
                "Model": label,
                "Hyperparameter": param.replace("clf__", ""),
                "Values searched": ", ".join(
                    "None" if v is None else str(v) for v in values),
                "n values": len(values),
            })

    # The stacking ensemble is tuned in cell 35 with an inline grid.
    stack_src = src[35]
    stack_grid = re.search(r'"final_estimator__meta_lr__C"\s*:\s*(\[[^\]]*\])',
                           stack_src)
    stack_n_iter = re.search(r"n_iter\s*=\s*(\d+)", stack_src)
    if stack_grid and stack_n_iter:
        values = ast.literal_eval(stack_grid.group(1))
        rows.append({
            "Model": "Stacking Ensemble",
            "Searcher": "RandomizedSearchCV",
            "Budget": int(stack_n_iter.group(1)),
            "Budget meaning": "n_iter",
            "min_resources": None,
            "Grid size (full factorial)": len(values),
            "Exhaustive?": "yes" if int(stack_n_iter.group(1)) >= len(values) else "no",
        })
        grid_rows.append({
            "Model": "Stacking Ensemble",
            "Hyperparameter": "final_estimator__meta_lr__C",
            "Values searched": ", ".join(str(v) for v in values),
            "n values": len(values),
        })

    cfg_df = pd.DataFrame(rows)
    cfg_df.to_csv(OUT / "repro_search_config.csv", index=False)
    grid_df = pd.DataFrame(grid_rows)
    grid_df.to_csv(OUT / "repro_grids.csv", index=False)

    print("Search configuration (extracted from the notebook)")
    print("=" * 78)
    print(cfg_df.to_string(index=False))
    print("\nHyperparameter grids")
    print("=" * 78)
    print(grid_df.to_string(index=False))

    # ── Seeds ────────────────────────────────────────────────────────────────
    seeds = pd.DataFrame([
        {"Component": "Train/test split (test_size = 0.20, stratified)", "Seed": 42},
        {"Component": "Train/validation split (test_size = 0.25, stratified)", "Seed": 42},
        {"Component": "Tuning CV (PredefinedSplit, single fold)", "Seed": "n/a (deterministic)"},
        {"Component": "Evaluation CV (StratifiedKFold, 5 folds, shuffled)", "Seed": 42},
        {"Component": "Randomised / halving search samplers", "Seed": 42},
        {"Component": "Every estimator random_state", "Seed": 42},
        {"Component": "Bootstrap confidence intervals (2,000 replicates)", "Seed": 42},
        {"Component": "Parallel analysis (1,000 random datasets)", "Seed": 42},
    ])
    seeds.to_csv(OUT / "repro_seeds.csv", index=False)

    # ── Library versions ─────────────────────────────────────────────────────
    import numpy, scipy, sklearn, lightgbm, category_encoders, shap
    vers = pd.DataFrame([
        {"Component": "Python", "Version": platform.python_version()},
        {"Component": "numpy", "Version": numpy.__version__},
        {"Component": "pandas", "Version": pd.__version__},
        {"Component": "scipy", "Version": scipy.__version__},
        {"Component": "scikit-learn", "Version": sklearn.__version__},
        {"Component": "lightgbm", "Version": lightgbm.__version__},
        {"Component": "category_encoders", "Version": category_encoders.__version__},
        {"Component": "shap", "Version": shap.__version__},
        {"Component": "Platform", "Version": f"{platform.system()} {platform.machine()}"},
    ])
    vers.to_csv(OUT / "repro_versions.csv", index=False)
    print("\nEnvironment")
    print("=" * 78)
    print(vers.to_string(index=False))

    print(f"\n[Saved] {OUT}/repro_search_config.csv")
    print(f"[Saved] {OUT}/repro_grids.csv")
    print(f"[Saved] {OUT}/repro_seeds.csv")
    print(f"[Saved] {OUT}/repro_versions.csv")


if __name__ == "__main__":
    main()
