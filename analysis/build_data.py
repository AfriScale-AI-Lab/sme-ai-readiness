"""
Builds the features, the four sub-scores and the label from the survey export
(Sections 3.3 to 3.5). Run this first: every other analysis reads its output.

The sample and the scaling of the self-assessment item are set by SME_SPEC. See
paths.py.
"""
import numpy as np
import pandas as pd
import warnings

from paths import (
    RAW_PATH, DATA_DIR, SPEC, SELF_NORM, EXCLUDE_BLANK_AI, COUNT_NINTH_TOOL,
    RANDOM_STATE,
)

warnings.filterwarnings("ignore")


def find_col(df, substring, must_also_contain=None):
    for c in df.columns:
        if substring.lower() in c.lower():
            if must_also_contain and not all(x.lower() in c.lower() for x in must_also_contain):
                continue
            return c
    return None


def load_and_build():
    print(f"Loading raw data...  [SPEC = {SPEC}]")
    df = pd.read_excel(RAW_PATH, header=0)
    df = df.iloc[1:].reset_index(drop=True)
    print(f"  Raw shape: {df.shape}")

    # === Label construction (exact match to notebook cell 13) ===
    # The question's own column in the export is an empty heading. The nine columns
    # from there hold the first eight tools and miss the ninth (Zendesk Answer Bot /
    # IBM Watson Assistant). SME_SPEC=nine_tools starts one column later and counts
    # all nine; Section 4.9.4 reports the difference.
    NLP_PARENT_Q = find_col(df, "Natural Language Processing")
    nlp_start_idx = df.columns.get_loc(NLP_PARENT_Q)
    if isinstance(nlp_start_idx, np.ndarray):
        nlp_start_idx = int(np.where(nlp_start_idx)[0][0])
    if COUNT_NINTH_TOOL:
        nlp_start_idx += 1
    NLP_USAGE_RAW_COLS = list(df.columns[nlp_start_idx : nlp_start_idx + 9])

    AWARE_PARENT_Q = find_col(df, "awareness of the following AI technologies")
    aware_start_idx = df.columns.get_loc(AWARE_PARENT_Q)
    if isinstance(aware_start_idx, np.ndarray):
        aware_start_idx = int(np.where(aware_start_idx)[0][0])
    AWARE_RAW_COLS = list(df.columns[aware_start_idx : aware_start_idx + 10])

    BENEFIT_PARENT_Q = find_col(df, "benefits do you think AI could bring")
    benefit_start_idx = df.columns.get_loc(BENEFIT_PARENT_Q)
    if isinstance(benefit_start_idx, np.ndarray):
        benefit_start_idx = int(np.where(benefit_start_idx)[0][0])
    BENEFIT_RAW_COLS = list(df.columns[benefit_start_idx : benefit_start_idx + 8])

    AGREE_KNOW_AI_COL = find_col(df, "rate your level of agreement")

    print(f"  NLP usage cols: {len(NLP_USAGE_RAW_COLS)}")
    print(f"  Awareness cols: {len(AWARE_RAW_COLS)}")
    print(f"  Benefit cols: {len(BENEFIT_RAW_COLS)}")

    FREQ_MAP = {
        "Not At all": 0, "Rarely": 1, "Sometimes": 2, "Often": 3, "Very Often": 4,
    }
    AWARENESS_MAP = {
        "Not Aware": 0, "Slightly Aware": 1, "Somewhat Aware": 2,
        "Moderately Aware": 3, "Very Aware": 4,
    }
    AGREEMENT_MAP = {
        "Strongly Disagree": 1, "Disagree": 2, "Neutral": 3,
        "Agree": 4, "Strongly Agree": 5,
    }

    # Get one column when duplicates exist
    def get_col(name):
        c = df[name]
        return c.iloc[:, 0] if isinstance(c, pd.DataFrame) else c

    S_usage = sum(
        (get_col(c).map(FREQ_MAP).fillna(0) > 0).astype(int)
        for c in NLP_USAGE_RAW_COLS
    )
    S_awareness = pd.concat(
        [get_col(c).map(AWARENESS_MAP).fillna(0) for c in AWARE_RAW_COLS],
        axis=1
    ).mean(axis=1)
    S_perception = sum(get_col(c).notna().astype(int) for c in BENEFIT_RAW_COLS)
    S_self_assess = get_col(AGREE_KNOW_AI_COL).map(AGREEMENT_MAP).fillna(3).astype(float)

    S_usage_n = S_usage / 9
    S_awareness_n = S_awareness / 4
    S_perception_n = S_perception / 8

    # Section 3.4 documents the self-assessment sub-score as (value - 1) / 4, which
    # is the min-max normalisation of a 1-5 Likert item and the only version whose
    # range (0-1) matches the other three sub-scores, as the equal-weight sum requires.
    # The notebook divided by 5 (range 0.2-1.0), which gives this dimension less
    # weight than the other three; SME_SPEC=notebook reproduces that version.
    if SELF_NORM == "minmax":
        S_self_n = (S_self_assess - 1) / 4
    elif SELF_NORM == "div5":
        S_self_n = S_self_assess / 5
    else:
        raise ValueError(f"unknown SELF_NORM {SELF_NORM!r}")
    print(f"  S_self normalisation: {SELF_NORM}  "
          f"(range {S_self_n.min():.2f} - {S_self_n.max():.2f})")

    # Blank-AI respondents: left the entire AI section untouched, so they are
    # deterministically Low on three of the four sub-scores.
    blank_mask = (S_usage == 0) & (S_awareness == 0) & (S_perception == 0)
    print(f"  Blank-AI-section respondents: {blank_mask.sum()} "
          f"({blank_mask.mean():.1%})")

    # === Feature matrix ===
    FIRMOGRAPHIC_MAP = {
        "sector":              find_col(df, "In which sector"),
        "how_long":            find_col(df, "How long has your business"),
        "state":               find_col(df, "In what state"),
        "employees":           find_col(df, "Number of employees"),
        "revenue":             find_col(df, "average annual income"),
        "gender":              find_col(df, "gender of the founder"),
        "ownership_type":      find_col(df, "ownership structure"),
        "digital_proficiency": find_col(df, "level of digital skills"),
        "company_digital_use": find_col(df, "digital tools", ["company"]),
    }

    X_parts = {}
    for name, raw_col in FIRMOGRAPHIC_MAP.items():
        col = get_col(raw_col)
        X_parts[name] = (
            col.astype(str).str.strip().str.rstrip(",").str.strip()
            .replace("nan", np.nan)
        )

    X = pd.DataFrame(X_parts)
    X["gender_clean"] = X["gender"].str.lower()
    X["gender_female"] = (X["gender_clean"] == "female").astype(np.int8)
    X["gender_male"] = (X["gender_clean"] == "male").astype(np.int8)
    X = X.drop(columns=["gender", "gender_clean"])

    subscores = pd.DataFrame({
        "S_usage_n": S_usage_n,
        "S_awareness_n": S_awareness_n,
        "S_perception_n": S_perception_n,
        "S_self_n": S_self_n,
    })

    # === Apply the specification ===
    # The exclusion happens BEFORE the threshold is derived, so the median is
    # re-derived on the retained subsample rather than inherited from the full one.
    if EXCLUDE_BLANK_AI:
        keep = ~blank_mask
        X = X.loc[keep]
        subscores = subscores.loc[keep]
        blank_mask_out = blank_mask.loc[keep]
        print(f"  EXCLUDING {int((~keep).sum())} blank-AI respondents "
              f"-> n = {len(X):,}")
    else:
        blank_mask_out = blank_mask

    composite = subscores.sum(axis=1)
    threshold = composite.median()
    y = (composite >= threshold).astype(np.int8)
    subscores["composite"] = composite

    print(f"\n  n = {len(y):,}")
    print(f"  Composite range: {composite.min():.3f} - {composite.max():.3f}  "
          f"mean = {composite.mean():.3f}")
    print(f"  Median threshold: {threshold:.4f}")
    print(f"  Class balance: {y.mean():.2%} High  "
          f"(n_high = {int(y.sum()):,}, n_low = {int((1 - y).sum()):,})")
    print(f"\n  Feature matrix X: {X.shape[0]:,} rows x {X.shape[1]} cols")

    # Save everything. The original row index is preserved throughout so that
    # scripts which re-read the raw survey can align to the retained subsample.
    X.to_parquet(DATA_DIR / "X.parquet")
    y.to_frame("y").to_parquet(DATA_DIR / "y.parquet")
    subscores.to_parquet(DATA_DIR / "subscores.parquet")
    blank_mask_out.to_frame("blank_ai").to_parquet(DATA_DIR / "blank_mask.parquet")

    pd.DataFrame([{
        "spec": SPEC,
        "self_norm": SELF_NORM,
        "exclude_blank_ai": EXCLUDE_BLANK_AI,
        "n": len(y),
        "n_blank_ai_in_full_sample": int(blank_mask.sum()),
        "threshold": threshold,
        "pct_high": y.mean(),
        "n_high": int(y.sum()),
        "n_low": int((1 - y).sum()),
        "composite_min": composite.min(),
        "composite_max": composite.max(),
        "composite_mean": composite.mean(),
        "random_state": RANDOM_STATE,
    }]).to_csv(DATA_DIR / "spec_summary.csv", index=False)

    return X, y, composite


if __name__ == "__main__":
    X, y, composite = load_and_build()
    print(f"\n[DONE] Data written to {DATA_DIR}/")
