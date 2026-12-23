"""
Paths and sample definitions shared by every script.

The sample is selected with the SME_SPEC environment variable:

  primary     S_self_n = (v - 1) / 4  excludes blank-AI respondents (n = 4,768)
              The sample analysed in the paper, and the default.

  inclusive   S_self_n = (v - 1) / 4  all 5,314 respondents
              Shows the effect of the exclusion.

  nine_tools  as primary, with the ninth AI tool counted in S_usage_n
              The check in Appendix E.4. The other samples count the first eight.

  notebook    S_self_n = v / 5        all 5,314 respondents
              The label used in the original notebook, on which the hyperparameter
              search was run (Appendix C). No result in the paper comes from it.
"""
import os
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent

SPECS = ("notebook", "inclusive", "nine_tools", "primary")
SPEC = os.environ.get("SME_SPEC", "primary")
if SPEC not in SPECS:
    raise ValueError(f"SME_SPEC={SPEC!r} is not one of {SPECS}")

# Normalisation of the self-assessment sub-score.
#   "div5"  : v / 5        range 0.2 - 1.0  (the notebook's version)
#   "minmax": (v - 1) / 4  range 0.0 - 1.0  (Section 3.4 of the paper)
SELF_NORM = "div5" if SPEC == "notebook" else "minmax"

# Whether to drop respondents who left the entire AI section blank.
EXCLUDE_BLANK_AI = SPEC in ("primary", "nine_tools")

# Whether the tool-use sub-score also counts the ninth tool (Appendix E.4).
COUNT_NINTH_TOOL = SPEC == "nine_tools"

# The published extract has the same layout as the full SurveyMonkey export, with the
# identifying columns emptied. The full export is used instead when it is present.
RAW_PATH = REPO / "data" / "sme_raw.xlsx"
if not RAW_PATH.exists():
    RAW_PATH = REPO / "data" / "sme_survey_extract.xlsx"
DATA_DIR = REPO / "analysis" / f"data_{SPEC}"
RESULTS_DIR = REPO / "analysis" / f"results_{SPEC}"

DATA_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
