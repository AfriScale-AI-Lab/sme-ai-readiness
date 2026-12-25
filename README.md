# Firm structure or self-report? Code and results

Analysis code and aggregated results for the paper "Firm Structure or Self-Report? A Nested Feature-Set Ablation of Machine Learning Predictions of AI Readiness in 4,768 Nigerian SMEs".

The paper asks how well a firm's AI readiness can be predicted from its structure alone (sector, state, size, revenue, age, ownership and founder gender), and how much is added by two self-reported measures of digital maturity.

## What is here

| Folder | Contents |
|---|---|
| `analysis/` | The scripts behind every table and figure |
| `analysis/results_primary/` | Results for the 4,768 firms analysed in the paper |
| `analysis/results_inclusive/` | The same analyses on all 5,314 respondents |
| `analysis/results_nine_tools/` | A check that also counts the ninth AI tool (Appendix E.4) |
| `analysis/results_notebook/` | Two result files for the label used in the original notebook, needed by `a30_tuning_overlap.py` |
| `notebook/` | The original modelling notebook, kept as the record of the hyperparameter search |
| `supplement/` | The paper's supplementary file, with Appendices A to E |
| `survey/` | The survey questions and answer options |

The survey responses are in `data/sme_survey_extract.xlsx`, with the identifying fields removed. See [data/README.md](data/README.md).

Three result files have one row per Test firm: `a11_probas.csv`, `m5_test_probabilities.csv` and `a27_test_probabilities.csv`. They hold a row number, the readiness label and the models' predicted probabilities, with no other information about the firm.

## Running the code

The results were produced with Python 3.13 and the package versions in `requirements.txt`.

```
pip install -r requirements.txt
cd analysis
python build_data.py
python m5_delong_leaderboard.py
```

`build_data.py` comes first, because the other analyses read its output. It reads the survey extract in `data/`. Some scripts also read results saved by others:

- `a15` needs `a11`
- `a26` needs `a25`
- `m7` needs `m5`
- `a31` needs `build_data.py` run with `SME_SPEC=primary` and again with `SME_SPEC=nine_tools`
- `a28` needs `a16`, `a17`, `a23_a24`, `a27`, `m1_m3` and `m11`, and `m5` run with `SME_SPEC=inclusive`

These run from the saved results alone, without the survey responses: `a15_lift_decomposition.py`, `m7_base_learner_corr.py`, `repro_config.py`, `make_workflow_figure.py`, and every figure in `make_figures.py` except Figure 2.

### Choosing the sample

The `SME_SPEC` environment variable selects the sample and label:

| Value | Respondents | Self-assessment item |
|---|---|---|
| `primary` (default) | 4,768, without the 546 who skipped the AI section | (value - 1) / 4 |
| `inclusive` | All 5,314 | (value - 1) / 4 |
| `nine_tools` | 4,768, as `primary`, but with all nine AI tools counted | (value - 1) / 4 |
| `notebook` | All 5,314 | value / 5, as in the original notebook |

For example: `SME_SPEC=inclusive python build_data.py`.

## Which script makes what

| In the paper | Script |
|---|---|
| Figure 1 | `make_workflow_figure.py` |
| Figure D1, Section 3.5.1 | `a12_overlap.py` |
| Figure 2, Section 4.1 | `build_data.py`, `m9_descriptives.py` |
| Figure 3, Section 4.2 | `m9_descriptives.py` |
| Figure 4, Sections 3.4.2 and 4.3 | `a25_m4_validity.py` |
| Table 2, Figure 5, Section 4.4 | `a11_ablation.py`, `a15_lift_decomposition.py`, `a27_review_robustness.py` |
| Figures 6, 7, D2 and D3, Section 4.5 | `m10_shap_meta.py` |
| Figure 8, Section 4.5.3 | `m6_cross_importance.py` |
| Tables 4 and 5, Figures D4 to D6 | `m5_delong_leaderboard.py` |
| Table D1 | `m8_cv_stability.py` |
| Figure D7 | `m12_learning_curves.py` |
| Figure D8 | `m7_base_learner_corr.py` |
| Figure D9 | `m10_shap_meta.py` |
| Tables E1 and E2, Figure E1 | `a23_a24_sensitivity.py`, `a28_repeated_cv_sensitivity.py` |
| Section 3.4.1 | `a22_dimensionality.py`, `a26_formative_diagnostics.py` |
| Section 3.7 | `a30_tuning_overlap.py` |
| Section 4.6 | `a14_cmv.py` |
| Appendix E.3 | `m1_m3_sensitivity.py`, `m2_blanks.py`, `a28_repeated_cv_sensitivity.py` |
| Appendix E.4 | `a17_extended_composite.py`, `a28_repeated_cv_sensitivity.py`, `a31_nine_tools.py` |
| Section 4.10 | `m1_m3_sensitivity.py`, `m11_gender.py`, `a28_repeated_cv_sensitivity.py` |
| Table A1, Appendix C | `repro_config.py` |
| Table A2 | `a16_encoding_sensitivity.py`, `a28_repeated_cv_sensitivity.py` |
| Appendix B, Figure B1 | `a22_dimensionality.py`, `a29_one_factor_omega.py` |

`make_figures.py` draws every figure except Figure 1 from the saved results. Its files `fig_01.png` to `fig_17.png` keep the order of an earlier draft. In order, they are Figures D1, 2, 3, 4, 5, 6, 7, D2, D3, 8, D4, D5, D6, D7, D8, D9 and E1. Figures and tables with a letter (A to E) are in the supplementary file. Table 3 lists the settings that the scripts use. `a13_leave_one_out.py` is an extra check that the paper does not report.

## Points to note

- **Hyperparameters.** The settings in Table 3 were chosen in an earlier search on all 5,314 respondents. Section 3.7 and Appendix C of the paper explain how that search relates to the sample analysed here.
- **Tool-use score.** The survey lists nine AI tools (question 14), but a column-selection error means that the paper's usage sub-score counts only the first eight. The ninth is Zendesk Answer Bot / IBM Watson Assistant. Appendix E.4 reports what changes when it is counted. To repeat that check, run `build_data.py`, `a11_ablation.py`, `a25_m4_validity.py`, `a31_nine_tools.py`, `m5_delong_leaderboard.py` and `m6_cross_importance.py` with `SME_SPEC=nine_tools`.

## Contributors

- Taiwo Amoo ([TaiAm](https://github.com/TaiAm))
- Oladimeji Abaniwonnda ([Dimejitech](https://github.com/Dimejitech))
