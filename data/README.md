# Survey data

`sme_survey_extract.xlsx` holds the survey responses with the identifying fields removed: two header rows, then one row per respondent (5,314 rows, 143 columns). The questions are listed in [survey/survey_questions.md](../survey/survey_questions.md).

The file keeps the layout of the SurveyMonkey export, so the scripts read it as it is. These columns are kept but emptied:

- respondent ID, collector ID, start date and end date
- IP address
- e-mail address and phone number
- every "Other (please specify)" free-text answer (11 columns)

No analysis in the paper uses these columns. The analysis data that `build_data.py` writes from this extract is identical to the data it writes from the full export, for all four samples in `analysis/paths.py`.

The full export is not in this repository. If a copy is placed at `data/sme_raw.xlsx`, the scripts use it instead of the extract.

Please do not try to identify respondents or their businesses from these answers.
