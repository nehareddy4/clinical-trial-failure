## Summary
Clinical trials can fail the people they are meant to serve at two points: when a trial cannot enroll enough participants, and when enrolled participants are lost before it ends. Among trials that report why they stopped, insufficient enrollment is the most common reason, wasting funding and delaying new therapies. Designers directly control eligibility criteria, the rules that decide who can join, and strict or complex criteria may shrink the eligible pool and narrow who takes part. Yet designers have little evidence before launch of whether their criteria put a trial at risk. Retention raises a parallel problem: low loss to follow-up (LTFU) is read as a mark of trial quality, but this benchmark ignores participants lost to systemic disadvantage, so no realistic rate exists for the populations with the highest disease burden.

We use AACT, a free, daily-updated copy of ClinicalTrials.gov with each trial's status, stop reason, design, sponsor, sites, participant flow, and eligibility text. The main cohort is the 231,776 interventional trials started from 2008 to 2020; a focused component examines U.S. chronic kidney disease (CKD) trials linked to census-tract data on travel burden, household resources, and neighborhood disadvantage. Using only information available when a trial starts, we will (1) identify trial characteristics associated with termination for low enrollment, (2) turn eligibility text into measurable features and test whether they predict enrollment failure beyond the disease studied and shape who enrolls, and (3) map where disease burden, participation barriers, and scarce support resources coincide to build a context-adjusted LTFU benchmark. A Streamlit tool will flag high-risk criteria, show how relaxing one changes predicted risk, and report realistic retention for a trial's sites.


# Predicting Clinical Trial Enrollment Failure

Capstone project using the AACT database (ClinicalTrials.gov) to predict whether a
trial will be terminated for low enrollment, and how much eligibility criteria matter.
The proposal is in `docs/`.

## Data setup

### 1. Create a free AACT account
Sign up at https://aact.ctti-clinicaltrials.org/sign_up. After confirming your email,
your database username and password are shown on your AACT account page.
Each team member should use their own account.

### 2. Install
```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
cp .env.example .env      # then put your AACT username/password in .env
```

### 3. Run the pipeline
```bash
.venv/bin/python scripts/01_test_connection.py   # check login, see status counts and table list
.venv/bin/python scripts/02_extract.py           # pull cohort tables to data/raw/*.parquet
.venv/bin/python scripts/03_build_dataset.py     # build data/processed/trials.parquet
```

Step 2 downloads roughly a few hundred MB and can take 10–30 minutes.
To keep everyone on the **same data**, one person runs step 2 and shares
`data/raw/` (e.g. on a shared drive) instead of everyone extracting on a different day.
The extraction date is recorded in `data/raw/SNAPSHOT.txt`.

## Cohort and label

- **Cohort:** interventional trials with `start_date` from 2008-01-01 to 2020-12-31
  (change `START`/`END` in `scripts/02_extract.py`).
- **label = 1:** status TERMINATED and the stop reason is enrollment.
- **label = 0:** status COMPLETED.
- **label = NaN:** other stop reasons, withdrawn, still running, unknown. These rows are kept
  for the statistical and competing-risks analysis but excluded from the classifier.

`stop_reason` is the main reason Claude Haiku 5.5 gave each `why_stopped` text, validated against our
hand labels in notebook 07. Terminated trials with no `why_stopped` are `not_reported`. `stop_reason_v0`,
the first-pass keyword rules in `scripts/03_build_dataset.py`, is kept for comparison.

## Stop-reason labeling (notebook 07)

We hand-label 500 `why_stopped` texts to check the v0 keyword labels and an LLM labeler.
Read `docs/stop_reason_labeling_guide.md` first, then fill in your sheet in
`data/labels/stop_reasons/sheet_<name>.xlsx` (batch 1 first, then batch 2). Commit only your own sheet.

```bash
.venv/bin/python scripts/stop_reason_sheets.py         # already run; makes the sample and sheets
.venv/bin/python scripts/stop_reason_llm.py sample     # LLM labels for the 500 texts (set LLM_* in .env)
.venv/bin/python scripts/make_stop_reason_notebook.py  # regenerates notebook 07
```
On Windows use `.venv\Scripts\python` in place of `.venv/bin/python`.

### LLM labels for every terminated trial

Claude Haiku 5.5 labeled all 13,151 distinct `why_stopped` texts in `data/labels/stop_reasons/all_texts.csv`
(`llm/all_claude-haiku-5-5_batch-100.csv`) and the 500 sample texts notebook 07 scores it on
(`llm/sample_claude-haiku-5-5_batch-100.csv`). `scripts/03_build_dataset.py` joins these labels to the trials,
so after the labels change, rerun step 3 of the pipeline and then the notebooks.

To relabel, put `ANTHROPIC_API_KEY` in `.env` (paid API) and set `LLM_MODEL=claude-haiku-5-5`,
`LLM_MIN_INTERVAL=1` and `LLM_BATCH_SIZE=100`, then run `stop_reason_llm.py sample` and `stop_reason_llm.py all`.
The Gemini files in `llm/` are from earlier free-tier attempts and aren't used.

## Streamlit tool

Paste a trial's eligibility criteria and design to see its predicted risk of termination for low enrollment, the
features driving it, and how the risk changes when a restriction or criteria line is removed. It uses notebook 09's
model C, rebuilt by `scripts/train_app_model.py` (needs `trials.parquet` and the outputs of notebooks 03 and 04).

```bash
.venv/bin/python scripts/train_app_model.py   # about a minute; saves models/app_model.json
.venv/bin/streamlit run app.py                # opens http://localhost:8501
```

Loading a registered trial by NCT ID needs `data/processed/trials.parquet` and `disease_area.parquet`; everything
else needs only `models/`.

## Leakage warning

These columns describe the trial's **final** state, not what was known at the start.
Do not use them as model features as-is:

| Column | Problem |
|---|---|
| `enrollment`, `enrollment_type` | becomes the *actual* count after the trial ends (tiny for terminated trials) |
| `completion_date`, anything in `calculated_values` about duration | known only at the end |
| `n_facilities`, `n_countries` | sites are added/removed while recruiting |

## Layout

```
src/db.py                   AACT connection (reads .env)
src/features.py             model features for one trial (used by the Streamlit tool)
scripts/01..03              data pipeline
app.py, models/             Streamlit tool and its model
data/raw/                   extracted tables (git-ignored)
data/processed/             analysis dataset (git-ignored)
data/labels/                hand and LLM labels (committed)
notebooks/                  exploration
docs/                       proposal
```
