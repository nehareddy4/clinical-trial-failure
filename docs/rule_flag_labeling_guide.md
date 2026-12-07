# Rule-flag labeling guide

Notebook 03 marks each trial yes or no for 12 restriction types by searching its eligibility criteria for keywords
(the patterns are in `src/features.py`). Our main findings depend on these flags, but nobody has checked how often
they are right. Keyword searches go wrong in both directions. "EGFR mutation" (a cancer gene) is read as eGFR (a
kidney test), and "nursing mothers" isn't matched because the keyword is "breastfeeding".

We hand-label 160 trials and compare our answers with the keyword flags, which gives each rule type a precision
(when the keywords say yes, how often they are right) and a recall (of the trials that really have the rule, how
many the keywords find).

## What to do

1. Pull the repo and open `data/labels/rule_flags/sheet_<yourname>.xlsx` in Excel (or in Google Sheets, then
   download it again as `.xlsx` under the same name).
2. Each trial starts with a shaded row: its row number, `item_id`, NCT ID and **12 yellow cells**. Its eligibility
   criteria are in the rows right under it. Read them, then answer `Y` or `N` in all 12 yellow cells (they are
   dropdowns). The column names are at the top, and the `types` tab says what each one means. Use `notes` (the last
   column) if you are unsure.
3. Do trials 1–12 first. Everyone has the same 12 trials, so they measure how well we agree. Save, commit and push
   your sheet, then carry on with the rest (trials 13–49) without waiting.
4. Label from the text in the sheet alone. Don't look up the trial, don't look at the keyword flags (in notebook 03's
   output or by running the code on these trials), don't edit the `item_id` column, and don't sort or delete rows.
5. Commit and push **only your own sheet**, so nobody gets merge conflicts.

It takes 2–3 hours. About half the trials are cancer trials, which have long criteria and take longer than the rest.

## General rules

1. Mark `Y` if the criteria contain **at least one rule of that type that limits who can join**, in either the
   inclusion or the exclusion criteria. A requirement ("ECOG 0–1") and an exclusion ("no brain metastases") both
   count. Otherwise mark `N`.
2. **The disease the trial studies doesn't count by itself.** "HIV-positive adults" in an HIV trial is not an
   infection rule, and "diagnosed with heart failure" in a heart-failure trial is not a cardiac rule. Limits on top
   of it do count: an eGFR range in a kidney-disease trial (organ function and lab threshold), or excluding
   hepatitis B in an HIV trial (infection).
3. **A mention that limits nobody is `N`**: "concomitant medications are allowed", "pregnancy is not an exclusion".
4. **One line can count for more than one type.** "Creatinine ≤ 1.5 × ULN" is both organ function and lab threshold.
5. If you're unsure, pick the closer answer and write a note.

## The 12 types

| Column | Mark `Y` when the criteria... | Examples |
|---|---|---|
| `pregnancy` | Exclude pregnant or breastfeeding people, or require contraception or a negative pregnancy test. | "not pregnant or nursing"; "women of childbearing potential must use effective contraception"; "negative serum pregnancy test" |
| `substance_use` | Exclude or limit alcohol or drug use (abuse, dependence, a positive drug screen). Smoking alone doesn't count. | "history of alcohol or drug abuse in the past year"; "positive urine drug screen"; "more than 14 drinks a week" |
| `organ_function` | Require adequate kidney or liver function, or exclude kidney or liver disease. Blood counts don't count here. | "creatinine clearance ≥ 60 mL/min"; "AST and ALT ≤ 2.5 × ULN"; "adequate hepatic function"; "cirrhosis"; "on dialysis" |
| `lab_threshold` | Set a numeric cutoff on a lab test. Vital signs, BMI, ECG and imaging results don't count. | "hemoglobin ≥ 9 g/dL"; "platelets ≥ 100,000/mm³"; "HbA1c between 7% and 10%"; "CD4 count > 200" |
| `infection` | Exclude people with HIV or viral hepatitis (B or C), or require negative tests for them. | "known HIV infection"; "active hepatitis B or C"; "positive HBsAg" |
| `cardiac` | Exclude or limit heart conditions or heart test results. High blood pressure or stroke alone don't count. | "myocardial infarction within 6 months"; "NYHA class III–IV heart failure"; "QTc > 470 ms"; "LVEF < 50%"; "unstable angina" |
| `concomitant_meds` | Limit other medicines during the trial: must avoid or stop them, or keep a stable dose. | "no strong CYP3A4 inhibitors"; "requires anticoagulation"; "stable dose of antidepressant for 4 weeks" |
| `prior_therapy` | Set rules about treatment before the trial: previous treatment required or excluded, number of prior lines, treatment-naive, washout periods (drugs, surgery, radiation). Having been in another study, on its own, doesn't count. | "at least one prior line of platinum chemotherapy"; "treatment-naive"; "no prior anti-PD-1 therapy"; "no systemic steroids within 14 days" |
| `prior_malignancy` | Exclude or limit people with a history of another cancer. | "no other malignancy within 5 years, except treated basal cell carcinoma"; "history of cancer" |
| `performance_status` | Require a minimum performance or functional score. | "ECOG 0–2"; "Karnofsky ≥ 70%"; "Lansky ≥ 50"; "WHO performance status 0–1" |
| `cns_mets` | Exclude or limit brain or spinal-cord (CNS) metastases or leptomeningeal disease, including "allowed only if treated and stable". | "known brain metastases"; "treated CNS metastases stable for 4 weeks are allowed" |
| `language_consent` | Require a specific language or literacy, or exclude cognitive impairment or dementia. A general "able to give informed consent" doesn't count. | "English-speaking"; "able to read and write Spanish"; "dementia"; "MMSE < 24" |

## Edge cases

- **Concomitant vs. prior treatment.** A rule about medicines *during* the trial is `concomitant_meds`. A rule about
  treatment *before* it, including washout periods, is `prior_therapy`. "No systemic steroids within 14 days before
  enrollment and none during the study" is both.
- **"Adequate organ function" with no details** counts as `organ_function`. If it then lists numeric limits, it is
  also `lab_threshold`.
- **Blood counts** (hemoglobin, neutrophils, platelets) are `lab_threshold` only, not `organ_function`.
- **Cancer trials requiring cancer** don't make `prior_malignancy` `Y`. Only a rule about a *different*, earlier
  cancer does.
- **Primary brain tumor trials** (e.g. glioblastoma) don't make `cns_mets` `Y` just by requiring the tumor.
- **"Exclusion criteria: none"** or empty sections: judge only the text that is there.
