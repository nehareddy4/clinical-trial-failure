"""Helpers for the hand check of the 12 eligibility rule flags (the keyword rules of notebook 03).

scripts/rule_flag_setup.py draws the sample and writes one Excel sheet per person; scripts/rule_flag_score.py
compares our labels with the keyword flags. docs/rule_flag_labeling_guide.md explains the definitions below with
examples.
"""
from pathlib import Path

import pandas as pd

from src import features as F

ROOT = Path(__file__).resolve().parents[1]
LABEL_DIR = ROOT / "data" / "labels" / "rule_flags"
ANNOTATORS = ["manish", "neha", "shweta", "sushma"]
YN = ["Y", "N"]

# labeling order, most common first
RULE_ORDER = ["pregnancy", "substance_use", "organ_function", "lab_threshold", "infection", "cardiac",
              "concomitant_meds", "prior_therapy", "prior_malignancy", "performance_status", "cns_mets",
              "language_consent"]
assert sorted(RULE_ORDER) == sorted(F.RULES)

SHORT = {
    "pregnancy": "Pregnancy, breastfeeding, contraception",
    "substance_use": "Alcohol or drug use",
    "organ_function": "Kidney or liver function",
    "lab_threshold": "Numeric lab cutoff",
    "infection": "HIV or hepatitis B/C",
    "cardiac": "Heart conditions or heart tests",
    "concomitant_meds": "Other medicines during the trial",
    "prior_therapy": "Treatment before the trial",
    "prior_malignancy": "History of another cancer",
    "performance_status": "Performance score (ECOG, Karnofsky)",
    "cns_mets": "Brain or CNS metastases",
    "language_consent": "Language, literacy or cognition",
}

# Y when the criteria contain at least one rule of this type that limits who can join (see the guide)
DEFINITIONS = {
    "pregnancy": "Excludes pregnant or breastfeeding people, or requires contraception or a negative pregnancy "
                 "test.",
    "substance_use": "Excludes or limits alcohol or drug use (abuse, dependence, a positive drug screen). "
                     "Smoking alone doesn't count.",
    "organ_function": "Requires adequate kidney or liver function, or excludes kidney or liver disease "
                      "(creatinine, eGFR, creatinine clearance, bilirubin, AST/ALT, cirrhosis, dialysis). "
                      "Blood counts don't count here.",
    "lab_threshold": "A numeric cutoff on a lab test (blood counts, creatinine, bilirubin, HbA1c, CD4, viral load, "
                     "PSA...). Vital signs, BMI, ECG and imaging results don't count.",
    "infection": "Excludes people with HIV or viral hepatitis (B or C), or requires negative tests for them.",
    "cardiac": "Excludes or limits heart conditions or heart test results (heart attack, heart failure, angina, "
               "arrhythmia, QTc, LVEF, NYHA class). High blood pressure or stroke alone don't count.",
    "concomitant_meds": "Limits other medicines during the trial: must avoid or stop them, or keep a stable dose "
                        "(e.g. no strong CYP3A4 inhibitors, no anticoagulants). 'Other medicines are allowed' "
                        "doesn't count.",
    "prior_therapy": "Rules about treatment before the trial: previous treatment required or excluded, number of "
                     "prior lines, treatment-naive, washout periods (drugs, surgery, radiation). Having been in "
                     "another study, on its own, doesn't count.",
    "prior_malignancy": "Excludes or limits people with a history of another cancer (often 'except skin cancer').",
    "performance_status": "Requires a minimum performance or functional score (ECOG, Karnofsky, Lansky, WHO).",
    "cns_mets": "Excludes or limits brain or spinal-cord (CNS) metastases or leptomeningeal disease, including "
                "'allowed only if treated and stable'.",
    "language_consent": "Requires a specific language or literacy (e.g. English-speaking, able to read), or "
                        "excludes cognitive impairment or dementia. A general 'able to give informed consent' "
                        "doesn't count.",
}
assert list(DEFINITIONS) == list(SHORT) == RULE_ORDER


def sheet_path(annotator, label_dir=LABEL_DIR):
    return Path(label_dir) / f"sheet_{annotator}.xlsx"


def read_sheet(annotator, label_dir=LABEL_DIR):
    """One person's labels: item_id, notes and a Y/N/None column per rule type. Only the rows that start a
    trial (item_id filled in) hold answers; the criteria text rows under them are skipped."""
    path = sheet_path(annotator, label_dir)
    df = pd.read_excel(path, sheet_name="labels", dtype=str)
    df.columns = [str(c).strip() for c in df.columns]
    missing = [c for c in ["item_id"] + RULE_ORDER if c not in df.columns]
    if missing:
        raise ValueError(f"{path.name} is missing columns {missing}")
    df = df[df["item_id"].fillna("").str.strip().str.match(r"RF\d+$")].copy()
    yes_no = {"Y": "Y", "YES": "Y", "N": "N", "NO": "N"}
    for r in RULE_ORDER:
        df[r] = df[r].fillna("").str.strip().str.upper().map(yes_no)   # anything else, including blank, is None
    df["notes"] = df["notes"].fillna("") if "notes" in df else ""
    return df[["item_id"] + RULE_ORDER + ["notes"]].assign(annotator=annotator)
