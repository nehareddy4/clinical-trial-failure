"""Model features for a single trial, for the Streamlit tool (app.py) and scripts/train_app_model.py.

The rules are copied from the notebooks, so change both if one changes:
  eligibility features  -> notebook 03 (split_criteria, count_items, RULES)
  disease area          -> notebook 04 (AREAS in priority order, primary area, n_areas)
  design features, ages -> notebooks 05 and 09 (age_years, column groups)
scripts/train_app_model.py checks that these functions reproduce eligibility_features.parquet and
disease_area.parquet before it saves a model.
"""
import re

import numpy as np

# ---------- eligibility text (notebook 03) ----------

RULES = {
    "organ_function":     r"creatinine|egfr|renal function|bilirubin|\bast\b|\balt\b|hepatic function|liver function",
    "lab_threshold":      r"x\s*uln|×\s*uln|upper limit of normal|mg/dl|/mm3|g/dl|10\^9",
    "prior_malignancy":   r"prior malignan|other malignan|history of (?:cancer|malignan)|second (?:primary )?malignan",
    "prior_therapy":      r"prior (?:treatment|therapy|chemotherapy)|previously treated|previous (?:treatment|therapy)",
    "performance_status": r"ecog|karnofsky|performance status",
    "pregnancy":          r"pregnan|breast[- ]?feeding|lactating|contracepti",
    "infection":          r"\bhiv\b|hepatitis|\bhbv\b|\bhcv\b",
    "cardiac":            r"myocardial infarction|heart failure|qtc|arrhythmia|nyha",
    "cns_mets":           r"brain metasta|cns metasta|central nervous system metasta",
    "language_consent":   r"english|able to (?:read|understand)|cognitive impair|dementia",
    "concomitant_meds":   r"concomitant|cyp3a|strong inhibitor|anticoagula",
    "substance_use":      r"alcohol|substance (?:abuse|use)|drug abuse",
}
RULE_NAMES = {
    "organ_function": "Organ function (creatinine, bilirubin, AST/ALT)",
    "lab_threshold": "Lab thresholds (× ULN, mg/dL, cell counts)",
    "prior_malignancy": "Prior or other cancers",
    "prior_therapy": "Prior treatment",
    "performance_status": "Performance status (ECOG, Karnofsky)",
    "pregnancy": "Pregnancy, breastfeeding, contraception",
    "infection": "HIV or hepatitis",
    "cardiac": "Heart conditions (MI, heart failure, QTc)",
    "cns_mets": "Brain or CNS metastases",
    "language_consent": "Language or cognitive ability",
    "concomitant_meds": "Other medications (concomitant, CYP3A)",
    "substance_use": "Alcohol or substance use",
}
BULLET = re.compile(r"^\s*(?:[\*\-•]|\d+[\.\)])\s+", flags=re.M)
EXCLUSION_HEADER = re.compile(r"exclusion\s+criteria\s*:?", flags=re.I)


def split_criteria(text):
    if not isinstance(text, str):
        return "", ""
    parts = EXCLUSION_HEADER.split(text, maxsplit=1)
    inclusion = re.sub(r"inclusion\s+criteria\s*:?", "", parts[0], flags=re.I)
    exclusion = parts[1] if len(parts) > 1 else ""
    return inclusion, exclusion


def count_items(section):
    return len(BULLET.findall(section))


def rules_in(text):
    """Names of the restriction types whose keywords appear in the text."""
    if not isinstance(text, str):
        return []
    return [name for name, pattern in RULES.items() if re.search(pattern, text, flags=re.I)]


def eligibility_features(text):
    """Notebook 03's features for one criteria text. Blank text counts as missing, as in the data."""
    if not isinstance(text, str) or not text.strip():
        text = None
    inclusion, exclusion = split_criteria(text)
    found = set(rules_in(text))
    out = {"criteria_n_chars": float(len(text)) if text else np.nan,
           "n_inclusion": float(count_items(inclusion)),
           "n_exclusion": float(count_items(exclusion)),
           "n_rule_types": float(len(found))}
    out.update({f"rule_{name}": float(name in found) for name in RULES})
    return out


def criteria_lines(text):
    """Each non-blank line of the criteria, with its section and the rule types it mentions.
    Lines holding a section header are left out: removing one would merge the two sections."""
    if not isinstance(text, str):
        return []
    rows, section = [], "inclusion"
    for i, line in enumerate(text.splitlines()):
        stripped = line.strip()
        if EXCLUSION_HEADER.search(line):
            section = "exclusion"
            continue
        if not stripped or re.fullmatch(r"inclusion\s+criteria\s*:?", stripped, flags=re.I):
            continue
        rows.append({"line": i, "section": section, "text": stripped, "rules": rules_in(line)})
    return rows


def drop_lines(text, lines):
    """The criteria text without the given line numbers (from criteria_lines)."""
    lines = set(lines)
    return "\n".join(l for i, l in enumerate(text.splitlines()) if i not in lines)


def relax_rule(text, rule):
    """The criteria text without every line that mentions a rule type, and how many lines that was."""
    hits = [r["line"] for r in criteria_lines(text) if rule in r["rules"]]
    return drop_lines(text, hits), len(hits)


def first_match(text, rule, width=50):
    """A short piece of the text around the first keyword match for a rule type."""
    m = re.search(RULES[rule], text or "", flags=re.I)
    if not m:
        return ""
    start, end = max(m.start() - width, 0), min(m.end() + width, len(text))
    snippet = " ".join(text[start:end].split())
    return ("…" if start else "") + snippet + ("…" if end < len(text) else "")


# ---------- disease area (notebook 04) ----------

# in notebook 04's priority order; a trial's primary area is the first one it is flagged for
AREAS = ["oncology", "infectious", "mental_health", "renal_urologic", "cardiovascular", "metabolic_endocrine",
         "respiratory", "digestive", "reproductive_pregnancy", "musculoskeletal", "skin_connective",
         "eye_ent_oral", "neurology", "blood", "immune", "injury", "congenital", "behavioral", "symptoms_other"]
PRIORITY = AREAS + ["healthy"]
AREA_NAMES = {
    "oncology": "Cancer", "infectious": "Infectious disease", "mental_health": "Mental health",
    "renal_urologic": "Kidney and urologic", "cardiovascular": "Cardiovascular",
    "metabolic_endocrine": "Metabolic and endocrine (incl. diabetes)", "respiratory": "Respiratory",
    "digestive": "Digestive", "reproductive_pregnancy": "Reproductive and pregnancy",
    "musculoskeletal": "Musculoskeletal", "skin_connective": "Skin and connective tissue (incl. breast)",
    "eye_ent_oral": "Eye, ear-nose-throat, oral", "neurology": "Neurology", "blood": "Blood and lymphatic",
    "immune": "Immune system", "injury": "Injuries", "congenital": "Congenital and hereditary",
    "behavioral": "Behavioral (smoking, exercise, adherence)", "symptoms_other": "Symptoms, pain and other",
    "healthy": "Healthy volunteers only (no disease)", "unclassified": "Unclassified",
}


def area_features(areas, source=None):
    """Area flags, primary area, number of areas and area source for the selected areas.
    "healthy" only applies when no disease area is picked, as in notebook 04. With no source given,
    a disease area counts as MeSH-coded, which is how 79% of trials got theirs."""
    areas = set(areas)
    if areas - {"healthy"}:
        areas.discard("healthy")
    out = {f"area_{a}": float(a in areas) for a in PRIORITY}
    out["primary_area"] = next((a for a in PRIORITY if a in areas), "unclassified")
    out["n_areas"] = float(sum(a in areas for a in AREAS))
    out["area_source"] = source or ("healthy" if areas == {"healthy"} else "mesh" if areas else "none")
    return out


# keyword patterns from notebook 04, where they fill in areas for trials MeSH missed. The app only uses them to
# suggest areas, and only on the inclusion criteria: exclusion criteria name diseases a trial leaves out.
AREA_KEYWORDS = {
    "oncology":            r"cancer|tumou?r|carcinoma|leuka?emia|lymphoma|myeloma|neoplas|sarcoma|melanoma|glioma|metasta|malignan",
    "infectious":          r"\bhiv\b|hiv-1|hepatitis|covid|sars-cov|influenza|malaria|tubercul|infection|vaccin",
    "cardiovascular":      r"hypertension|blood pressure|heart|cardiac|coronary|atrial fib|stroke",
    "metabolic_endocrine": r"diabet|obes|overweight",
    "skin_connective":     r"psoria|dermatitis|eczema|acne",
    "eye_ent_oral":        r"macula|retin|glaucoma|cataract|myopia|visual acuity|dry eye|dental|periodont|teeth|tooth",
}


def suggest_areas(text):
    """Disease areas whose keywords appear in the inclusion criteria."""
    inclusion = split_criteria(text)[0].lower()
    return [a for a, pattern in AREA_KEYWORDS.items() if re.search(pattern, inclusion)]


# ---------- design (notebooks 05 and 09) ----------

UNIT_TO_YEARS = {"year": 1, "month": 1/12, "week": 1/52.18, "day": 1/365.25, "hour": 1/8766, "minute": 1/525960}


def age_years(s):
    if not isinstance(s, str):
        return np.nan
    m = re.match(r"\s*([\d.]+)\s*([a-z]+?)s?\s*$", s.lower())
    if not m or m.group(2) not in UNIT_TO_YEARS:
        return np.nan
    return float(m.group(1)) * UNIT_TO_YEARS[m.group(2)]


DESIGN_CAT = ["phase", "lead_sponsor_class", "primary_purpose", "allocation", "masking",
              "intervention_model", "gender", "healthy_volunteers", "has_dmc"]
DESIGN_NUM = ["number_of_arms", "n_conditions", "n_interventions", "n_collaborators",
              "min_age_yrs", "max_age_yrs", "has_max_age"]
AREA_CAT = ["primary_area", "area_source"]
AREA_NUM = [f"area_{a}" for a in PRIORITY] + ["n_areas"]
ELIG_NUM = ["criteria_n_chars", "n_inclusion", "n_exclusion", "n_rule_types"] + [f"rule_{r}" for r in RULES]
CATEGORICAL = DESIGN_CAT + AREA_CAT
FEATURES = DESIGN_CAT + AREA_CAT + DESIGN_NUM + AREA_NUM + ELIG_NUM  # notebook 09, model C
GROUP = {**{c: "design" for c in DESIGN_CAT + DESIGN_NUM}, **{c: "disease area" for c in AREA_CAT + AREA_NUM},
         **{c: "eligibility" for c in ELIG_NUM}}



def trial_features(criteria, design, areas, area_source=None):
    """One model row. design holds the DESIGN_CAT values as strings ("missing" if unknown) and
    number_of_arms, n_conditions, n_interventions, n_collaborators, min_age_yrs, max_age_yrs (None if unknown;
    no maximum age means no upper limit, no collaborators means zero)."""
    def num(v):
        return np.nan if v is None or (isinstance(v, float) and np.isnan(v)) else float(v)
    row = {c: str(design[c]) for c in DESIGN_CAT}
    for c in ["number_of_arms", "n_conditions", "n_interventions", "min_age_yrs", "max_age_yrs"]:
        row[c] = num(design.get(c))
    row["n_collaborators"] = num(design.get("n_collaborators")) if design.get("n_collaborators") else 0.0
    row["has_max_age"] = float(not np.isnan(row["max_age_yrs"]))
    row.update(area_features(areas, area_source))
    row.update(eligibility_features(criteria))
    return row


FEATURE_NAMES = {
    "phase": "Phase", "lead_sponsor_class": "Sponsor type", "primary_purpose": "Primary purpose",
    "allocation": "Allocation", "masking": "Masking", "intervention_model": "Intervention model",
    "gender": "Sex eligible", "healthy_volunteers": "Accepts healthy volunteers",
    "has_dmc": "Data monitoring committee", "number_of_arms": "Arms", "n_conditions": "Conditions listed",
    "n_interventions": "Interventions", "n_collaborators": "Collaborators", "min_age_yrs": "Minimum age",
    "max_age_yrs": "Maximum age", "has_max_age": "Upper age limit", "primary_area": "Primary disease area",
    "area_source": "How the area was assigned", "n_areas": "Disease areas spanned",
    "criteria_n_chars": "Criteria length", "n_inclusion": "Inclusion criteria", "n_exclusion": "Exclusion criteria",
    "n_rule_types": "Restriction types (strictness)",
    **{f"area_{a}": f"Area: {AREA_NAMES[a]}" for a in PRIORITY},
    **{f"rule_{r}": f"Rule: {RULE_NAMES[r]}" for r in RULES},
}
YES_NO = {"has_max_age", *(f"area_{a}" for a in PRIORITY), *(f"rule_{r}" for r in RULES)}


def describe(feature, value):
    """'Exclusion criteria = 14', 'Rule: HIV or hepatitis = yes' and so on, for the driver chart."""
    name = FEATURE_NAMES.get(feature, feature)
    if isinstance(value, str):
        shown = AREA_NAMES.get(value, value) if feature == "primary_area" else value
    elif value is None or (isinstance(value, float) and np.isnan(value)):
        shown = "no limit" if feature in ("min_age_yrs", "max_age_yrs") else "not given"
    elif feature in YES_NO:
        shown = "yes" if value else "no"
    elif feature == "criteria_n_chars":
        shown = f"{value:,.0f} characters"
    elif feature in ("min_age_yrs", "max_age_yrs"):
        shown = f"{value:g} years"
    else:
        shown = f"{value:g}"
    return f"{name} = {shown}"
