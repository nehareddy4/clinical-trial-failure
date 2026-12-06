"""Streamlit tool: paste a trial's eligibility criteria and design, and see its predicted risk of being
terminated for low enrollment, which features drive that risk, and what relaxing a criterion does.

The model is notebook 09's model C (XGBoost), rebuilt and saved to models/ by scripts/train_app_model.py.

Run:
  .venv/bin/streamlit run app.py
"""
import hashlib
import json
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
import xgboost as xgb

from src import features as F

ROOT = Path(__file__).resolve().parent
MODEL, META = ROOT / "models/app_model.json", ROOT / "models/app_model_meta.json"
TRIALS, AREA = ROOT / "data/processed/trials.parquet", ROOT / "data/processed/disease_area.parquet"
COLORS = {"design": "#2a78d6", "disease area": "#eb6834", "eligibility": "#1baf7a"}  # as in notebook 09
# risk bands, by which tenth of the 2017-2020 test trials a prediction falls in
BANDS = [("Low", range(0, 4), "green", ":material/check_circle:", "#0aac23"),
         ("Moderate", range(4, 7), "yellow", ":material/info:", "#fbb315"),
         ("Elevated", range(7, 9), "orange", ":material/warning:", "#f18a59"),
         ("High", range(9, 10), "red", ":material/error:", "#dc3c3d")]

st.set_page_config(page_title="Will this trial enroll?", page_icon=":material/groups:", layout="wide")

if not MODEL.exists():
    st.error("No model found. Train it first (takes about a minute):\n\n"
             "`.venv/bin/python scripts/train_app_model.py`")
    st.stop()


@st.cache_resource
def load_model():
    booster = xgb.Booster()
    booster.load_model(str(MODEL))
    return booster, json.loads(META.read_text())


booster, meta = load_model()
if "risk_groups" not in meta:
    st.error("The saved model is from an older version of the tool. Rebuild it:\n\n"
             "`.venv/bin/python scripts/train_app_model.py`")
    st.stop()


def matrix(rows):
    X = pd.DataFrame(rows)[meta["features"]]
    for c in F.CATEGORICAL:
        X[c] = pd.Categorical(X[c], categories=meta["categories"][c])
    return xgb.DMatrix(X, enable_categorical=True)


def predict(rows):
    return booster.predict(matrix(rows))


# ---------- how choices and features are worded ----------

VALUE_NAMES = {
    "phase": {"EARLY_PHASE1": "Early phase 1", "PHASE1": "Phase 1", "PHASE1/PHASE2": "Phase 1/2", "PHASE2": "Phase 2",
              "PHASE2/PHASE3": "Phase 2/3", "PHASE3": "Phase 3", "PHASE4": "Phase 4",
              "NA": "Not applicable (device, behavioral, ...)"},
    "lead_sponsor_class": {"INDUSTRY": "Industry", "OTHER": "Other (university, hospital, nonprofit)", "NIH": "NIH",
                           "FED": "US federal (not NIH)", "OTHER_GOV": "Other government", "NETWORK": "Research network",
                           "INDIV": "Individual", "UNKNOWN": "Unknown", "AMBIG": "Ambiguous"},
    "allocation": {"NA": "Not applicable (single group)", "NON_RANDOMIZED": "Non-randomized"},
    "masking": {"NONE": "None (open label)"},
    "area_source": {"mesh": "MeSH codes", "keyword": "condition keywords", "healthy": "healthy volunteers",
                    "none": "none"},
}
ORDER = {"phase": ["EARLY_PHASE1", "PHASE1", "PHASE1/PHASE2", "PHASE2", "PHASE2/PHASE3", "PHASE3", "PHASE4", "NA"],
         "masking": ["NONE", "SINGLE", "DOUBLE", "TRIPLE", "QUADRUPLE"]}
SELECTS = {"phase": "Phase", "lead_sponsor_class": "Lead sponsor", "primary_purpose": "Primary purpose",
           "allocation": "Allocation", "masking": "Masking", "intervention_model": "Intervention model",
           "has_dmc": "Data monitoring committee", "gender": "Sex eligible",
           "healthy_volunteers": "Accepts healthy volunteers"}
COUNTS = {"number_of_arms": ("Arms", 1), "n_interventions": ("Interventions", 1),
          "n_conditions": ("Conditions listed", 1), "n_collaborators": ("Collaborators", 0)}


def value_name(col, v):
    if col == "primary_area":
        return F.AREA_NAMES.get(v, v)
    if v == "missing":
        return "Not given"
    if v in ("True", "False"):
        return "Yes" if v == "True" else "No"
    return VALUE_NAMES.get(col, {}).get(v, v.replace("_", " ").capitalize())


def options(col):
    cats = meta["categories"][col]
    order = ORDER.get(col, sorted(c for c in cats if c != "missing"))
    return [c for c in order if c in cats] + [c for c in cats if c not in order and c != "missing"] + \
           (["missing"] if "missing" in cats else [])


def lower_first(s):
    return s if s[:2].isupper() else s[0].lower() + s[1:]


def plain(f, v):
    """A feature and its value as a short phrase, e.g. 'Criteria mention HIV or hepatitis'."""
    if f in F.CATEGORICAL:  # first, because area_source also starts with "area_"
        return f"{F.FEATURE_NAMES[f]}: {value_name(f, v)}"
    if f.startswith("rule_"):
        name = lower_first(F.RULE_NAMES[f.removeprefix("rule_")])
        return f"Criteria mention {name}" if v else f"Criteria don't mention {name}"
    if f.startswith("area_"):
        name = lower_first(F.AREA_NAMES[f.removeprefix("area_")])
        return f"Disease areas include {name}" if v else f"Disease areas don't include {name}"
    return F.describe(f, v).replace(" = ", ": ")


def band_of(group):
    return next(b for b in BANDS if group in b[1])


# ---------- inputs: sample, blank form, loading a registered trial ----------

EXAMPLE = {
    "criteria": """Inclusion Criteria:

  * Histologically confirmed metastatic non-small cell lung cancer
  * Age 18 years or older
  * ECOG performance status 0-1
  * Measurable disease per RECIST 1.1
  * Previously treated with at least one platinum-based chemotherapy regimen
  * Adequate organ function: creatinine <= 1.5 x ULN, total bilirubin <= 1.5 x ULN, AST and ALT <= 2.5 x ULN
  * Absolute neutrophil count >= 1.5 x 10^9/L, platelets >= 100 x 10^9/L, hemoglobin >= 9 g/dL
  * Women of childbearing potential must agree to use effective contraception
  * Able to understand and sign written informed consent

Exclusion Criteria:

  * Untreated or symptomatic brain metastases
  * Other malignancy within the past 3 years
  * Known HIV infection or active hepatitis B or C
  * Myocardial infarction within 6 months, NYHA class III-IV heart failure, or QTc > 470 ms
  * Concomitant use of strong CYP3A4 inhibitors
  * Pregnant or breastfeeding
  * Prior treatment with a PD-1 or PD-L1 inhibitor
  * Active autoimmune disease requiring systemic treatment in the past 2 years
  * History of alcohol or drug abuse within 12 months""",
    "phase": "PHASE2", "lead_sponsor_class": "OTHER", "primary_purpose": "TREATMENT", "allocation": "NA",
    "masking": "NONE", "intervention_model": "SINGLE_GROUP", "gender": "ALL", "healthy_volunteers": "False",
    "has_dmc": "True", "number_of_arms": 1, "n_conditions": 1, "n_interventions": 1, "n_collaborators": 0,
    "min_age_yrs": 18.0, "max_age_yrs": None, "areas": ["oncology", "respiratory"],
}
BLANK = {**EXAMPLE, "criteria": "", "phase": "NA", "allocation": "RANDOMIZED", "intervention_model": "PARALLEL",
         "has_dmc": "False", "number_of_arms": 2, "n_interventions": 2, "areas": []}  # most common values
TRIAL_COLS = ["nct_id", "criteria", "start_year", "overall_status", "stop_reason", "label", "minimum_age",
              "maximum_age", *F.DESIGN_CAT, *COUNTS]


def fill(values, loaded=None):
    for k, v in values.items():
        st.session_state[k] = v
    st.session_state.loaded = loaded
    st.session_state.load_msg = None


def add_area(area):
    st.session_state.areas = [*st.session_state.areas, area]


@st.cache_data(show_spinner=False)
def lookup(nct):
    t = pd.read_parquet(TRIALS, columns=TRIAL_COLS, filters=[("nct_id", "==", nct)])
    if t.empty:
        return None
    a = pd.read_parquet(AREA, filters=[("nct_id", "==", nct)])
    return {**t.iloc[0].to_dict(), **(a.iloc[0].to_dict() if len(a) else {})}

@st.cache_resource(show_spinner="Finding similar trials")
def similar_index():
    """TF-IDF index of the criteria of every labeled trial, for the 'Similar past trials' tab."""
    cols = ["nct_id", "criteria", "label", "phase", "lead_sponsor_class", "start_year"]
    past = pd.read_parquet(TRIALS, columns=cols)
    past = past[past["label"].notna() & past["criteria"].fillna("").str.len().gt(100)].reset_index(drop=True)
    past = past.merge(pd.read_parquet(AREA, columns=["nct_id", "primary_area"]), on="nct_id", how="left")
    vec = TfidfVectorizer(stop_words="english", min_df=5, max_features=50000, sublinear_tf=True)
    X = vec.fit_transform(past["criteria"])
    return past.drop(columns="criteria"), vec, X


def known(v):
    return v is not None and not pd.isna(v)


def outcome(rec):
    if rec["label"] == 1:
        return "terminated for low enrollment"
    if rec["overall_status"] == "TERMINATED":
        return f"terminated ({str(rec['stop_reason']).replace('_', ' ')})"
    return str(rec["overall_status"]).replace("_", " ").lower()


def load_trial():
    nct = st.session_state.nct.strip().upper()
    rec = lookup(nct) if nct else None
    if rec is None:
        st.session_state.load_msg = (f"{nct} isn't in the data, which covers interventional trials that started "
                                     "2008–2020." if nct else "Type an NCT ID first, for example NCT03449303.")
        return
    values = {"criteria": rec["criteria"] if isinstance(rec["criteria"], str) else ""}
    for c in F.DESIGN_CAT:
        v = str(rec[c]) if known(rec[c]) else "missing"
        opts = options(c)
        values[c] = v if v in opts else ("missing" if "missing" in opts else opts[0])
    for c in COUNTS:
        values[c] = int(rec[c]) if known(rec[c]) else (0 if c == "n_collaborators" else None)
    for c, text in [("min_age_yrs", "minimum_age"), ("max_age_yrs", "maximum_age")]:
        age = F.age_years(rec[text])
        values[c] = None if np.isnan(age) else age
    values["areas"] = [a for a in F.PRIORITY if rec.get(f"area_{a}")]
    year = int(rec["start_year"])
    seen = "one of the years the model learned from" if year <= 2016 else "after the years the model learned from"
    fill(values, {"nct": nct, "areas": sorted(values["areas"]), "area_source": rec.get("area_source"),
                  "note": f"Started in {year}, {seen}. What actually happened: {outcome(rec)}."})


if "loaded" not in st.session_state:
    fill(EXAMPLE)

# ---------- page ----------

st.title("Will this trial enroll?", anchor=False)
intro, _ = st.columns([2, 1])
intro.markdown("Paste a trial's eligibility criteria and describe its design. The tool estimates the chance the "
               "trial is stopped early because it can't recruit enough patients, and shows which criteria drive "
               "that.")

start = st.columns([1, 1, 2, 0.8, 3], vertical_alignment="bottom")
start[0].button("Sample trial", on_click=fill, args=(EXAMPLE,), width="stretch",
                help="A made-up lung cancer trial with strict criteria")
start[1].button("Blank form", on_click=fill, args=(BLANK,), width="stretch")
if TRIALS.exists() and AREA.exists():
    start[2].text_input("Registered trial", key="nct", placeholder="Load a trial by NCT ID",
                        label_visibility="collapsed")
    start[3].button("Load", on_click=load_trial, width="stretch")
if st.session_state.load_msg:
    st.warning(st.session_state.load_msg, icon=":material/search_off:")
loaded = st.session_state.loaded
if loaded:
    st.info(f"Loaded **{loaded['nct']}**. {loaded['note']}", icon=":material/description:")

left, right = st.columns([1.15, 1], gap="large")

with left:
    st.subheader("Eligibility criteria", anchor=False)
    criteria = st.text_area("Eligibility criteria", key="criteria", height=330, label_visibility="collapsed",
                            placeholder="Inclusion Criteria:\n\n  * ...\n\nExclusion Criteria:\n\n  * ...",
                            help="As written on ClinicalTrials.gov: inclusion criteria, then exclusion criteria, "
                                 "one per line.")
    st.subheader("Trial details", anchor=False)
    design_tab, people_tab, area_tab = st.tabs(["Design", "Participants", "Disease area"])
    with design_tab:
        grid = st.columns(2)
        for i, col in enumerate(["phase", "lead_sponsor_class", "primary_purpose", "allocation", "masking",
                                 "intervention_model", "has_dmc"]):
            grid[i % 2].selectbox(SELECTS[col], options(col), key=col,
                                  format_func=lambda v, col=col: value_name(col, v))
        grid = st.columns(4)
        for i, (col, (name, low)) in enumerate(COUNTS.items()):
            grid[i].number_input(name, min_value=low, step=1, key=col, placeholder="Not given")
    with people_tab:
        grid = st.columns(2)
        for i, col in enumerate(["gender", "healthy_volunteers"]):
            grid[i].selectbox(SELECTS[col], options(col), key=col, format_func=lambda v, col=col: value_name(col, v))
        grid[0].number_input("Minimum age (years)", min_value=0.0, max_value=120.0, step=1.0, format="%g",
                             key="min_age_yrs", placeholder="No lower limit")
        grid[1].number_input("Maximum age (years)", min_value=0.0, max_value=120.0, step=1.0, format="%g",
                             key="max_age_yrs", placeholder="No upper limit")
    with area_tab:
        st.multiselect("Areas the trial's conditions fall in", F.PRIORITY, key="areas",
                       format_func=lambda a: F.AREA_NAMES[a], placeholder="Pick every area that applies",
                       help="The model learned areas from the MeSH codes of each trial's conditions (notebook 04). "
                            "Breast cancer, for example, counts as both cancer and skin and connective tissue.")

    design = {k: st.session_state[k] for k in [*SELECTS, *COUNTS, "min_age_yrs", "max_age_yrs"]}
    areas = st.session_state.areas

    # checks on the inputs: things that are easy to miss and move the prediction a lot
    suggested = F.suggest_areas(criteria)
    for a in suggested:
        if a not in areas:
            name = lower_first(F.AREA_NAMES[a].split(" (")[0])
            st.info(f"The inclusion criteria mention {name}, but it isn't one of the disease areas.",
                    icon=":material/lightbulb:")
            st.button(f"Add {name}", key=f"add_{a}", on_click=add_area, args=(a,))
    if design["healthy_volunteers"] == "True" and (set(areas) - {"healthy"} or suggested):
        st.warning("Accepts healthy volunteers is set to Yes, but the trial seems to study patients with a "
                   "condition. Yes lowers the predicted risk a lot, so check it.", icon=":material/warning:")
    if known(design["min_age_yrs"]) and known(design["max_age_yrs"]) and design["min_age_yrs"] > design["max_age_yrs"]:
        st.error("The minimum age is above the maximum age.", icon=":material/error:")
    if not criteria.strip():
        st.info("No criteria yet. Without them the prediction uses only the trial details.",
                icon=":material/edit_note:")

# a loaded trial keeps its own area source (MeSH or keyword) until its areas are changed
source = loaded["area_source"] if loaded and sorted(areas) == loaded["areas"] else None


def features(text, **changes):
    return F.trial_features(text, {**design, **changes}, areas, source)


row = features(criteria)
risk = float(predict([row])[0])
groups = pd.DataFrame(meta["risk_groups"])
group = int(min(np.searchsorted(groups["upper"].to_numpy(), risk), 9))
band, _, badge_color, icon, band_hex = band_of(group)
percentile = float(np.interp(risk, meta["test_percentiles"], np.arange(101)))
dark = st.context.theme.type == "dark"
ink, faint, rule = ("#fafafa", "#3a3936", "#6b6a66") if dark else ("#31333f", "#e4e3df", "#8a8984")

contrib = booster.predict(matrix([row]), pred_contribs=True)[0]
shap = pd.DataFrame({"feature": meta["features"], "shap": contrib[:-1].astype(float)})
shap["group"] = shap["feature"].map(F.GROUP)
shap["label"] = [plain(f, row[f]) for f in shap["feature"]]
shap["odds"] = (np.exp(shap["shap"]) - 1) * 100

with right, st.container(border=True):
    st.badge(f"{band} risk", icon=icon, color=badge_color)
    n = int(round(risk * 100))
    squares = pd.DataFrame({"i": range(100)}).assign(col=lambda d: d.i % 10, row=lambda d: d.i // 10,
                                                      state=lambda d: np.where(d.i < n, "stopped", "finished"))
    array = alt.Chart(squares).mark_rect(cornerRadius=2).encode(
        x=alt.X("col:O", axis=None, scale=alt.Scale(paddingInner=0.22)),
        y=alt.Y("row:O", axis=None, scale=alt.Scale(paddingInner=0.22)),
        color=alt.Color("state:N", scale=alt.Scale(domain=["stopped", "finished"], range=["#dc3c3d", faint]),
                        legend=None),
        tooltip=alt.value(None)).properties(width=150, height=150).configure_view(stroke=None)
    a, b = st.columns([1, 1.4], vertical_alignment="center")
    a.altair_chart(array, width="content")
    with b:
        st.title(f"{risk:.1%}", anchor=False)
        st.markdown("chance of being stopped early for low enrollment")
    if n:
        st.markdown(f"About **{n} in 100** {'trial' if n == 1 else 'trials'} like this one "
                    f"{'is' if n == 1 else 'are'} stopped for low enrollment (red squares); the rest finish.")
    else:
        st.markdown("Fewer than **1 in 100** trials like this one are stopped for low enrollment.")
    st.markdown(f"That is **{risk / meta['rate_all']:.1f} times** the risk of an average trial "
                f"({meta['rate_all']:.1%}), and higher than **{percentile:.0f}%** of trials that started "
                f"2017–2020.")
    up = shap[shap["shap"] > 0.02].nlargest(3, "shap")
    down = shap[shap["shap"] < -0.02].nsmallest(3, "shap")
    for title, part, color in [("What raises it", up, "red"), ("What lowers it", down, "green")]:
        if len(part):
            st.markdown(f"**{title}**\n" + "\n".join(f"- :{color}[{o:+.0f}%] {l}"
                                                    for o, l in zip(part["odds"], part["label"])))
    st.caption("Percentages are changes in the odds of being stopped, compared with an average trial. They show "
               "what the model leans on, not what causes failure.")

# ---------- explore ----------

st.subheader("Explore the prediction", anchor=False)
groups_tab, factors_tab, relax_tab, edit_tab, similar_tab, about_tab = st.tabs(
    ["Compared with other trials", "Every factor", "Relax a restriction", "Edit line by line",
     "Similar past trials", "About the model"])

with groups_tab:
    g = groups.assign(group=np.arange(1, 11), failed_pct=lambda d: d.failed * 100,
                      predicted_pct=lambda d: d.predicted * 100,
                      band=[band_of(k)[0] for k in range(10)], op=[1.0 if k == group else 0.45 for k in range(10)])
    x = alt.X("group:O", title="Predicted-risk group, from lowest (1) to highest (10)", axis=alt.Axis(labelAngle=0))
    y = alt.Y("failed_pct:Q", title="Actually stopped for low enrollment (%)")
    bars = alt.Chart(g).mark_bar(size=40, cornerRadiusTopLeft=4, cornerRadiusTopRight=4).encode(
        x=x, y=y, opacity=alt.Opacity("op:Q", scale=None, legend=None),
        color=alt.Color("band:N", scale=alt.Scale(domain=[b[0] for b in BANDS], range=[b[4] for b in BANDS]),
                        legend=alt.Legend(title=None, orient="top")),
        tooltip=[alt.Tooltip("group:O", title="Group"), alt.Tooltip("band:N", title="Band"),
                 alt.Tooltip("failed_pct:Q", title="Actually stopped (%)", format=".1f"),
                 alt.Tooltip("predicted_pct:Q", title="Average prediction (%)", format=".1f"),
                 alt.Tooltip("n:Q", title="Trials", format=",")])
    mine = alt.Chart(g[g["group"] == group + 1]).mark_text(dy=-10, color=ink, fontWeight="bold").encode(
        x=x, y=y, text=alt.Text("failed_pct:Q", format=".1f"))
    avg = pd.DataFrame({"y": [meta["rate_test"] * 100], "text": [f"All trials: {meta['rate_test']:.1%}"]})
    line = alt.Chart(avg).mark_rule(color=rule).encode(y="y:Q")
    line_text = alt.Chart(avg).mark_text(align="left", dx=4, dy=-7, color=ink).encode(
        y="y:Q", x=alt.value(0), text="text:N")
    st.altair_chart((bars + line + line_text + mine).properties(height=320))
    this = g.iloc[group]
    st.markdown(f"This trial falls in **group {group + 1}**, where **{this['failed_pct']:.1f}%** of "
                f"{int(this['n']):,} trials were actually stopped for low enrollment.")
    st.caption(f"Each bar is a tenth of the {meta['n_test']:,} trials that started 2017–2020, sorted by the "
               "model's predicted risk; the model never saw these trials while learning. Lower-risk groups really "
               f"did fail less often, though even the lowest group wasn't zero ({g['failed_pct'].iloc[0]:.1f}%).")

with factors_tab:
    top = shap.loc[shap["shap"].abs().sort_values(ascending=False).index[:15]].assign(
        mult=lambda d: np.exp(d["shap"]), one=1.0, text=lambda d: [f"{o:+.0f}%" for o in d["odds"]])
    order = top.sort_values("shap", ascending=False)["label"].tolist()
    lo, hi = min(top["mult"].min(), 1) / 1.12, max(top["mult"].max(), 1) * 1.12
    ticks = [t for t in [0.25, 1 / 3, 0.5, 2 / 3, 0.8, 1, 1.25, 1.5, 2, 3, 4] if lo <= t <= hi]
    x = alt.X("mult:Q", title="Change in the odds of being stopped for low enrollment",
              scale=alt.Scale(type="log", domain=[lo, hi], nice=False),
              axis=alt.Axis(values=ticks, labelExpr="(datum.value >= 1 ? '+' : '') + "
                                                    "format((datum.value - 1) * 100, '.0f') + '%'"))
    y = alt.Y("label:N", sort=order, title=None, axis=alt.Axis(labelLimit=420))
    bars = alt.Chart(top).mark_bar(size=16).encode(
        x=x, x2="one:Q", y=y,
        color=alt.Color("group:N", scale=alt.Scale(domain=list(COLORS), range=list(COLORS.values())),
                        legend=alt.Legend(title=None, orient="top")),
        tooltip=[alt.Tooltip("label:N", title="Factor"), alt.Tooltip("group:N", title="Group"),
                 alt.Tooltip("text:N", title="Change in odds")])
    text = [alt.Chart(top).transform_filter(test).mark_text(align=align, dx=dx, color=ink).encode(
                x=x, y=y, text="text:N")
            for test, align, dx in [("datum.shap >= 0", "left", 4), ("datum.shap < 0", "right", -4)]]
    base = alt.Chart(pd.DataFrame({"x": [1.0]})).mark_rule(color=rule).encode(x="x:Q")
    st.altair_chart((bars + base + text[0] + text[1]).properties(height=30 * len(top)))
    totals = (np.exp(shap.groupby("group")["shap"].sum()) - 1) * 100
    st.caption(f"The 15 factors that move this prediction most, out of {len(shap)}, compared with an average "
               f"trial. Together the design factors change the odds by {totals.get('design', 0):+.0f}%, the "
               f"disease area by {totals.get('disease area', 0):+.0f}% and the eligibility criteria by "
               f"{totals.get('eligibility', 0):+.0f}%. These are SHAP values from the model.")
    if st.toggle("Show every factor as a table"):
        st.dataframe(shap.sort_values("shap", key=abs, ascending=False)[["label", "group", "odds"]],
                     hide_index=True, column_config={
                         "label": "Factor", "group": "Group",
                         "odds": st.column_config.NumberColumn("Change in odds (%)", format="%+.0f")})

with relax_tab:
    found = F.rules_in(criteria)
    variants, info = [], []
    for r in found:
        text2, k = F.relax_rule(criteria, r)
        left_over = F.rules_in(text2)
        variants.append(features(text2))
        info.append({"Restriction": F.RULE_NAMES[r] + (" (still matched)" if r in left_over else ""),
                     "Found in": F.first_match(criteria, r), "Lines removed": k,
                     "Also drops": ", ".join(F.RULE_NAMES[o] for o in found if o != r and o not in left_over)})
    if known(design["max_age_yrs"]):
        variants.append(features(criteria, max_age_yrs=None))
        info.append({"Restriction": f"Upper age limit ({design['max_age_yrs']:g} years)",
                     "Found in": "Maximum age", "Lines removed": 0, "Also drops": ""})
    if not variants:
        st.info("No restrictions found yet. Paste criteria above, or set a maximum age.")
    else:
        table = pd.DataFrame(info)
        table["Risk without it"] = predict(variants) * 100
        table["Change"] = np.round(table["Risk without it"] - risk * 100, 1) + 0.0
        table = table.sort_values("Change")[
            ["Restriction", "Risk without it", "Change", "Lines removed", "Also drops", "Found in"]]
        best = table.iloc[0]
        if best["Change"] <= -0.1:
            st.markdown(f"Removing **{lower_first(best['Restriction'])}** lowers the risk most: from "
                        f"{risk:.1%} to {best['Risk without it']:.1f}%.")
        else:
            st.markdown("No single restriction lowers the risk by more than 0.1 points.")
        st.dataframe(table, hide_index=True, height=35 * (len(table) + 1) + 3, column_config={
            "Risk without it": st.column_config.NumberColumn(format="%.1f%%"),
            "Change": st.column_config.NumberColumn("Change (points)", format="%+.1f"),
            "Lines removed": st.column_config.NumberColumn(help="Criteria lines that mention the restriction"),
            "Also drops": st.column_config.TextColumn(help="Other restrictions that were only in those lines"),
            "Found in": st.column_config.TextColumn(width="large", help="Where the keyword first appears")})
        st.caption("Removing a restriction deletes every criteria line that mentions it, so the criteria also get "
                   "shorter and have fewer items, which the model uses too. Restrictions are found by keyword "
                   "(notebook 03), so check the matched text. A lower risk means similar trials enrolled more "
                   "often, not that the restriction is safe to drop.")
        missing = [F.RULE_NAMES[r] for r in F.RULES if r not in found]
        if missing:
            st.caption("Not found in these criteria: " + "; ".join(lower_first(m) for m in missing) + ".")

with edit_tab:
    lines = F.criteria_lines(criteria)
    if not lines:
        st.info("Paste criteria above to edit them line by line.")
    else:
        alone = predict([features(F.drop_lines(criteria, [l["line"]])) for l in lines]) * 100 - risk * 100
        alone = np.round(alone, 1) + 0.0  # so a tiny drop shows as +0.0, not -0.0
        lines_table = pd.DataFrame({
            "Remove": False, "Section": [l["section"] for l in lines], "Criterion": [l["text"] for l in lines],
            "Change if removed": alone,
            "Mentions": [", ".join(lower_first(F.RULE_NAMES[r]) for r in l["rules"]) for l in lines]})
        st.markdown("Tick the lines to remove. *Change if removed* is what removing that line alone does.")
        edited = st.data_editor(
            lines_table, hide_index=True, disabled=["Section", "Criterion", "Change if removed", "Mentions"],
            height=min(35 * (len(lines_table) + 1) + 3, 840),
            key="lines_" + hashlib.md5(criteria.encode()).hexdigest(),  # start fresh when the criteria change
            column_config={"Remove": st.column_config.CheckboxColumn(width="small"),
                           "Section": st.column_config.TextColumn(width="small"),
                           "Criterion": st.column_config.TextColumn(width="large"),
                           "Change if removed": st.column_config.NumberColumn(
                               "Change if removed (points)", format="%+.1f")})
        drop = [lines[i]["line"] for i in np.flatnonzero(edited["Remove"].to_numpy())]
        if drop:
            new_text = F.drop_lines(criteria, drop)
            new_row = features(new_text)
            new_risk = float(predict([new_row])[0])
            st.metric(f"Risk without {len(drop)} line{'s' * (len(drop) > 1)}", f"{new_risk:.1%}",
                      delta=f"{(new_risk - risk) * 100:+.1f} points", delta_color="inverse")
            changed = [{"Feature": F.FEATURE_NAMES[f], "Before": F.describe(f, row[f]).split(" = ")[1],
                        "After": F.describe(f, new_row[f]).split(" = ")[1]}
                       for f in F.ELIG_NUM if row[f] != new_row[f]]
            if changed:
                st.dataframe(pd.DataFrame(changed), hide_index=True)
            with st.expander("Criteria with these lines removed"):
                st.code(new_text, language=None)

with similar_tab:
    if not (TRIALS.exists() and AREA.exists()):
        st.info("This needs data/processed/trials.parquet and disease_area.parquet on this computer.")
    elif not criteria.strip():
        st.info("Paste criteria above to find similar past trials.")
    else:
        past, vec, X = similar_index()
        sims = (X @ vec.transform([criteria]).T).toarray().ravel()
        cand = past.assign(similarity=sims)
        if st.toggle("Only trials in the same primary disease area", value=True):
            cand = cand[cand["primary_area"] == row["primary_area"]]
        if loaded:                                   # don't show the loaded trial itself
            cand = cand[cand["nct_id"] != loaded["nct"]]
        top = cand.nlargest(10, "similarity")

        st.markdown("These are the past trials whose eligibility criteria are most similar to yours, "
                    "and what happened to each of them.")     
        st.dataframe(pd.DataFrame({
            "Trial": "https://clinicaltrials.gov/study/" + top["nct_id"],
            "Similarity": top["similarity"],
            "What happened": np.where(top["label"] == 1, "Stopped: low enrollment", "Completed"),
            "Phase": [value_name("phase", str(v)) for v in top["phase"].fillna("missing")],
            "Sponsor": [value_name("lead_sponsor_class", str(v)) for v in top["lead_sponsor_class"].fillna("missing")],
            "Started": top["start_year"].astype("Int64"),
        }), hide_index=True, column_config={
            "Trial": st.column_config.LinkColumn(display_text=r"https://clinicaltrials\.gov/study/(.*)"),
            "Similarity": st.column_config.ProgressColumn(format="%.2f", min_value=0, max_value=1)})
        st.caption("Similarity measures how much the criteria share the same important words (TF-IDF, 0 to 1). "
                   "These are separate from the model's prediction and 10 trials is a small sample, so read "
                   "them as examples, not as a second estimate.")

with about_tab:
    t = meta["test"]
    st.markdown(f"""
**What it predicts.** Whether a trial is terminated with low enrollment as the reason, rather than completed.
Stop reasons were labeled by a language model and checked against hand labels (notebook 07). On average
{meta['rate_all']:.1%} of trials ended this way.

**The model.** Notebook 09's model C: XGBoost ({meta['params']['trees']} trees of depth
{meta['params']['max_depth']}) using design, disease-area and eligibility features. It learned from
{meta['n_train']:,} trials that started 2008–2016.

**How good it is.** On {meta['n_test']:,} trials that started 2017–2020, which it never saw: PR-AUC
{t['pr_auc']:.3f} (random guessing scores {meta['rate_test']:.3f}) and ROC-AUC {t['roc_auc']:.3f}. Of the 10% it
ranks riskiest, {t['top10_failure_rate']:.1%} were stopped for low enrollment, against {meta['rate_test']:.1%}
overall. It is good at sorting trials into lower and higher risk, but most high-risk trials still finish.

**Limits.**
- The effects are patterns learned from past trials, not causes. Relaxing a criterion can change who enrolls
  and the trial's safety, which the model can't see.
- It only predicts stopping for low enrollment, not stopping for safety, efficacy or funding.
- Restrictions are found by keyword (notebook 03), not by reading the criteria.
- Where a trial recruits isn't used, because AACT only keeps each trial's final site list (notebook 02).

To rebuild the model after the data changes, run `.venv/bin/python scripts/train_app_model.py`
(last built {meta['built']}).
""")
