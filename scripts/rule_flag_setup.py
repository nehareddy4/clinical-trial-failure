"""Draw the sample for the hand check of the 12 eligibility rule flags and write one Excel sheet per person.

160 of the 163,789 labeled trials the models use, stratified into cancer and other trials (80 each), because four
rule types (performance status, brain metastases, prior cancers, prior treatment) are mostly in cancer trials.
Each trial is weighted by the number of labeled trials it stands for, so weighted precision and recall describe
all of them. 12 trials are on every sheet, to measure how well we agree; the other 148 are dealt out, 37 per
person, so each sheet has 49 trials.

Each person gets data/labels/rule_flags/sheet_<name>.xlsx. Every trial has one row with 12 yellow Y/N cells,
and its eligibility criteria are in the rows right under it, one line per row.

Run once:  .venv/bin/python scripts/rule_flag_setup.py
Existing sheets are not overwritten unless --force is given.
"""
import math
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import features as F  # noqa: E402
from src.rule_flags import ANNOTATORS, DEFINITIONS, LABEL_DIR, RULE_ORDER, SHORT, YN, sheet_path  # noqa: E402

SEED = 20261207
N_PER_STRATUM = {"cancer": 80, "other": 80}
N_SHARED_PER_STRATUM = 6   # on every sheet: 12 trials
CHARS_PER_MINUTE = 700     # rough reading speed for the time estimate


def build_frame():
    t = pd.read_parquet(ROOT / "data/processed/trials.parquet", columns=["nct_id", "label", "criteria"])
    t = t[t["label"].notna() & t["criteria"].fillna("").str.strip().ne("")]
    area = pd.read_parquet(ROOT / "data/processed/disease_area.parquet", columns=["nct_id", "area_oncology"])
    t = t.merge(area, on="nct_id", how="left")
    t["stratum"] = np.where(t["area_oncology"].fillna(0).astype(bool), "cancer", "other")
    return t.drop(columns=["label", "area_oncology"]).reset_index(drop=True)


def draw_sample(frame, rng):
    parts = []
    for stratum, n in N_PER_STRATUM.items():
        pool = frame[frame["stratum"] == stratum]
        parts.append(pool.sample(n, random_state=rng.integers(2**31)).assign(N_h=len(pool), n_h=n))
    s = pd.concat(parts, ignore_index=True)
    s["weight"] = s["N_h"] / s["n_h"]
    s = s.sample(frac=1, random_state=rng.integers(2**31)).reset_index(drop=True)
    s.insert(0, "item_id", [f"RF{i:03d}" for i in range(1, len(s) + 1)])
    s["n_chars"] = s["criteria"].str.len()
    return s


def assign(s):
    s["role"], s["assigned_to"] = "unique", ""
    for stratum in N_PER_STRATUM:   # s is shuffled, so the first few of each stratum are a random pick
        shared = s[s["stratum"] == stratum].index[:N_SHARED_PER_STRATUM]
        s.loc[shared, ["role", "assigned_to"]] = ["shared", "all"]
    # deal the rest out in snake order by stratum and length, so everyone gets a similar mix and reading load
    order = ANNOTATORS + ANNOTATORS[::-1]
    rest = s[s["role"] == "unique"].sort_values(["stratum", "n_chars"])
    for k, idx in enumerate(rest.index):
        s.loc[idx, "assigned_to"] = order[k % len(order)]
    return s


def check_flags(s):
    """The keyword flags the score script will use must match notebook 03's saved ones."""
    saved = pd.read_parquet(ROOT / "data/processed/eligibility_features.parquet",
                            columns=["nct_id"] + [f"rule_{r}" for r in RULE_ORDER]).set_index("nct_id")
    saved = saved.loc[s["nct_id"]].astype(bool).to_numpy()
    mine = np.array([[r in F.rules_in(text) for r in RULE_ORDER] for text in s["criteria"]])
    if (saved != mine).any():
        raise SystemExit("src/features.py and data/processed/eligibility_features.parquet disagree: "
                         "rerun notebook 03 first.")


def sheet_rows(s, annotator, rng):
    shared = s[s["role"] == "shared"].sort_values("item_id")
    mine = s[(s["role"] == "unique") & (s["assigned_to"] == annotator)]
    mine = mine.sample(frac=1, random_state=rng.integers(2**31))
    rows = pd.concat([shared.assign(shared=True), mine.assign(shared=False)], ignore_index=True)
    rows.insert(0, "row", range(1, len(rows) + 1))
    return rows


def readable(text):
    """Drop ClinicalTrials.gov's markdown escapes (\\<, \\>, \\&...) for reading. The keyword flags are scored on
    the original text."""
    return re.sub(r"\\([<>&*_#\[\]()~|=+-])", r"\1", text.strip())


TEXT_WIDTH = 95          # column width of the criteria text
CHARS_PER_LINE = 105     # about how many characters fit on one wrapped line of it
HEADER = re.compile(r"^\s*(key\s+)?(inclusion|exclusion)\s+criteria\s*:?", re.I)
COLUMNS = ["row", "item_id", "criteria"] + RULE_ORDER + ["notes"]
FIRST_RULE, LAST_RULE = get_column_letter(4), get_column_letter(3 + len(RULE_ORDER))
NOTES = get_column_letter(len(COLUMNS))


def write_sheet(rows, path):
    wb = Workbook()
    ws = wb.active
    ws.title = "labels"
    thin = Side(style="thin", color="BFBFBF")
    box = Border(left=thin, right=thin, top=thin, bottom=thin)
    answer_fill = PatternFill("solid", fgColor="FFF2CC")
    trial_fill = PatternFill("solid", fgColor="DDEBEC")
    shared_fill = PatternFill("solid", fgColor="F8E3A3")

    ws.append(COLUMNS)
    for cell in ws[1]:
        cell.font = Font(bold=True)
        cell.alignment = Alignment(text_rotation=90 if cell.value in RULE_ORDER else 0,
                                   horizontal="center", vertical="bottom")
    ws.row_dimensions[1].height = 125
    ws.append(["", "", "For each trial, read the criteria under its row, then answer Y or N in its 12 yellow cells. "
               "Definitions are in the 'types' tab; rules and examples in docs/rule_flag_labeling_guide.md."])
    ws["C2"].alignment = Alignment(wrap_text=True, vertical="top")
    ws["C2"].font = Font(italic=True, color="555555")
    ws.row_dimensions[2].height = 32

    answer_ranges = []
    for r in rows.itertuples():
        ws.append([r.row, r.item_id, f"{r.nct_id}" + ("   ·   on everyone's sheet" if r.shared else "")]
                  + [""] * len(RULE_ORDER) + [""])
        i = ws.max_row
        for col in range(1, 4):
            ws.cell(i, col).font = Font(bold=True)
            ws.cell(i, col).fill = shared_fill if (r.shared and col <= 2) else trial_fill
            ws.cell(i, col).border = Border(top=Side(style="medium", color="0F6E74"))
        for col in range(4, len(COLUMNS) + 1):
            ws.cell(i, col).fill = answer_fill
            ws.cell(i, col).border = box
            ws.cell(i, col).alignment = Alignment(horizontal="center", vertical="center")
        ws.cell(i, len(COLUMNS)).alignment = Alignment(wrap_text=True, vertical="center")
        ws.row_dimensions[i].height = 22
        answer_ranges.append(f"{FIRST_RULE}{i}:{LAST_RULE}{i}")

        for line in [x for x in readable(r.criteria).split("\n") if x.strip()]:   # skip blank lines
            ws.append(["", "", line])
            j = ws.max_row
            cell = ws.cell(j, 3)
            cell.alignment = Alignment(wrap_text=True, vertical="top")
            if HEADER.match(line):
                cell.font = Font(bold=True, color="0F6E74")
            n_lines = max(1, math.ceil(len(line) / CHARS_PER_LINE))
            ws.row_dimensions[j].height = 15 * n_lines + (3 if n_lines > 1 else 0)
        ws.append([])

    widths = {"row": 5, "item_id": 8, "criteria": TEXT_WIDTH, "notes": 40}
    for j, col in enumerate(COLUMNS, start=1):
        ws.column_dimensions[get_column_letter(j)].width = widths.get(col, 4.3)
    ws.freeze_panes = "D3"
    dv = DataValidation(type="list", formula1='"' + ",".join(YN) + '"', allow_blank=True,
                        showErrorMessage=True, error="Y or N (see the 'types' tab)")
    ws.add_data_validation(dv)
    for rng_ in answer_ranges:
        dv.add(rng_)

    wt = wb.create_sheet("types")
    wt.append(["column", "short name", "mark Y when the criteria have at least one rule that..."])
    for rule in RULE_ORDER:
        wt.append([rule, SHORT[rule], DEFINITIONS[rule]])
    wt.append([])
    for line in ["General rules:",
                 "1. Y if the criteria have at least one rule of that type that limits who can join, in either the "
                 "inclusion or the exclusion criteria. Otherwise N.",
                 "2. The disease the trial studies doesn't count by itself (an HIV trial requiring HIV isn't an "
                 "infection rule), but limits on top of it do.",
                 "3. A mention that limits nobody ('other medicines are allowed') is N.",
                 "4. One line can count for more than one type.",
                 "5. Label from the text alone. If unsure, pick the closer answer and write a note."]:
        wt.append(["", "", line])
    for c, w in zip("ABC", [20, 36, 110]):
        wt.column_dimensions[c].width = w
    for row in wt.iter_rows(min_row=2):
        row[2].alignment = Alignment(wrap_text=True, vertical="top")
    for cell in wt[1]:
        cell.font = Font(bold=True)
    wb.save(path)


def main():
    force = "--force" in sys.argv
    existing = [sheet_path(a) for a in ANNOTATORS if sheet_path(a).exists()]
    if existing and not force:
        raise SystemExit(f"Sheets already exist ({', '.join(p.name for p in existing)}). They may hold labels, so "
                         "nothing was written. Use --force only to start over.")
    LABEL_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)

    frame = build_frame()
    s = assign(draw_sample(frame, rng))
    check_flags(s)
    s.to_csv(LABEL_DIR / "sample.csv", index=False)

    print(f"Frame: {len(frame):,} labeled trials with criteria; "
          + ", ".join(f"{k} {v:,}" for k, v in frame["stratum"].value_counts().items()))
    for a in ANNOTATORS:
        rows = sheet_rows(s, a, rng)
        write_sheet(rows, sheet_path(a))
        minutes = rows["n_chars"].sum() / CHARS_PER_MINUTE + len(rows) * 0.5
        print(f"wrote {sheet_path(a).relative_to(ROOT)}: {len(rows)} trials, "
              f"{rows['n_chars'].sum():,} characters to read, about {minutes / 60:.1f} hours")
    print("\nSample:", s.groupby(["stratum", "role"]).size().to_dict())


if __name__ == "__main__":
    main()
