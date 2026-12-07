"""Score the hand check of the 12 eligibility rule flags: how often notebook 03's keyword rules agree with us.

Reads data/labels/rule_flags/sample.csv and every sheet_<name>.xlsx there (complete or not), then prints
  1. how many rows each person has filled in,
  2. how well we agree on the 12 trials everyone labels (Fleiss' kappa),
  3. for each rule type, the weighted precision, recall and F1 of the keyword flags against our labels, with
     95% bootstrap intervals; the weights make them describe all 163,789 labeled trials,
  4. where the keywords and our labels disagree, to show which keywords misfire.
It saves the table in 3 to results.csv and the disagreements to errors.csv.

For a trial everyone labels, our answer is the majority. A 2-2 tie is left out until it is settled in
adjudicated.csv (columns item_id, rule, value, note).

Run:  .venv/bin/python scripts/rule_flag_score.py [label folder]
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.stats.inter_rater import fleiss_kappa

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import features as F  # noqa: E402
from src.rule_flags import ANNOTATORS, LABEL_DIR, RULE_ORDER, YN, read_sheet, sheet_path  # noqa: E402

N_BOOT = 2000


def load(label_dir):
    s = pd.read_csv(label_dir / "sample.csv")
    sheets = [read_sheet(a, label_dir) for a in ANNOTATORS if sheet_path(a, label_dir).exists()]
    if not sheets:
        raise SystemExit(f"No sheet_<name>.xlsx files in {label_dir}")
    labels = pd.concat(sheets, ignore_index=True)
    long = labels.melt(id_vars=["item_id", "annotator", "notes"], value_vars=RULE_ORDER,
                       var_name="rule", value_name="value")
    return s, labels, long


def progress(s, labels):
    print("1. Rows filled in (all 12 columns)")
    for a, df in labels.groupby("annotator", sort=False):
        expected = set(s.loc[s["assigned_to"].isin(["all", a]), "item_id"])
        filled = df.set_index("item_id")[RULE_ORDER].notna()
        done, partial = filled.all(axis=1), filled.any(axis=1) & ~filled.all(axis=1)
        line = f"   {a:7} {int(done.sum()):3} of {len(expected)}"
        if partial.any():
            line += f"; partly filled: {', '.join(partial[partial].index)}"
        stray = set(df["item_id"]) - expected
        if stray:
            line += f"; not on this person's sheet: {', '.join(sorted(stray))}"
        print(line)


def agreement(s, long):
    shared = set(s.loc[s["role"] == "shared", "item_id"])
    v = long[long["item_id"].isin(shared) & long["value"].notna()]
    counts = (v.groupby(["rule", "item_id"])["value"].value_counts().unstack(fill_value=0)
              .reindex(columns=YN, fill_value=0))
    k = int(counts.sum(axis=1).max()) if len(counts) else 0
    print(f"\n2. Agreement on the shared trials ({k} people)")
    if k < 2:
        print("   needs at least two people's labels on the shared trials")
        return None
    full = counts[counts.sum(axis=1) == k]
    rows = []
    with warnings.catch_warnings(), np.errstate(divide="ignore", invalid="ignore"):
        warnings.simplefilter("ignore")
        for r in RULE_ORDER:
            c = full.loc[r] if r in full.index.get_level_values(0) else full.iloc[:0]
            rows.append({"rule": r, "trials": len(c),
                         "all agree": (c.max(axis=1) == k).mean() if len(c) else np.nan,
                         "kappa": fleiss_kappa(c.to_numpy()) if len(c) else np.nan})
        pooled = fleiss_kappa(full.to_numpy())
    table = pd.DataFrame(rows).set_index("rule")
    print(table.to_string(float_format=lambda x: f"{x:.2f}"))
    print(f"   all 12 types together: Fleiss' kappa {pooled:.2f} on {len(full)} trial-type pairs "
          "(kappa is blank where everyone gave the same answer on every trial)")
    return pooled


def our_answer(long, label_dir):
    v = long[long["value"].notna()]
    if v.empty:
        return pd.Series(dtype=object)
    votes = (v.assign(y=v["value"].eq("Y").astype(int))
             .groupby(["item_id", "rule"])["y"].agg(yes="sum", n="size"))
    votes["truth"] = pd.Series(np.select([votes["yes"] * 2 > votes["n"], votes["yes"] * 2 < votes["n"]],
                                         ["Y", "N"], default=""), index=votes.index).replace("", None)
    adj = label_dir / "adjudicated.csv"
    if adj.exists():
        a = pd.read_csv(adj, dtype=str).set_index(["item_id", "rule"])["value"].str.strip().str.upper()
        a = a[a.index.isin(votes.index)]
        votes.loc[a.index, "truth"] = a
    ties = votes[votes["truth"].isna()]
    if len(ties):
        print(f"\n   {len(ties)} tie(s) left out until settled in adjudicated.csv: "
              + ", ".join(f"{i} {r}" for i, r in ties.index[:12]) + (" ..." if len(ties) > 12 else ""))
    return votes["truth"].dropna()


def weighted(w, code, truth, mask):
    """Weighted precision, recall and F1 per rule. Arrays: w (B x items), code/truth/mask (items x rules)."""
    tp = w @ (code & truth & mask)
    flagged = w @ (code & mask)
    real = w @ (truth & mask)
    with np.errstate(divide="ignore", invalid="ignore"):
        p, r = tp / flagged, tp / real
        f1 = 2 * p * r / (p + r)
    return p, r, f1


def scores(s, truth):
    t = truth.unstack("rule").reindex(columns=RULE_ORDER)
    items = s.set_index("item_id").loc[t.index]
    mask = t.notna().to_numpy()
    tru = (t == "Y").to_numpy()
    code = np.array([[r in F.rules_in(text) for r in RULE_ORDER] for text in items["criteria"]])
    w = items["weight"].to_numpy(float)

    p, r, f1 = weighted(w[None, :], code, tru, mask)

    # bootstrap: resample trials within each stratum
    rng = np.random.default_rng(0)
    mult = np.zeros((N_BOOT, len(items)))
    for stratum in items["stratum"].unique():
        idx = np.flatnonzero(items["stratum"].to_numpy() == stratum)
        mult[:, idx] = rng.multinomial(len(idx), np.full(len(idx), 1 / len(idx)), size=N_BOOT)
    bp, br, bf = weighted(mult * w, code, tru, mask)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ci = {k: np.nanpercentile(b, [2.5, 97.5], axis=0) for k, b in [("p", bp), ("r", br), ("f1", bf)]}

    with np.errstate(divide="ignore", invalid="ignore"):
        share_real = (w @ (tru & mask)) / (w @ mask)
        share_flag = (w @ (code & mask)) / (w @ mask)
    res = pd.DataFrame({
        "trials": mask.sum(0), "keyword yes": (code & mask).sum(0), "our yes": (tru & mask).sum(0),
        "precision": p[0], "precision lo": ci["p"][0], "precision hi": ci["p"][1],
        "recall": r[0], "recall lo": ci["r"][0], "recall hi": ci["r"][1],
        "f1": f1[0], "f1 lo": ci["f1"][0], "f1 hi": ci["f1"][1],
        "share with rule (ours)": share_real, "share flagged (keywords)": share_flag,
    }, index=pd.Index(RULE_ORDER, name="rule"))

    errors = []
    for i, item in enumerate(items.index):
        for j, rule in enumerate(RULE_ORDER):
            if mask[i, j] and code[i, j] != tru[i, j]:
                errors.append({"item_id": item, "nct_id": items.at[item, "nct_id"], "rule": rule,
                               "kind": "false yes" if code[i, j] else "missed",
                               "keyword match": F.first_match(items.at[item, "criteria"], rule) if code[i, j] else ""})
    return res, pd.DataFrame(errors, columns=["item_id", "nct_id", "rule", "kind", "keyword match"])


def show(res, errors, labels):
    def iv(row, k):
        return "   —" if np.isnan(row[k]) else f"{row[k]:.2f} ({row[k + ' lo']:.2f}–{row[k + ' hi']:.2f})"
    print("\n3. Keyword flags against our labels (weighted to all labeled trials; 95% bootstrap intervals)")
    print(f"   {'rule':19} {'trials':>6} {'kw yes':>6} {'our yes':>7}   {'precision':18} {'recall':18} "
          f"{'F1':18} {'share: ours / keywords':>22}")
    for rule, row in res.iterrows():
        print(f"   {rule:19} {row['trials']:6.0f} {row['keyword yes']:6.0f} {row['our yes']:7.0f}   "
              f"{iv(row, 'precision'):18} {iv(row, 'recall'):18} {iv(row, 'f1'):18} "
              f"{row['share with rule (ours)']:10.1%} / {row['share flagged (keywords)']:.1%}")

    print(f"\n4. Disagreements: {len(errors)} "
          f"({(errors['kind'] == 'false yes').sum()} false yes, {(errors['kind'] == 'missed').sum()} missed)")
    notes = labels[labels["notes"].str.strip() != ""].groupby("item_id")["notes"].agg(" | ".join)
    for rule, g in errors.groupby("rule", sort=False):
        print(f"   {rule}: {(g['kind'] == 'false yes').sum()} false yes, {(g['kind'] == 'missed').sum()} missed")
        for e in g.head(3).itertuples():
            extra = e._5 if e.kind == "false yes" else ("note on this trial: " + notes[e.item_id] if e.item_id in notes else "")
            print(f"      {e.item_id} {e.nct_id} {e.kind}: {extra[:150]}")


def main():
    label_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else LABEL_DIR
    s, labels, long = load(label_dir)
    progress(s, labels)
    agreement(s, long)
    truth = our_answer(long, label_dir)
    if truth.empty:
        print("\nNo labels yet.")
        return
    res, errors = scores(s, truth)
    show(res, errors, labels)
    res.round(4).to_csv(label_dir / "results.csv")
    errors.to_csv(label_dir / "errors.csv", index=False)
    print(f"\nsaved {label_dir / 'results.csv'} and {label_dir / 'errors.csv'}")


if __name__ == "__main__":
    main()
