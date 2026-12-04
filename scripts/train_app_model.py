"""Train the model behind the Streamlit tool (app.py) and save it to models/.

It is notebook 09's model C: XGBoost on design, disease-area and eligibility features, tuned on 2015-2016,
fit on trials that started 2008-2016 and tested on 2017-2020. The test PR-AUC printed at the end should
match notebook 09's.

Needs data/processed/trials.parquet, eligibility_features.parquet (notebook 03) and disease_area.parquet
(notebook 04).

Run:
  .venv/bin/python scripts/train_app_model.py
"""
import json
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import features as F  # noqa: E402

PROCESSED = ROOT / "data/processed"
OUT = ROOT / "models"
GRID = [{"max_depth": d, "min_child_weight": w} for d in [3, 6] for w in [1, 20]]
BASE = dict(learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, tree_method="hist", enable_categorical=True,
            max_cat_to_onehot=1, n_jobs=-1, random_state=0)


def check_features(trials, elig, area):
    """The app computes features with src/features.py; make sure they match what the model was trained on."""
    for name, table in [("eligibility_features", elig), ("disease_area", area)]:
        if not trials["nct_id"].isin(table["nct_id"]).all():
            raise SystemExit(f"data/processed/{name}.parquet is older than trials.parquet: rerun notebook "
                             f"{'03' if name == 'eligibility_features' else '04'} first.")
    sample = trials.sample(5000, random_state=0)[["nct_id", "criteria"]]
    mine = pd.DataFrame([F.eligibility_features(t) for t in sample["criteria"]], index=sample["nct_id"])
    saved = elig.set_index("nct_id").loc[sample["nct_id"], mine.columns.drop("criteria_n_chars")].astype(float)
    bad = (mine[saved.columns] != saved).any(axis=1)
    assert not bad.any(), f"src/features.py disagrees with notebook 03 on {bad.sum()} trials, e.g. {bad.idxmax()}"
    length = trials.set_index("nct_id").loc[sample["nct_id"], "criteria_n_chars"]
    assert np.allclose(mine["criteria_n_chars"], length, equal_nan=True), "criteria length differs from the data"

    assert [c for c in area.columns if c.startswith("area_") and c != "area_source"] + ["n_areas"] == F.AREA_NUM
    assert [c for c in elig.columns if c.startswith("rule_")] == [c for c in F.ELIG_NUM if c.startswith("rule_")]
    rows = area.sample(5000, random_state=0)
    for _, r in rows.iterrows():
        picked = [a for a in F.PRIORITY if r[f"area_{a}"]]
        got = F.area_features(picked, r["area_source"])
        assert (got["primary_area"], got["n_areas"]) == (r["primary_area"], r["n_areas"]), r["nct_id"]
    print("features: src/features.py matches notebooks 03 and 04 on 5,000 sampled trials")


def main():
    trials = pd.read_parquet(PROCESSED / "trials.parquet")
    elig = pd.read_parquet(PROCESSED / "eligibility_features.parquet")
    area = pd.read_parquet(PROCESSED / "disease_area.parquet")
    check_features(trials, elig, area)

    # same preparation as notebook 09
    df = trials[trials["label"].notna()].merge(elig, on="nct_id", how="left").merge(area, on="nct_id", how="left")
    df["label"] = df["label"].astype(int)
    df["min_age_yrs"] = df["minimum_age"].map(F.age_years)
    df["max_age_yrs"] = df["maximum_age"].map(F.age_years)
    df["has_max_age"] = df["maximum_age"].notna().astype(int)
    df["n_collaborators"] = df["n_collaborators"].fillna(0)
    df[F.AREA_NUM + F.ELIG_NUM] = df[F.AREA_NUM + F.ELIG_NUM].astype(float)
    for col in F.CATEGORICAL:
        df[col] = df[col].astype("object").fillna("missing").astype(str).astype("category")

    train, test = df[df["start_year"] <= 2016], df[df["start_year"] >= 2017]
    inner, valid = train[train["start_year"] <= 2014], train[train["start_year"] >= 2015]
    X = F.FEATURES

    tuning = []
    for params in GRID:
        m = xgb.XGBClassifier(n_estimators=2000, eval_metric="aucpr", early_stopping_rounds=50, **BASE, **params)
        m.fit(inner[X], inner["label"], eval_set=[(valid[X], valid["label"])], verbose=False)
        score = average_precision_score(valid["label"], m.predict_proba(valid[X])[:, 1])
        tuning.append({**params, "trees": m.best_iteration + 1, "validation_pr_auc": score})
        print(f"  depth {params['max_depth']}, min_child_weight {params['min_child_weight']}: "
              f"{m.best_iteration + 1} trees, validation PR-AUC {score:.4f}")
    best = max(tuning, key=lambda t: t["validation_pr_auc"])

    model = xgb.XGBClassifier(n_estimators=best["trees"], max_depth=best["max_depth"],
                              min_child_weight=best["min_child_weight"], **BASE)
    model.fit(train[X], train["label"])
    p = model.predict_proba(test[X])[:, 1]
    y = test["label"].to_numpy()
    top10 = p >= np.quantile(p, 0.9)
    metrics = {"pr_auc": average_precision_score(y, p), "roc_auc": roc_auc_score(y, p),
               "top10_threshold": float(np.quantile(p, 0.9)), "top10_failure_rate": float(y[top10].mean())}

    OUT.mkdir(exist_ok=True)
    model.save_model(str(OUT / "app_model.json"))
    meta = {
        "built": date.today().isoformat(),
        "features": X,
        "categories": {c: [v for v in df[c].cat.categories if (train[c] == v).any()] for c in F.CATEGORICAL},
        "params": {k: best[k] for k in ("max_depth", "min_child_weight", "trees")},
        "n_train": len(train), "n_test": len(test),
        "rate_all": float(df["label"].mean()), "rate_train": float(train["label"].mean()),
        "rate_test": float(y.mean()),
        "test": metrics,
        # predicted risk of the 2017-2020 test trials at every percentile, to place a new trial among them
        "test_percentiles": np.quantile(p, np.linspace(0, 1, 101)).tolist(),
        # the test trials in ten equal groups by predicted risk, and how many in each actually failed
        "risk_groups": [{"upper": float(p[g == k].max()), "predicted": float(p[g == k].mean()),
                         "failed": float(y[g == k].mean()), "n": int((g == k).sum())}
                        for g in [pd.qcut(p, 10, labels=False)] for k in range(10)],
    }
    (OUT / "app_model_meta.json").write_text(json.dumps(meta, indent=1))
    print(f"model: depth {best['max_depth']}, min_child_weight {best['min_child_weight']}, {best['trees']} trees")
    print(f"test 2017-2020: PR-AUC {metrics['pr_auc']:.4f}, ROC-AUC {metrics['roc_auc']:.4f}, "
          f"failure rate in top 10% {metrics['top10_failure_rate']:.1%} (test rate {y.mean():.1%})")
    print("saved", (OUT / "app_model.json").relative_to(ROOT), "and", (OUT / "app_model_meta.json").relative_to(ROOT))


if __name__ == "__main__":
    main()
