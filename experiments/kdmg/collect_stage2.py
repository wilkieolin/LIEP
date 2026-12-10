#!/usr/bin/env python3
"""LIEP-KDMG stage 2: pair each slow-probe recovery run with REGEN stage 4d's run on the same cell and draw.

Usage (repo root): python3 experiments/kdmg/collect_stage2.py
Reads  kdmg/results/recovery/<cell>_d<k>_w0.005.csv and regen/results/recovery/<cell>_d<k>.csv.
Writes kdmg/results/stage2.csv (long: item, arm, model, seed, metric, value; one row per draw, plus
       derived metrics diff_vs_centred and gain_vs_w0.02 under arm lockin_w0.005)
   and kdmg/results/stage2_summary.csv (model, arm, metric, stat in median/min/max/n, value).
"""
import csv, glob, os, statistics
from pathlib import Path

D = Path(__file__).resolve().parent
REGEN = D.parent / "regen" / "results" / "recovery"
rows = []
for f in sorted(glob.glob(str(D / "results" / "recovery" / "*_w0.005.csv"))):
    tag = os.path.basename(f)[: -len("_w0.005.csv")]
    cell, draw = tag.rsplit("_d", 1)
    slow = {r["arm"]: float(r["value"]) for r in csv.DictReader(open(f)) if r["metric"] == "acc_ep"}
    reg = {r["arm"]: float(r["value"]) for r in csv.DictReader(open(REGEN / f"{tag}.csv")) if r["metric"] == "acc_ep"}
    assert abs(slow["damaged"] - reg["damaged"]) < 1e-9, f"{tag}: damaged start differs from REGEN's"
    vals = {"lockin_w0.005": slow["lockin_w0.005"], "lockin_w0.02": reg["lockin"], "centred": reg["centred"],
            "bp": reg["bp"], "damaged": reg["damaged"], "clean": reg["clean"]}
    for arm, v in vals.items():
        rows.append(dict(item="LIEP-KDMG", arm=arm, model=cell, seed=int(draw), metric="acc_ep", value=v))
    rows.append(dict(item="LIEP-KDMG", arm="lockin_w0.005", model=cell, seed=int(draw), metric="diff_vs_centred",
                     value=vals["lockin_w0.005"] - vals["centred"]))
    rows.append(dict(item="LIEP-KDMG", arm="lockin_w0.005", model=cell, seed=int(draw), metric="diff_vs_bp",
                     value=vals["lockin_w0.005"] - vals["bp"]))
    rows.append(dict(item="LIEP-KDMG", arm="lockin_w0.005", model=cell, seed=int(draw), metric="gain_vs_w0.02",
                     value=vals["lockin_w0.005"] - vals["lockin_w0.02"]))

cols = ["item", "arm", "model", "seed", "metric", "value"]
with open(D / "results" / "stage2.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, cols); w.writeheader(); w.writerows(rows)

groups = {}
for r in rows:
    groups.setdefault((r["model"], r["arm"], r["metric"]), []).append(r["value"])
with open(D / "results" / "stage2_summary.csv", "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["model", "arm", "metric", "stat", "value"])
    for (m, a, k), v in sorted(groups.items()):
        for s, x in (("median", statistics.median(v)), ("min", min(v)), ("max", max(v)), ("n", len(v))):
            w.writerow([m, a, k, s, x])
print(f"{len(rows)} rows from {len(rows) // 9} runs")

# Stage 1 settling check (prediction 5): batches whose free settle is within 1e-6 of its 6,000-step state by step 5,000.
st = {}
for r in csv.DictReader(open(D / "results" / "kdmg.csv")):
    if r["metric"] == "dist_at_5000":
        c = st.setdefault(r["model"], [0, 0, 0.0]); c[1] += 1; c[0] += float(r["value"]) < 1e-6
        c[2] = max(c[2], float(r["value"]))
with open(D / "results" / "stage1_settle.csv", "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["item", "arm", "model", "metric", "value"])
    for m, (ok, n, worst) in sorted(st.items()):
        w.writerows([["LIEP-KDMG", "settle", m, "n_settled", ok], ["LIEP-KDMG", "settle", m, "n_batches", n],
                     ["LIEP-KDMG", "settle", m, "worst_dist_at_5000", worst]])
