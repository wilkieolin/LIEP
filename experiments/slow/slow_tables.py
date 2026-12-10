#!/usr/bin/env python3
"""LIEP-SLOW: the summary table FINDINGS.src.md reads (rule 7). From results/grid/{acc,cost}.csv and results/grid2/{acc,cost}.csv
(written by slow_score.py and slow_score2.py) it writes results/summary.csv, long format, one row per number:
  item, arm, model (condition), spend (tuned | matched), amp (0.03 | 0.1 | tuned), metric, value
metrics: acc_median, acc_min, acc_max (epoch-8 test accuracy over seeds 1-3); loss (the arm's clean median at the same amplitude
and tuned spend minus its median under the condition); min_amp (0 = 0.03, 1 = 0.1, 2 = tuned: the smallest amplitude within 0.02 of
the arm's tuned-amplitude accuracy in that condition; grid conditions only); node_hours (gradient tile-hours / 12) per grid.
  slow_tables.py"""
import csv, os, statistics as st
HERE = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(HERE, "results")
acc = {}
for g in ("grid", "grid2"):
    for r in csv.DictReader(open(os.path.join(R, g, "acc.csv"))):
        acc.setdefault((r["arm"], r["model"], r.get("spend", "tuned"), r["amp"]), []).append(float(r["value"]))
rows = []
def put(arm, model, spend, amp, metric, value): rows.append(dict(item="LIEP-SLOW", arm=arm, model=model, spend=spend, amp=amp, metric=metric, value=round(value, 4)))
med = {k: st.median(v) for k, v in acc.items() if len(v) == 3}
for (arm, model, spend, amp), v in sorted(acc.items()):
    if len(v) != 3: continue
    put(arm, model, spend, amp, "acc_median", med[(arm, model, spend, amp)]); put(arm, model, spend, amp, "acc_min", min(v)); put(arm, model, spend, amp, "acc_max", max(v))
    if model != "clean": put(arm, model, spend, amp, "loss", med[(arm, "clean", "tuned", amp)] - med[(arm, model, spend, amp)])
AMPS = ("0.03", "0.1", "tuned")
for (arm, model, spend, amp) in list(med):
    if spend == "tuned" and amp == "tuned" and all((arm, model, "tuned", a) in med for a in AMPS):
        ref = med[(arm, model, "tuned", "tuned")]
        put(arm, model, "tuned", "all", "min_amp", next(i for i, a in enumerate(AMPS) if ref - med[(arm, model, "tuned", a)] <= 0.02))
for g in ("grid", "grid2"):
    h = [float(r["value"]) for r in csv.DictReader(open(os.path.join(R, g, "cost.csv"))) if r["metric"] == "gradient_tile_hours"]
    put("all", g, "all", "all", "node_hours", sum(h) / 12); put("all", g, "all", "all", "longest_run_hours", max(h)); put("all", g, "all", "all", "runs", len(h))
with open(os.path.join(R, "summary.csv"), "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print(f"{len(rows)} rows -> results/summary.csv")
