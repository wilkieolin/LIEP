#!/usr/bin/env python3
"""LIEP-RDRIFT: collect the runs pulled from flare (Aurora job 9154822) and score predictions 1-7 (README).
  score.py <pulled rdrift/train folder>        (RDRIFT_OUT=<dir> redirects the outputs, for tests)
Copies each run's CSV and provenance.toml into results/runs/, writes results/acc.csv (long format; test accuracy at epochs
0-3; `model` = cell, `amp` = condition), cost.csv and scores.csv, and prints the epoch-3 table beside REGEN's draws 1-3."""
import csv, os, re, shutil, statistics as st, sys

SRC = sys.argv[1]
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.environ.get("RDRIFT_OUT") or os.path.join(HERE, "results"); RUNS = os.path.join(OUT, "runs")
REGEN = os.path.join(os.path.dirname(HERE), "regen", "results", "recovery")
os.makedirs(RUNS, exist_ok=True)
CELLS = ("none_0", "gaussian_4.7", "stuck_zero_0.9", "stuck_sat_0.3"); DAMAGED = CELLS[1:]
ARMS = ("lockin", "centred", "static_sq"); CONDS = ("clean", "combo")
TAG = re.compile(r"rdrift_(.+)_(clean|combo)_(lockin|centred|static_sq)_s(\d)$")
tags = [re.search(r"NT_TAG=(\S+)", l).group(1) for l in open(os.path.join(HERE, "alcf", "rdrift.list")) if not l.startswith("#")]

acc, extra, cost, missing = {}, {}, [], []      # acc[(cell, cond, arm, seed)] = {epoch: test acc}
for t in tags:
    f = os.path.join(SRC, t + ".csv")
    if not os.path.exists(os.path.join(SRC, t, "DONE")) or not os.path.exists(f): missing.append(t); continue
    cell, cond, arm, seed = TAG.match(t).groups(); k = (cell, cond, arm, int(seed))
    for r in csv.DictReader(open(f)):
        if r["metric"] == "test_acc": acc.setdefault(k, {})[int(r["epoch"])] = float(r["value"])
        elif r["metric"] in ("stuck_drift", "nonfinite_gradients"): extra[(k, r["metric"])] = float(r["value"])
    os.makedirs(os.path.join(RUNS, t), exist_ok=True)
    shutil.copy(f, os.path.join(RUNS, t + ".csv")); shutil.copy(os.path.join(SRC, t, "provenance.toml"), os.path.join(RUNS, t, "provenance.toml"))
    secs = [float(r["seconds"]) for r in csv.DictReader(open(os.path.join(SRC, t, "steps.csv")))]
    cost.append((t, arm, cell, cond, int(seed), sum(secs) / 3600, len(secs)))
if missing: print(f"{len(missing)} runs not done, e.g. {missing[:3]}")

with open(os.path.join(OUT, "acc.csv"), "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["item", "arm", "model", "seed", "amp", "metric", "value"])
    for (c, cd, a, s), d in sorted(acc.items()):
        for e in sorted(d): w.writerow(["LIEP-RDRIFT", a, c, s, cd, f"test_acc_e{e}", d[e]])
    for ((c, cd, a, s), m), v in sorted(extra.items()): w.writerow(["LIEP-RDRIFT", a, c, s, cd, m, v])
with open(os.path.join(OUT, "cost.csv"), "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["item", "arm", "model", "seed", "amp", "metric", "value"])
    for t, a, c, cd, s, h, n in cost:
        w.writerow(["LIEP-RDRIFT", a, c, s, cd, "gradient_tile_hours", round(h, 4)]); w.writerow(["LIEP-RDRIFT", a, c, s, cd, "gradients", n])

regen = {}                                       # REGEN draws 1-3, Fig 7 recipe
for c in CELLS:
    for d in (1, 2, 3):
        for r in csv.DictReader(open(os.path.join(REGEN, f"{c}_d{d}.csv"))):
            if r["metric"] == "acc_ep": regen.setdefault((c, r["arm"]), []).append(float(r["value"]))
def seeds(c, cd, a, e=3): return sorted(acc[k][e] for k in ((c, cd, a, s) for s in (1, 2, 3)) if k in acc and e in acc[k])
def med(c, cd, a, e=3):
    v = seeds(c, cd, a, e); return v[1] if len(v) == 3 else float("nan")

print("== epoch 3, median of 3 [min-max]; REGEN (Fig 7 recipe, draws 1-3) damaged / lockin / centred")
for c in CELLS:
    for cd in CONDS:
        s = f"{c:<15}{cd:<6}"
        for a in ARMS:
            v = seeds(c, cd, a); s += f"{v[1]:>9.3f} [{v[0]:.3f}-{v[2]:.3f}]" if len(v) == 3 else f"{'—':>23}"
        if cd == "clean": s += "   REGEN " + " / ".join(f"{st.median(regen[(c, a)]):.3f}" for a in ("damaged", "lockin", "centred"))
        print(s)
print()

rows = []
def score(pred, what, value, ok):
    rows.append({"item": "LIEP-RDRIFT", "arm": what, "model": f"prediction_{pred}", "seed": "median_3", "metric": "value" if ok is None else ("holds" if ok else "fails"), "value": round(value, 4)})
    print(f"P{pred:<5} {what:<58} {value:+.4f}  {'' if ok is None else ('holds' if ok else 'FAILS')}")

for c in CELLS:
    for a in ("lockin", "centred"):
        d = med(c, "clean", a) - st.median(regen[(c, a)]); score(1, f"{c} {a} clean minus REGEN (|.| at most 0.03)", d, abs(d) <= 0.03)
    d = med(c, "clean", "static_sq") - med(c, "clean", "lockin"); score(1, f"{c} static_sq minus lockin, clean (|.| at most 0.03)", d, abs(d) <= 0.03)
for c in DAMAGED:
    d = med(c, "combo", "lockin") - med(c, "clean", "lockin"); score(2, f"{c} lockin combo minus clean (at least -0.03)", d, d >= -0.03)
    for a in ("centred", "static_sq"):
        m = med(c, "combo", a); score(3, f"{c} {a} combo (at most 0.30)", m, m <= 0.30)
    d = med(c, "combo", "lockin") - max(med(c, "combo", "centred"), med(c, "combo", "static_sq")); score(5, f"{c} lockin minus best other, combo (at least 0.40)", d, d >= 0.40)
for a in ("centred", "static_sq"):
    m = med("none_0", "combo", a); score(4, f"none_0 {a} combo (at most 0.50)", m, m <= 0.50)
m = med("none_0", "combo", "lockin"); score(4, "none_0 lockin combo (at least 0.83)", m, m >= 0.83)
sd = [v for (k, mname), v in extra.items() if mname == "stuck_drift"]
if sd: score(6, f"largest stuck_drift over {len(sd)} masked runs (must be 0)", max(sd), max(sd) == 0)
h = [x[5] for x in cost]
if h: score(7, "node_hours (2.5-4.5)", sum(h) / 12, 2.5 <= sum(h) / 12 <= 4.5); score("cost", "longest run hours", max(h), None)
nf = [v for (k, mname), v in extra.items() if mname == "nonfinite_gradients"]
if nf: score("extra", "nonfinite gradients, all runs", sum(nf), None)

with open(os.path.join(OUT, "scores.csv"), "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print(f"{len(acc)} runs scored; {sum(r['metric'] == 'holds' for r in rows)} hold, {sum(r['metric'] == 'fails' for r in rows)} fail")
