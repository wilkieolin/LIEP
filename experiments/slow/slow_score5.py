#!/usr/bin/env python3
"""LIEP-SLOW follow-up 5, flicker plus drift (README 'Follow-up 5'): collect the runs pulled from flare's grid5 and score
predictions 29-32. One condition, fdrift_0.3+fpink_0.01+ftau_8+fn_5+fcarry, every arm at setC (centred's tuned lr and
amplitude), each arm's tuned spend, seeds 1-3; medians of the epoch-8 test accuracy.
  slow_score5.py <pulled grid5/train folder>      (SLOW5_OUT=<dir> redirects the outputs, for tests)
Copies each run's CSV and provenance.toml into results/grid5/runs/, writes results/grid5/acc.csv (long format; test accuracy
at every logged epoch; `model` = combo, `amp` = setC), cost.csv and scores.csv, prints the table with the single-impairment
references at setC (follow-up 3: flicker, results/grid3; follow-up 4: ramp and clean, results/grid4) and the verdicts."""
import csv, os, re, shutil, sys

SRC = sys.argv[1]
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.environ.get("SLOW5_OUT") or os.path.join(HERE, "results", "grid5"); RUNS = os.path.join(OUT, "runs")
os.makedirs(RUNS, exist_ok=True)
ARMS = ("lockin", "static_sq", "static_sq_ac", "centred")
TAG = re.compile(r"slow5_fpinkc_fdrift_setC_(lockin|static_sq_ac|static_sq|centred)_s(\d)$")
tags = [re.search(r"NT_TAG=(\S+)", l).group(1) for l in open(os.path.join(HERE, "alcf", "slow5.list")) if not l.startswith("#")]

acc, cost, missing = {}, [], []          # acc[(cond, arm, seed)] = {epoch: test acc}
for g, cond in (("grid3", "fpinkc_0.01_b8"), ("grid4", "fdrift_0.3"), ("grid4", "clean")):      # single-impairment references at setC
    for r in csv.DictReader(open(os.path.join(HERE, "results", g, "acc.csv"))):
        if r["model"] == cond and r["amp"] == "setC" and r["metric"] == "test_acc_e8":
            acc.setdefault((cond, r["arm"], int(r["seed"])), {})[8] = float(r["value"])
for t in tags:
    f = os.path.join(SRC, t + ".csv")
    if not os.path.exists(os.path.join(SRC, t, "DONE")) or not os.path.exists(f): missing.append(t); continue
    arm, seed = TAG.match(t).groups()
    for r in csv.DictReader(open(f)):
        if r["metric"] == "test_acc": acc.setdefault(("combo", arm, int(seed)), {})[int(r["epoch"])] = float(r["value"])
    os.makedirs(os.path.join(RUNS, t), exist_ok=True)
    shutil.copy(f, os.path.join(RUNS, t + ".csv")); shutil.copy(os.path.join(SRC, t, "provenance.toml"), os.path.join(RUNS, t, "provenance.toml"))
    secs = [float(r["seconds"]) for r in csv.DictReader(open(os.path.join(SRC, t, "steps.csv")))]
    cost.append((t, arm, int(seed), sum(secs) / 3600, len(secs)))
if missing: print(f"{len(missing)} runs not done, e.g. {missing[:3]}")

with open(os.path.join(OUT, "acc.csv"), "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["item", "arm", "model", "seed", "amp", "metric", "value"])
    for (c, a, s), d in sorted(acc.items()):
        if c != "combo": continue
        for e in sorted(d): w.writerow(["LIEP-SLOW", a, c, s, "setC", f"test_acc_e{e}", d[e]])
with open(os.path.join(OUT, "cost.csv"), "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["item", "arm", "model", "seed", "amp", "metric", "value"])
    for t, a, s, h, n in cost:
        w.writerow(["LIEP-SLOW", a, "combo", s, "setC", "gradient_tile_hours", round(h, 4)]); w.writerow(["LIEP-SLOW", a, "combo", s, "setC", "gradients", n])

def seeds(c, a, e=8): return sorted(acc[k][e] for k in ((c, a, s) for s in (1, 2, 3)) if k in acc and e in acc[k])
def med(c, a):
    v = seeds(c, a); return v[1] if len(v) == 3 else float("nan")

print("== setC, epoch 8, median of 3 [min-max]")
print(f"{'condition':<16}" + "".join(f"{a:>24}" for a in ARMS))
for c, name in (("clean", "clean"), ("fpinkc_0.01_b8", "flicker"), ("fdrift_0.3", "ramp"), ("combo", "flicker + ramp")):
    s = f"{name:<16}"
    for a in ARMS:
        v = seeds(c, a); s += f"{v[1]:>10.4f} [{v[0]:.3f}-{v[2]:.3f}]" if len(v) == 3 else f"{'—':>24}"
    print(s)
print()

rows = []
def score(pred, what, value, ok):
    rows.append({"item": "LIEP-SLOW", "arm": what, "model": f"prediction_{pred}", "seed": "median_3", "metric": "value" if ok is None else ("holds" if ok else "fails"), "value": round(value, 4)})
    print(f"P{pred:<5} {what:<52} {value:+.4f}  {'' if ok is None else ('holds' if ok else 'FAILS')}")

m = med("combo", "lockin"); score(29, "lockin (at least 0.80)", m, m >= 0.80)
for a in ("centred", "static_sq"):
    m = med("combo", a); score(30, f"{a} (at most 0.20)", m, m <= 0.20)
m = med("combo", "static_sq_ac"); score(31, "static_sq_ac (0.60-0.84)", m, 0.60 <= m <= 0.84)
d = med("combo", "lockin") - max(med("combo", "centred"), med("combo", "static_sq")); score(32, "lockin minus best of centred/static_sq (at least 0.50)", d, d >= 0.50)
for a in ARMS:      # what the combination costs over the worse single impairment (no prediction)
    score("extra", f"{a}: combo minus min(flicker, ramp)", med("combo", a) - min(med("fpinkc_0.01_b8", a), med("fdrift_0.3", a)), None)
h = [x[3] for x in cost]
if h: score("cost", "node_hours (estimate 1.0)", sum(h) / 12, None); score("cost", "longest run hours", max(h), None)

with open(os.path.join(OUT, "scores.csv"), "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print(f"{sum(1 for k in acc if k[0] == 'combo')} runs scored; {sum(r['metric'] == 'holds' for r in rows)} hold, {sum(r['metric'] == 'fails' for r in rows)} fail")
