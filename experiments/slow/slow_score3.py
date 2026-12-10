#!/usr/bin/env python3
"""LIEP-SLOW follow-up on the learning-rate/amplitude confound (README 'Follow-up: the learning-rate/amplitude confound'): collect
the runs pulled from flare's grid3 and score predictions 21-24. One condition (fpinkc_0.01_b8, the CMOS band at RMS 0.01), every arm
at one common (lr, amplitude) pair: setC = centred's tuned pair, setL = lock-in's. Medians over seeds 1-3 of the epoch-8 test accuracy.
  slow_score3.py <pulled grid3/train folder>      (SLOW3_OUT=<dir> redirects the outputs, for tests)
Copies each run's CSV and provenance.toml into results/grid3/runs/, writes results/grid3/acc.csv (long format; test accuracy at
epochs 1, 4, 8; the `amp` column carries the pair name), cost.csv and scores.csv, prints the table and the verdicts. The grid2
reference (each arm at its own tuned pair, same condition) is read from results/grid2/acc.csv."""
import csv, os, re, shutil, statistics as st, sys

SRC = sys.argv[1]
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.environ.get("SLOW3_OUT") or os.path.join(HERE, "results", "grid3"); RUNS = os.path.join(OUT, "runs")
os.makedirs(RUNS, exist_ok=True)
ARMS = ("lockin", "static_sq", "static_sq_ac", "centred"); PAIRS = ("setC", "setL"); COND = "fpinkc_0.01_b8"
TAG = re.compile(r"slow3_fpinkc_0\.01_b8_(setC|setL)_(lockin|static_sq_ac|static_sq|centred)_s(\d)$")
tags = [re.search(r"NT_TAG=(\S+)", l).group(1) for l in open(os.path.join(HERE, "alcf", "slow3.list")) if not l.startswith("#")]

acc, cost, missing = {}, [], []          # acc[(pair, arm, seed)] = {epoch: test acc}
for r in csv.DictReader(open(os.path.join(HERE, "results", "grid2", "acc.csv"))):      # grid2 reference: own tuned pair
    if r["model"] == COND and r["amp"] == "tuned": acc.setdefault(("tuned", r["arm"], int(r["seed"])), {})[8] = float(r["value"])
for t in tags:
    f = os.path.join(SRC, t + ".csv")
    if not os.path.exists(os.path.join(SRC, t, "DONE")) or not os.path.exists(f): missing.append(t); continue
    pair, arm, seed = TAG.match(t).groups()
    for r in csv.DictReader(open(f)):
        if r["metric"] == "test_acc": acc.setdefault((pair, arm, int(seed)), {})[int(r["epoch"])] = float(r["value"])
    os.makedirs(os.path.join(RUNS, t), exist_ok=True)
    shutil.copy(f, os.path.join(RUNS, t + ".csv")); shutil.copy(os.path.join(SRC, t, "provenance.toml"), os.path.join(RUNS, t, "provenance.toml"))
    secs = [float(r["seconds"]) for r in csv.DictReader(open(os.path.join(SRC, t, "steps.csv")))]
    cost.append((t, pair, arm, int(seed), sum(secs) / 3600, len(secs)))
if missing: print(f"{len(missing)} runs not done, e.g. {missing[:3]}")

with open(os.path.join(OUT, "acc.csv"), "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["item", "arm", "model", "seed", "amp", "metric", "value"])
    for (p, a, s), d in sorted(acc.items()):
        if p == "tuned": continue
        for e in sorted(d): w.writerow(["LIEP-SLOW", a, COND, s, p, f"test_acc_e{e}", d[e]])
with open(os.path.join(OUT, "cost.csv"), "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["item", "arm", "model", "seed", "amp", "metric", "value"])
    for t, p, a, s, h, n in cost: w.writerow(["LIEP-SLOW", a, COND, s, p, "gradient_tile_hours", round(h, 4)]); w.writerow(["LIEP-SLOW", a, COND, s, p, "gradients", n])

def seeds(pair, arm, e=8): return sorted(acc[k][e] for k in ((pair, arm, s) for s in (1, 2, 3)) if k in acc and e in acc[k])
def med(pair, arm, e=8):
    v = seeds(pair, arm, e); return v[1] if len(v) == 3 else None

print(f"{'pair':<7}" + "".join(f"{a:>26}" for a in ARMS) + "   (median of 3 [min-max], epoch 8)")
for p in ("tuned",) + PAIRS:
    s = f"{p:<7}"
    for a in ARMS:
        v = seeds(p, a); s += f"{v[1]:>12.4f} [{v[0]:.3f}-{v[2]:.3f}]" if len(v) == 3 else f"{'—':>26}"
    print(s)
print("epochs 1/4/8:")
for p in PAIRS:
    print(f"{p:<7}" + "".join(f"{str([med(p, a, e) for e in (1, 4, 8)]):>26}" for a in ARMS))
print()

rows = []
def score(pred, what, value, ok):
    rows.append({"item": "LIEP-SLOW", "arm": what, "model": f"prediction_{pred}", "seed": "median_3", "metric": "value" if ok is None else ("holds" if ok else "fails"), "value": round(value, 4)})
    print(f"P{pred:<3} {what:<56} {value:+.4f}  {'' if ok is None else ('holds' if ok else 'FAILS')}")

# 21: centred's edge is a hyper-parameter effect: at setC the static arms come within 0.03 of centred (all >= 0.80);
#     at setL centred comes within 0.03 of static_sq; the two static arms within 0.03 of each other at both settings
for a in ("static_sq", "static_sq_ac"):
    d = med("setC", "centred") - med("setC", a); score(21, f"setC centred minus {a}", d, abs(d) <= 0.03)
for a in ("static_sq", "static_sq_ac", "centred"):
    m = med("setC", a); score(21, f"setC {a} acc (at least 0.80)", m, m >= 0.80)
d = med("setL", "static_sq") - med("setL", "centred"); score(21, "setL static_sq minus centred", d, abs(d) <= 0.03)
for p in PAIRS:
    d = med(p, "static_sq") - med(p, "static_sq_ac"); score(21, f"{p} static_sq minus static_sq_ac", d, abs(d) <= 0.03)
# 22: lock-in's last place is an estimator property: at least 0.10 below every other arm at both settings; >= 0.45 at setC; <= 0.35 at setL
for p in PAIRS:
    g = min(med(p, a) for a in ARMS if a != "lockin") - med(p, "lockin"); score(22, f"{p} nearest arm minus lockin (at least 0.10)", g, g >= 0.10)
score(22, "setC lockin acc (at least 0.45)", med("setC", "lockin"), med("setC", "lockin") >= 0.45)
score(22, "setL lockin acc (at most 0.35)", med("setL", "lockin"), med("setL", "lockin") <= 0.35)
score(22, "setC lockin minus tuned (grid2 0.23)", med("setC", "lockin") - med("tuned", "lockin"), None)
# 23: setL costs centred at least 0.04 against setC; static_sq at setL within 0.03 of its grid2 tuned cell
d = med("setC", "centred") - med("setL", "centred"); score(23, "centred setC minus setL (at least 0.04)", d, d >= 0.04)
d = med("setL", "static_sq") - med("tuned", "static_sq"); score(23, "static_sq setL minus grid2 tuned", d, abs(d) <= 0.03)
score(23, "centred setC minus grid2 tuned (same pair)", med("setC", "centred") - med("tuned", "centred"), None)
# 24: gradient time within 25 % of 2.2 node-hours; longest run reported (the 4 h walltime is checked from the job log)
h = [x[4] for x in cost]; nh = sum(h) / 12
score(24, "node_hours (2.2 within 25 %)", nh, 1.65 <= nh <= 2.75); score(24, "longest run hours", max(h), None)

with open(os.path.join(OUT, "scores.csv"), "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print(f"{sum(1 for k in acc if k[0] != 'tuned')} runs scored; {sum(r['metric'] == 'holds' for r in rows)} hold, {sum(r['metric'] == 'fails' for r in rows)} fail")
