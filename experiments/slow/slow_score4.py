#!/usr/bin/env python3
"""LIEP-SLOW follow-up 4, the drift side at equal settings (README 'Follow-up 4'): collect the runs pulled from flare's grid4 and
score predictions 25-28. Conditions fdrift_0.3, gdrift_1e-1 and clean; every arm at one common (lr, amplitude) pair: setC =
centred's tuned pair, setL = lock-in's; each arm at its own tuned spend. Medians over seeds 1-3 of the epoch-8 test accuracy.
  slow_score4.py <pulled grid4/train folder>      (SLOW4_OUT=<dir> redirects the outputs, for tests)
Copies each run's CSV and provenance.toml into results/grid4/runs/, writes results/grid4/acc.csv (long format; test accuracy at
every logged epoch; the `amp` column carries the pair name), cost.csv and scores.csv, prints the table and the verdicts. The
first grid's own-tuned-pair cells (spend tuned, amp tuned) are read from results/grid/acc.csv as the reference row."""
import csv, os, re, shutil, sys

SRC = sys.argv[1]
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.environ.get("SLOW4_OUT") or os.path.join(HERE, "results", "grid4"); RUNS = os.path.join(OUT, "runs")
os.makedirs(RUNS, exist_ok=True)
ARMS = ("lockin", "static_sq", "static_sq_ac", "centred"); PAIRS = ("setC", "setL"); CONDS = ("fdrift_0.3", "gdrift_1e-1", "clean")
TAG = re.compile(r"slow4_(fdrift_0\.3|gdrift_1e-1|clean)_(setC|setL)_(lockin|static_sq_ac|static_sq|centred)_s(\d)$")
tags = [re.search(r"NT_TAG=(\S+)", l).group(1) for l in open(os.path.join(HERE, "alcf", "slow4.list")) if not l.startswith("#")]

acc, cost, missing = {}, [], []          # acc[(cond, pair, arm, seed)] = {epoch: test acc}
for r in csv.DictReader(open(os.path.join(HERE, "results", "grid", "acc.csv"))):       # first grid: own tuned pair
    if r["model"] in CONDS and r["spend"] == "tuned" and r["amp"] == "tuned" and r["metric"] == "test_acc_e8":
        acc.setdefault((r["model"], "tuned", r["arm"], int(r["seed"])), {})[8] = float(r["value"])
for t in tags:
    f = os.path.join(SRC, t + ".csv")
    if not os.path.exists(os.path.join(SRC, t, "DONE")) or not os.path.exists(f): missing.append(t); continue
    cond, pair, arm, seed = TAG.match(t).groups()
    for r in csv.DictReader(open(f)):
        if r["metric"] == "test_acc": acc.setdefault((cond, pair, arm, int(seed)), {})[int(r["epoch"])] = float(r["value"])
    os.makedirs(os.path.join(RUNS, t), exist_ok=True)
    shutil.copy(f, os.path.join(RUNS, t + ".csv")); shutil.copy(os.path.join(SRC, t, "provenance.toml"), os.path.join(RUNS, t, "provenance.toml"))
    secs = [float(r["seconds"]) for r in csv.DictReader(open(os.path.join(SRC, t, "steps.csv")))]
    cost.append((t, cond, pair, arm, int(seed), sum(secs) / 3600, len(secs)))
if missing: print(f"{len(missing)} runs not done, e.g. {missing[:3]}")

with open(os.path.join(OUT, "acc.csv"), "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["item", "arm", "model", "seed", "amp", "metric", "value"])
    for (c, p, a, s), d in sorted(acc.items()):
        if p == "tuned": continue
        for e in sorted(d): w.writerow(["LIEP-SLOW", a, c, s, p, f"test_acc_e{e}", d[e]])
with open(os.path.join(OUT, "cost.csv"), "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["item", "arm", "model", "seed", "amp", "metric", "value"])
    for t, c, p, a, s, h, n in cost:
        w.writerow(["LIEP-SLOW", a, c, s, p, "gradient_tile_hours", round(h, 4)]); w.writerow(["LIEP-SLOW", a, c, s, p, "gradients", n])

def seeds(c, p, a, e=8): return sorted(acc[k][e] for k in ((c, p, a, s) for s in (1, 2, 3)) if k in acc and e in acc[k])
def med(c, p, a, e=8):
    v = seeds(c, p, a, e); return v[1] if len(v) == 3 else float("nan")

for c in CONDS:
    print(f"== {c}  (median of 3 [min-max], epoch 8)")
    print(f"{'pair':<7}" + "".join(f"{a:>26}" for a in ARMS))
    for p in ("tuned",) + PAIRS:
        s = f"{p:<7}"
        for a in ARMS:
            v = seeds(c, p, a); s += f"{v[1]:>12.4f} [{v[0]:.3f}-{v[2]:.3f}]" if len(v) == 3 else f"{'—':>26}"
        print(s)
print()

rows = []
def score(pred, what, value, ok):
    rows.append({"item": "LIEP-SLOW", "arm": what, "model": f"prediction_{pred}", "seed": "median_3", "metric": "value" if ok is None else ("holds" if ok else "fails"), "value": round(value, 4)})
    print(f"P{pred:<3} {what:<58} {value:+.4f}  {'' if ok is None else ('holds' if ok else 'FAILS')}")

# 25: fdrift_0.3: lock-in >= 0.75 at both settings; static_sq, static_sq+AC, centred <= 0.20 at both
for p in PAIRS:
    score(25, f"{p} fdrift lockin (at least 0.75)", med("fdrift_0.3", p, "lockin"), med("fdrift_0.3", p, "lockin") >= 0.75)
    for a in ("static_sq", "static_sq_ac", "centred"):
        m = med("fdrift_0.3", p, a); score(25, f"{p} fdrift {a} (at most 0.20)", m, m <= 0.20)
# 26: gdrift_1e-1: lock-in >= 0.75 and static_sq+AC >= 0.75 at both; centred <= 0.40 at both; static_sq 0.40-0.75 at setC
for p in PAIRS:
    for a in ("lockin", "static_sq_ac"):
        m = med("gdrift_1e-1", p, a); score(26, f"{p} gdrift {a} (at least 0.75)", m, m >= 0.75)
    m = med("gdrift_1e-1", p, "centred"); score(26, f"{p} gdrift centred (at most 0.40)", m, m <= 0.40)
m = med("gdrift_1e-1", "setC", "static_sq"); score(26, "setC gdrift static_sq (0.40-0.75)", m, 0.40 <= m <= 0.75)
score(26, "setL gdrift static_sq", med("gdrift_1e-1", "setL", "static_sq"), None)
# 27: clean: every arm >= 0.82 at setC; at setL every arm >= 0.80 except centred (0.75-0.85 allowed)
for a in ARMS:
    m = med("clean", "setC", a); score(27, f"setC clean {a} (at least 0.82)", m, m >= 0.82)
for a in ARMS:
    m = med("clean", "setL", a)
    if a == "centred": score(27, "setL clean centred (at least 0.75)", m, m >= 0.75)
    else: score(27, f"setL clean {a} (at least 0.80)", m, m >= 0.80)
# 28: lock-in under fdrift_0.3 at setC within 0.03 of its tuned-grid value
d = med("fdrift_0.3", "setC", "lockin") - med("fdrift_0.3", "tuned", "lockin"); score(28, "setC fdrift lockin minus tuned grid", d, abs(d) <= 0.03)
# cost (no prediction beyond the README's 2.8 node-hours estimate)
h = [x[5] for x in cost]; score("cost", "node_hours (estimate 2.8)", sum(h) / 12, None); score("cost", "longest run hours", max(h), None)

with open(os.path.join(OUT, "scores.csv"), "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print(f"{sum(1 for k in acc if k[1] != 'tuned')} runs scored; {sum(r['metric'] == 'holds' for r in rows)} hold, {sum(r['metric'] == 'fails' for r in rows)} fail")
