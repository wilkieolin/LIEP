#!/usr/bin/env python3
"""LIEP-EPINIT: collect the runs pulled from flare (Aurora job 9158446) and score predictions 1-9 (README).
  score.py <pulled epinit folder (holds train/ and jobs/)>     (EPINIT_OUT=<dir> redirects the outputs, for tests)
Copies each run's CSV and provenance.toml into results/runs/ and writes, all long format:
  results/acc.csv      test accuracy at epochs 0-3 per run (`model` = cell, `amp` = part f7 / slow / clean / combo)
  results/compare.csv  per cell and arm: new median (draws 1-5), old median (REGEN draws 1-5), difference
  results/cost.csv     gradient tile-hours per run; the job's charged node-hours
  results/scores.csv   predictions 1-9: value and holds/fails
"""
import csv, os, re, shutil, statistics as st, sys
from datetime import datetime

SRC = sys.argv[1]; TRAIN = os.path.join(SRC, "train")
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.environ.get("EPINIT_OUT") or os.path.join(HERE, "results")
RUNS = os.path.join(OUT, "runs"); os.makedirs(RUNS, exist_ok=True)
LL = os.path.dirname(HERE)
REGEN = os.path.join(LL, "regen", "results", "recovery"); KDMG = os.path.join(LL, "kdmg", "results", "recovery")
RDRIFT = os.path.join(LL, "rdrift", "results", "acc.csv")
ITEM = "LIEP-EPINIT"; DRAWS = (1, 2, 3, 4, 5); ARMS = ("lockin", "centred")

F7 = re.compile(r"epinit_f7_(.+)_(lockin|centred)_d(\d)$")
SLOW = re.compile(r"epinit_slow_(.+)_lockin_w0\.005_d(\d)$")
RD = re.compile(r"epinit_rd_(.+)_(clean|combo)_(lockin|centred|static_sq)_s(\d)$")
tags = [re.search(r"NT_TAG=(\S+)", l).group(1) for l in open(os.path.join(HERE, "alcf", "epinit.list")) if not l.startswith("#")]

def short(c):                                    # harness cell names carry ".0"; REGEN's file names do not
    k, v = c.rsplit("_", 1); return f"{k}_{float(v):g}"

f7, slow, rd, extra, cost, missing = {}, {}, {}, {}, [], []
for t in tags:
    f = os.path.join(TRAIN, t + ".csv")
    if not (os.path.exists(os.path.join(TRAIN, t, "DONE")) and os.path.exists(f)): missing.append(t); continue
    acc = {int(r["epoch"]): float(r["value"]) for r in csv.DictReader(open(f)) if r["metric"] == "test_acc"}
    for r in csv.DictReader(open(f)):
        if r["metric"] in ("stuck_drift", "nonfinite_gradients"): extra[(t, r["metric"])] = float(r["value"])
    if m := F7.match(t): c, a, d = m.groups(); f7[(short(c), a, int(d))] = acc; part, arm, cell, seed = "f7", a, short(c), int(d)
    elif m := SLOW.match(t): c, d = m.groups(); slow[(short(c), int(d))] = acc; part, arm, cell, seed = "slow", "lockin_w0.005", short(c), int(d)
    elif m := RD.match(t): c, cd, a, s = m.groups(); rd[(c, cd, a, int(s))] = acc; part, arm, cell, seed = cd, a, c, int(s)
    else: raise SystemExit(f"unparsed tag {t}")
    os.makedirs(os.path.join(RUNS, t), exist_ok=True)
    shutil.copy(f, os.path.join(RUNS, t + ".csv")); shutil.copy(os.path.join(TRAIN, t, "provenance.toml"), os.path.join(RUNS, t, "provenance.toml"))
    secs = [float(r["seconds"]) for r in csv.DictReader(open(os.path.join(TRAIN, t, "steps.csv")))]
    cost.append((t, part, arm, cell, seed, sum(secs) / 3600))
if missing: print(f"{len(missing)} runs not done, e.g. {missing[:3]}")

with open(os.path.join(OUT, "acc.csv"), "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["item", "arm", "model", "seed", "amp", "metric", "value"])
    for (c, a, d), v in sorted(f7.items()):
        for e in sorted(v): w.writerow([ITEM, a, c, d, "f7", f"test_acc_e{e}", v[e]])
    for (c, d), v in sorted(slow.items()):
        for e in sorted(v): w.writerow([ITEM, "lockin_w0.005", c, d, "slow", f"test_acc_e{e}", v[e]])
    for (c, cd, a, s), v in sorted(rd.items()):
        for e in sorted(v): w.writerow([ITEM, a, c, s, cd, f"test_acc_e{e}", v[e]])
    for (t, mname), v in sorted(extra.items()): w.writerow([ITEM, "", t, "", "", mname, v])

# ---- old data: REGEN (Fig 7, draws 1-5), KDMG stage 2 (draws 1-3), RDRIFT (seeds 1-3)
old = {}
for c in {k[0] for k in f7}:
    for d in DRAWS:
        for r in csv.DictReader(open(os.path.join(REGEN, f"{c}_d{d}.csv"))):
            if r["metric"] == "acc_ep": old.setdefault((c, r["arm"]), []).append(float(r["value"]))
old_slow = {}
for c in {k[0] for k in slow}:
    for d in (1, 2, 3):
        for r in csv.DictReader(open(os.path.join(KDMG, f"{c}_d{d}_w0.005.csv"))):
            if r["arm"] == "lockin_w0.005" and r["metric"] == "acc_ep": old_slow.setdefault(c, []).append(float(r["value"]))
old_rd = {}
for r in csv.DictReader(open(RDRIFT)):
    if r["metric"] == "test_acc_e3": old_rd.setdefault((r["model"], r["amp"], r["arm"]), []).append(float(r["value"]))

def m7(c, a, e=3, draws=DRAWS): return st.median([f7[(c, a, d)][e] for d in draws if (c, a, d) in f7])
def ms(c): return st.median([slow[(c, d)][3] for d in (1, 2, 3) if (c, d) in slow])
def mr(c, cd, a): return st.median([rd[(c, cd, a, s)][3] for s in (1, 2, 3) if (c, cd, a, s) in rd])
CELLS = sorted({k[0] for k in f7}, key=lambda c: (c.rsplit("_", 1)[0], float(c.rsplit("_", 1)[1])))

with open(os.path.join(OUT, "compare.csv"), "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["item", "arm", "model", "seed", "metric", "value"])
    for c in CELLS:
        for a in ARMS + ("damaged",):
            new = m7(c, "centred", 0) if a == "damaged" else m7(c, a)
            vals = sorted(f7[(c, "centred", d)][0] for d in DRAWS) if a == "damaged" else sorted(f7[(c, a, d)][3] for d in DRAWS)
            o = st.median(old[(c, a)])
            for k, v in (("new_median", new), ("new_min", vals[0]), ("new_max", vals[-1]), ("old_median", o), ("new_minus_old", new - o)):
                w.writerow([ITEM, a, c, "draws_1-5", k, round(v, 5)])
    for c in sorted(slow_c := {k[0] for k in slow}, key=lambda c: float(c.rsplit("_", 1)[1])):
        vals = sorted(slow[(c, d)][3] for d in (1, 2, 3)); o = st.median(old_slow[c])
        for k, v in (("new_median", ms(c)), ("new_min", vals[0]), ("new_max", vals[-1]), ("old_median", o), ("new_minus_old", ms(c) - o)):
            w.writerow([ITEM, "lockin_w0.005", c, "draws_1-3", k, round(v, 5)])
        cen = st.median([f7[(c, "centred", d)][3] for d in (1, 2, 3)])
        w.writerow([ITEM, "centred", c, "draws_1-3", "new_median", round(cen, 5)])
    for (c, cd, a) in sorted({k[:3] for k in rd}):
        vals = sorted(rd[(c, cd, a, s)][3] for s in (1, 2, 3)); o = st.median(old_rd[(c, cd, a)])
        for k, v in (("new_median", mr(c, cd, a)), ("new_min", vals[0]), ("new_max", vals[-1]), ("old_median", o), ("new_minus_old", mr(c, cd, a) - o)):
            w.writerow([ITEM, a, c, cd, k, round(v, 5)])

# ---- cost: gradient tile-hours from steps.csv; charged node-hours from the job log's start and end
log = open(os.path.join(SRC, "jobs", "9158446", "job.log")).read()
t0 = datetime.fromisoformat(re.search(r"date: (\S+) job", log).group(1)); t1 = datetime.fromisoformat(re.search(r"ended (\S+?):? done", log).group(1))
nodes = int(re.search(r"nodes: (\d+)", log).group(1)); charged = nodes * (t1 - t0).total_seconds() / 3600
with open(os.path.join(OUT, "cost.csv"), "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["item", "arm", "model", "seed", "amp", "metric", "value"])
    for t, p, a, c, s, h in cost: w.writerow([ITEM, a, c, s, p, "gradient_tile_hours", round(h, 4)])
    w.writerow([ITEM, "", "job_9158446", "", "", "charged_node_hours", round(charged, 3)])
    w.writerow([ITEM, "", "job_9158446", "", "", "wall_hours", round((t1 - t0).total_seconds() / 3600, 3)])
    w.writerow([ITEM, "", "all", "", "", "gradient_tile_hours", round(sum(x[5] for x in cost), 3)])
    w.writerow([ITEM, "", "all", "", "", "longest_run_hours", round(max(x[5] for x in cost), 3)])

# ---- wide tables for FINDINGS' table() (derived from the same numbers as compare.csv)
with open(os.path.join(OUT, "fig7_table.csv"), "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["cell", "damaged", "lockin", "lockin_old", "centred", "centred_old", "l_minus_c", "l_minus_c_old"])
    for c in CELLS:
        l, ce, lo, co = m7(c, "lockin"), m7(c, "centred"), st.median(old[(c, "lockin")]), st.median(old[(c, "centred")])
        w.writerow([c, round(m7(c, "centred", 0), 4), round(l, 4), round(lo, 4), round(ce, 4), round(co, 4), round(l - ce, 4), round(lo - co, 4)])
with open(os.path.join(OUT, "panelc_table.csv"), "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["cell", "condition", "lockin", "lockin_old", "centred", "centred_old", "static_sq", "static_sq_old"])
    for c in ("none_0", "gaussian_4.7", "stuck_zero_0.9", "stuck_sat_0.3"):
        for cd in ("clean", "combo"):
            w.writerow([c, cd] + [x for a in ("lockin", "centred", "static_sq") for x in (round(mr(c, cd, a), 4), round(st.median(old_rd[(c, cd, a)]), 4))])

# ---- table
print("== Fig 7 grid, epoch 3, median of draws 1-5; old = REGEN draws 1-5")
print(f"{'cell':<16}{'damaged':>9}{'lockin':>9}{'old':>7}{'centred':>9}{'old':>7}{'l-c':>8}{'old l-c':>9}")
for c in CELLS:
    l, ce = m7(c, "lockin"), m7(c, "centred")
    print(f"{c:<16}{m7(c, 'centred', 0):>9.3f}{l:>9.3f}{st.median(old[(c, 'lockin')]):>7.3f}{ce:>9.3f}{st.median(old[(c, 'centred')]):>7.3f}"
          f"{l - ce:>+8.3f}{st.median(old[(c, 'lockin')]) - st.median(old[(c, 'centred')]):>+9.3f}")
print("\n== panel (c), epoch 3, median of 3 seeds; old = RDRIFT")
for (c, cd) in sorted({k[:2] for k in rd}):
    print(f"{c:<16}{cd:<6}" + "".join(f"{a:>10} {mr(c, cd, a):.3f} ({st.median(old_rd[(c, cd, a)]):.3f})" for a in ("lockin", "centred", "static_sq")))
print()

rows = []
def score(pred, what, value, ok):
    rows.append({"item": ITEM, "arm": what, "model": f"prediction_{pred}", "seed": "median", "metric": "value" if ok is None else ("holds" if ok else "fails"), "value": round(value, 4)})
    print(f"P{str(pred):<5} {what:<64} {value:+.4f}  {'' if ok is None else ('holds' if ok else 'FAILS')}")

start = m7("none_0", "centred", 0)
score(1, "start, undamaged before fine-tuning (0.854-0.860)", start, 0.854 <= start <= 0.860)
ceil = {a: m7("none_0", a) for a in ARMS}
for a in ARMS: score(2, f"ceiling {a} minus start (|.| at most 0.015)", ceil[a] - start, abs(ceil[a] - start) <= 0.015)
MILD = [c for c in CELLS if (lambda k, v: (k == "gaussian" and v <= 2.35) or (k == "lognormal" and v <= 1.0) or (k == "stuck_zero" and v <= 0.7)
        or (k == "stuck_sat" and v <= 0.1))(c.rsplit("_", 1)[0], float(c.rsplit("_", 1)[1]))]
HEAVY = ["stuck_zero_0.9", "stuck_zero_0.95", "stuck_zero_0.99", "stuck_sat_0.3", "stuck_sat_0.5", "stuck_sat_0.7", "stuck_sat_0.9",
         "lognormal_1.5", "lognormal_2", "gaussian_4.7"]
for a in ARMS:
    v = max(ceil[a] - m7(c, a) for c in MILD); score(3, f"mild/moderate ({len(MILD)} cells): largest {a} shortfall from own ceiling (at most 0.02)", v, v <= 0.02)
v = max(abs(m7(c, "lockin") - m7(c, "centred")) for c in MILD); score(3, "mild/moderate: largest |lockin - centred| (at most 0.01)", v, v <= 0.01)
v = max(abs(m7(c, "lockin") - m7(c, "centred")) for c in HEAVY); score(4, f"heavy ({len(HEAVY)} cells): largest |lockin - centred| (at most 0.03)", v, v <= 0.03)
for c, lim in (("gaussian_24", 0.05), ("gaussian_12", 0.02)):
    v = m7(c, "centred") - m7(c, "lockin"); score(5, f"{c}: centred minus lockin (at least {lim})", v, v >= lim)
for c in ("gaussian_7", "gaussian_12", "gaussian_24"):
    v = ms(c) - st.median([f7[(c, "centred", d)][3] for d in (1, 2, 3)]); score(6, f"{c}: lockin w0.005 minus centred, draws 1-3 (|.| at most 0.03)", v, abs(v) <= 0.03)
for a in ARMS:
    v = st.median([abs(m7(c, a) - st.median(old[(c, a)])) for c in CELLS]); score(7, f"{a}: median over 32 cells of |new - old| (at most 0.02)", v, v <= 0.02)
RDC = sorted({k[0] for k in rd}); RDAM = [c for c in RDC if not c.startswith("none")]
v = min(mr(c, "combo", "lockin") for c in RDAM); score(8, "combo: lowest lockin over damaged cells (at least 0.65)", v, v >= 0.65)
v = mr("none_0", "combo", "lockin"); score(8, "combo: lockin undamaged (at least 0.83)", v, v >= 0.83)
v = max(mr(c, "combo", "centred") for c in RDC); score(8, "combo: highest centred over cells (at most 0.25)", v, v <= 0.25)
sq = [mr(c, "combo", "static_sq") for c in ("stuck_zero_0.9", "stuck_sat_0.3", "gaussian_4.7")]
score(8, "combo: square wave stuck_zero > stuck_sat > gaussian (smallest step)", min(sq[0] - sq[1], sq[1] - sq[2]), sq[0] > sq[1] > sq[2])
v = max(max(mr(c, "clean", a) for a in ("lockin", "centred", "static_sq")) - min(mr(c, "clean", a) for a in ("lockin", "centred", "static_sq")) for c in RDC)
score(8, "clean: largest spread of the three arms in a cell (at most 0.02)", v, v <= 0.02)
sd = [v for (t, mname), v in extra.items() if mname == "stuck_drift"]
score("check", f"largest stuck_drift over {len(sd)} masked runs (must be 0)", max(sd), max(sd) == 0)
nf = [v for (t, mname), v in extra.items() if mname == "nonfinite_gradients"]
score("check", f"largest nonfinite_gradients over {len(nf)} runs", max(nf), None)
score(9, "charged node-hours (at most 30)", charged, charged <= 30)
score("cost", "gradient node-hours (12 tiles per node)", sum(x[5] for x in cost) / 12, None)
score("cost", "longest run hours", max(x[5] for x in cost), None)

with open(os.path.join(OUT, "scores.csv"), "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=["item", "arm", "model", "seed", "metric", "value"]); w.writeheader(); w.writerows(rows)
