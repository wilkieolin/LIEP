#!/usr/bin/env python3
"""LIEP-SLOW grid: collect the runs pulled from flare and score the predictions (README 'Predictions (before running)' and
'Restated design and predictions'). Medians over seeds 1-3 of the epoch-8 test accuracy; cost from each run's steps.csv.
  slow_score.py <pulled train/ folder>
Copies each run's CSV and provenance.toml into results/grid/runs/, writes results/grid/acc.csv (long format), cost.csv and
scores.csv, prints the accuracy table and the verdicts.
Terms: "loss" is an arm's clean accuracy at the same amplitude and spend minus its accuracy under the condition. "Minimum usable
amplitude" is the smallest of {0.03, 0.1, tuned} whose accuracy is within 0.02 of the arm's tuned-amplitude accuracy in that condition."""
import csv, os, re, shutil, statistics as st, sys

SRC = sys.argv[1]
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "results", "grid"); RUNS = os.path.join(OUT, "runs")
os.makedirs(RUNS, exist_ok=True)
ARMS = ("lockin", "static_sq", "static_sq_ac", "centred")
AMPS = ("0.03", "0.1", "tuned")
CONDS = ["clean", "wdrift_1e-2", "wdrift_1e-3", "gdrift_1e-1", "pink_1e-3", "fdrift_0.03", "fdrift_0.3", "fdrift_1", "fpink_0.03", "fpink_0.3", "fpink_1"]
TAG = re.compile(r"slow_(tuned|matched)_(.+)_(lockin|static_sq_ac|static_sq|centred)_a(tuned|0\.03|0\.1)_s(\d)$")
tags = [re.search(r"NT_TAG=(\S+)", l).group(1) for l in open(os.path.join(HERE, "alcf", "slow.list")) if not l.startswith("#")]

acc, cost, missing = {}, [], []
for t in tags:
    f = os.path.join(SRC, t + ".csv")
    if not os.path.exists(os.path.join(SRC, t, "DONE")) or not os.path.exists(f): missing.append(t); continue
    spend, cond, arm, amp, seed = TAG.match(t).groups()
    for r in csv.DictReader(open(f)):
        if r["metric"] == "test_acc" and r["epoch"] == "8": acc[(spend, cond, arm, amp, int(seed))] = float(r["value"])
    os.makedirs(os.path.join(RUNS, t), exist_ok=True)
    shutil.copy(f, os.path.join(RUNS, t + ".csv")); shutil.copy(os.path.join(SRC, t, "provenance.toml"), os.path.join(RUNS, t, "provenance.toml"))
    secs = [float(r["seconds"]) for r in csv.DictReader(open(os.path.join(SRC, t, "steps.csv")))]
    cost.append((t, spend, cond, arm, amp, int(seed), sum(secs) / 3600, len(secs)))
if missing: print(f"{len(missing)} runs not done, e.g. {missing[:3]}")

with open(os.path.join(OUT, "acc.csv"), "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["item", "arm", "model", "seed", "spend", "amp", "metric", "value"])
    for (sp, c, a, amp, s), v in sorted(acc.items()): w.writerow(["LIEP-SLOW", a, c, s, sp, amp, "test_acc_e8", v])
with open(os.path.join(OUT, "cost.csv"), "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["item", "arm", "model", "seed", "spend", "amp", "metric", "value"])
    for t, sp, c, a, amp, s, h, n in cost: w.writerow(["LIEP-SLOW", a, c, s, sp, amp, "gradient_tile_hours", round(h, 4)]); w.writerow(["LIEP-SLOW", a, c, s, sp, amp, "gradients", n])

def med(cond, arm, amp="tuned", spend="tuned"):
    v = [acc[k] for k in ((spend, cond, arm, amp, s) for s in (1, 2, 3)) if k in acc]
    return st.median(v) if len(v) == 3 else None
def loss(cond, arm, amp="tuned", spend="tuned"):            # clean at the same amplitude and spend; matched clean wasn't run, so tuned clean
    return med("clean", arm, amp) - med(cond, arm, amp, spend)
def min_amp(cond, arm):                                      # index into AMPS, so ordinal: 0 = 0.03, 1 = 0.1, 2 = tuned
    ref = med(cond, arm, "tuned")
    return next(i for i, a in enumerate(AMPS) if ref - med(cond, arm, a) <= 0.02)

print(f"{'condition':<13}{'amp':<7}" + "".join(f"{a:>26}" for a in ARMS))
for c in CONDS:
    for amp in AMPS:
        s = f"{c:<13}{amp:<7}"
        for a in ARMS:
            v = sorted(acc[k] for k in (("tuned", c, a, amp, i) for i in (1, 2, 3)) if k in acc)
            s += f"{v[1]:>12.4f} [{v[0]:.3f}-{v[2]:.3f}]" if len(v) == 3 else f"{'—':>26}"
        print(s)
    if any(("matched", c, a, "0.1", 1) in acc for a in ARMS):
        s = f"{c:<13}{'match':<7}"
        for a in ARMS:
            v = sorted(acc[k] for k in (("matched", c, a, "0.1", i) for i in (1, 2, 3)) if k in acc)
            s += f"{v[1]:>12.4f} [{v[0]:.3f}-{v[2]:.3f}]" if len(v) == 3 else f"{'—':>26}"
        print(s)
print()

rows = []
def score(pred, what, value, ok):
    rows.append({"item": "LIEP-SLOW", "arm": what, "model": f"prediction_{pred}", "seed": "median_3", "metric": "value" if ok is None else ("holds" if ok else "fails"), "value": round(value, 4)})
    print(f"P{pred:<3} {what:<52} {value:+.4f}  {'' if ok is None else ('holds' if ok else 'FAILS')}")

# 1: clean: arms within 0.01 at tuned amplitude; each arm within 0.02 of its tuned clean accuracy at 0.03 and 0.1
m = [med("clean", a) for a in ARMS]; score(1, "clean tuned arm spread", max(m) - min(m), max(m) - min(m) <= 0.01)
for a in ARMS:
    for amp in ("0.03", "0.1"): d = med("clean", a) - med("clean", a, amp); score(1, f"clean {a} a{amp} below tuned", d, abs(d) <= 0.02)
# 2: gain drift, tuned spend
for amp in AMPS: score(2, f"gdrift lockin loss a{amp}", loss("gdrift_1e-1", "lockin", amp), loss("gdrift_1e-1", "lockin", amp) <= 0.01)
for amp in ("0.03", "0.1"): score(2, f"gdrift centred loss a{amp}", loss("gdrift_1e-1", "centred", amp), loss("gdrift_1e-1", "centred", amp) >= 0.03)
score(2, "gdrift centred loss tuned", loss("gdrift_1e-1", "centred"), loss("gdrift_1e-1", "centred") <= 0.02)
for amp in AMPS:
    l, s_, c = loss("gdrift_1e-1", "lockin", amp), loss("gdrift_1e-1", "static_sq", amp), loss("gdrift_1e-1", "centred", amp)
    score(2, f"gdrift static_sq loss between lockin and centred a{amp}", s_, l <= s_ <= c)
    d = med("gdrift_1e-1", "static_sq_ac", amp) - med("gdrift_1e-1", "lockin", amp); score(2, f"gdrift static_sq_ac minus lockin a{amp}", d, abs(d) <= 0.01)
# 3 (restated): weight drift
for amp in AMPS: score(3, f"wdrift_1e-2 lockin loss a{amp}", loss("wdrift_1e-2", "lockin", amp), loss("wdrift_1e-2", "lockin", amp) <= 0.005)
score(3, "wdrift_1e-2 centred loss a0.03", loss("wdrift_1e-2", "centred", "0.03"), loss("wdrift_1e-2", "centred", "0.03") >= 0.01)
score(3, "wdrift_1e-2 centred loss tuned", loss("wdrift_1e-2", "centred"), loss("wdrift_1e-2", "centred") <= 0.02)
for a in ARMS:
    for amp in AMPS: score(3, f"wdrift_1e-3 {a} loss a{amp}", loss("wdrift_1e-3", a, amp), loss("wdrift_1e-3", a, amp) <= 0.01)
# 4: 1/f readout, tuned spend
for a in ("lockin", "static_sq"):
    d = med("pink_1e-3", a, "0.03") - med("pink_1e-3", "centred", "0.03"); score(4, f"pink_1e-3 a0.03 {a} minus centred", d, d >= 0.03)
m = [med("pink_1e-3", a) for a in ARMS]; score(4, "pink_1e-3 tuned arm spread", max(m) - min(m), max(m) - min(m) <= 0.02)
# 5 (restated): matched time at 0.1
for c in ("gdrift_1e-1", "fdrift_0.3"):
    lm, lt = loss(c, "centred", "0.1", "matched"), loss(c, "centred", "0.1"); score(5, f"{c} centred matched loss (tuned-spend loss {lt:+.3f})", lm, lm >= 2 * lt)
d = med("gdrift_1e-1", "lockin", "0.1", "matched") - med("gdrift_1e-1", "centred", "0.1", "matched"); score(5, "gdrift matched lockin minus centred", d, d >= 0.05)
# 6 (restated): minimum usable amplitude
for c in CONDS[1:]:
    l, ce = min_amp(c, "lockin"), min_amp(c, "centred"); strict = c in ("gdrift_1e-1", "pink_1e-3", "fdrift_0.3")
    score(6, f"{c} min amp lockin {AMPS[l]} vs centred {AMPS[ce]}" + (" (strict)" if strict else ""), l - ce, l < ce if strict else l <= ce)
# 8: frequency drift
for c in ("fdrift_0.03", "fdrift_0.3"):
    for amp in AMPS: score(8, f"{c} lockin loss a{amp}", loss(c, "lockin", amp), abs(loss(c, "lockin", amp)) <= 0.01)
for amp in ("0.03", "0.1"): score(8, f"fdrift_0.3 centred loss a{amp}", loss("fdrift_0.3", "centred", amp), loss("fdrift_0.3", "centred", amp) >= 0.03)
for amp in AMPS: d = med("fdrift_0.3", "static_sq_ac", amp) - med("fdrift_0.3", "lockin", amp); score(8, f"fdrift_0.3 static_sq_ac minus lockin a{amp}", d, abs(d) <= 0.01)
# 9: nanocontact level at 0.1
score(9, "fdrift_1 lockin loss a0.1", loss("fdrift_1", "lockin", "0.1"), loss("fdrift_1", "lockin", "0.1") <= 0.02)
score(9, "fdrift_1 centred loss a0.1", loss("fdrift_1", "centred", "0.1"), loss("fdrift_1", "centred", "0.1") >= 0.05)
# 10: 1/f frequency noise
for a in ARMS: score(10, f"fpink_0.03 {a} loss tuned", loss("fpink_0.03", a), loss("fpink_0.03", a) <= 0.01)
d = med("fpink_0.3", "lockin", "0.03") - med("fpink_0.3", "centred", "0.03"); score(10, "fpink_0.3 a0.03 lockin minus centred", d, d >= 0.02)
for a in ARMS: score(10, f"fpink_1 {a} loss tuned", loss("fpink_1", a), loss("fpink_1", a) >= 0.05)
m = [med("fpink_1", a) for a in ARMS]; score(10, "fpink_1 tuned arm spread", max(m) - min(m), max(m) - min(m) <= 0.03)
# 12: cost
h = [x[6] for x in cost]; score(12, "node_hours (at most 45)", sum(h) / 12, sum(h) / 12 <= 45); score(12, "longest run hours", max(h), None)
score(12, "matched-time run hours, median", st.median([x[6] for x in cost if x[1] == "matched"]), None)

with open(os.path.join(OUT, "scores.csv"), "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print(f"{len(acc)} runs scored; {sum(r['metric'] == 'holds' for r in rows)} hold, {sum(r['metric'] == 'fails' for r in rows)} fail")
