#!/usr/bin/env python3
"""Step 4 production grid: collect the runs pulled from flare and score predictions 53-60 (README 'Step 4 — production grid:
lists, cost and predictions'). Medians over seeds 1-3 of the epoch-8 test accuracy; cost from each run's steps.csv (gradient time).
  grid_score.py <pulled train/ folder> <tier: 1|2|all>
Copies each run's CSV and provenance.toml into results/grid/runs/, writes results/grid/acc.csv (long format), cost.csv and
scores_tier<tier>.csv, and prints the verdicts."""
import csv, os, re, shutil, statistics as st, sys

SRC, TIER = sys.argv[1], sys.argv[2]
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "results", "grid"); RUNS = os.path.join(OUT, "runs")
os.makedirs(RUNS, exist_ok=True)
ARMS = ("lockin", "static_sq", "centred")
TAG = re.compile(r"grid_(.+)_(lockin|static_sq|centred)_a(tuned|0\.03|0\.1)_s(\d)$")

def tags(tier):
    return [re.search(r"NT_TAG=(\S+)", l).group(1) for l in open(os.path.join(HERE, "alcf", f"grid_tier{tier}.list")) if not l.startswith("#")]
want = tags(1) + tags(2) if TIER == "all" else tags(TIER)

acc, cost, missing = {}, [], []
for t in want:
    f = os.path.join(SRC, t + ".csv")
    if not os.path.exists(os.path.join(SRC, t, "DONE")) or not os.path.exists(f): missing.append(t); continue
    cond, arm, amp, seed = TAG.match(t).groups()
    for r in csv.DictReader(open(f)):
        if r["metric"] == "test_acc" and r["epoch"] == "8": acc[(cond, arm, amp, int(seed))] = float(r["value"])
    os.makedirs(os.path.join(RUNS, t), exist_ok=True)
    shutil.copy(f, os.path.join(RUNS, t + ".csv")); shutil.copy(os.path.join(SRC, t, "provenance.toml"), os.path.join(RUNS, t, "provenance.toml"))
    secs = [float(r["seconds"]) for r in csv.DictReader(open(os.path.join(SRC, t, "steps.csv")))]
    cost.append((t, cond, arm, amp, int(seed), sum(secs) / 3600, len(secs)))
if missing: print(f"{len(missing)} runs not done, e.g. {missing[:3]}")

with open(os.path.join(OUT, "acc.csv"), "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["item", "arm", "model", "seed", "amp", "metric", "value"])
    for (c, a, amp, s), v in sorted(acc.items()): w.writerow(["LIEP-NT", a, c, s, amp, "test_acc_e8", v])
with open(os.path.join(OUT, "cost.csv"), "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["item", "arm", "model", "seed", "amp", "metric", "value"])
    for t, c, a, amp, s, h, n in cost: w.writerow(["LIEP-NT", a, c, s, amp, "gradient_tile_hours", round(h, 4)]); w.writerow(["LIEP-NT", a, c, s, amp, "gradients", n])

def med(c, a, amp="tuned"):
    v = [acc[k] for k in ((c, a, amp, s) for s in (1, 2, 3)) if k in acc]
    return st.median(v) if len(v) == 3 else None

rows = []
def score(pred, what, value, ok):
    rows.append({"item": "LIEP-NT", "arm": what, "model": f"prediction_{pred}", "seed": "median_3", "metric": "value" if ok is None else ("holds" if ok else "fails"), "value": round(value, 4)})
    print(f"P{pred:<3} {what:<46} {value:+.4f}  {'' if ok is None else ('holds' if ok else 'FAILS')}")

# 53: cost. Tier 1 estimate 62 node-hours with the step-up (tier 2: 125); holds within 25 %.
for tier, est in (("1", 62), ("2", 125)):
    tt = set(tags(tier)); h = [x[5] for x in cost if x[0] in tt]
    if len(h) == len(tt): score(53, f"tier{tier}_node_hours (est {est})", sum(h) / 12, abs(sum(h) / 12 / est - 1) <= 0.25)
    if tier == "1" and h: score(53, "tier1_longest_run_hours (est 10)", max(h), None)
# 54: CMOS-level single axes cost every arm <= 0.01 against cleanC; arms within 0.015 of each other
for c in ("xi0.045", "det0.3", "gain0.01", "white1e-3", "pink3e-4", "offout1e-5"):
    m = {a: med(c, a) for a in ARMS}
    if None in m.values(): continue
    for a in ARMS: score(54, f"{c} {a} cost vs cleanC", med("cleanC", a) - m[a], med("cleanC", a) - m[a] <= 0.01)
    sp = max(m.values()) - min(m.values()); score(54, f"{c} arm spread", sp, sp <= 0.015)
# 55: a full trim removes detuning; untrimmed costs <= 0.02 more than trimmed
for a in ARMS:
    for c in ("det1T", "det3T"):
        if med(c, a) is not None: d = med(c, a) - med("cleanC", a); score(55, f"{c} {a} minus cleanC", d, abs(d) <= 0.01)
    if med("det0.3", a) is not None: d = med("cleanC", a) - med("det0.3", a); score(55, f"det0.3 {a} extra cost vs cleanC", d, d <= 0.02)
    if med("cmosU", a) is not None: d = med("cmosT", a) - med("cmosU", a); score(55, f"cmosU {a} extra cost vs cmosT", d, d <= 0.02)
# 56: phase noise
for a in ARMS:
    if med("xi0.141", a) is not None: d = med("cleanC", a) - med("xi0.141", a); score(56, f"xi0.141 {a} cost", d, d <= 0.03)
    if med("xi0.632", a) is not None: score(56, f"xi0.632 {a} (< 0.6)", med("xi0.632", a), med("xi0.632", a) < 0.6)
    for c in ("stnoT", "stnoTac"):
        if med(c, a) is not None: score(56, f"{c} {a} (< 0.5)", med(c, a), med(c, a) < 0.5)
# 57: cmosT centred minus lock-in in [0, 0.015]
if med("cmosT", "centred") is not None:
    d = med("cmosT", "centred") - med("cmosT", "lockin"); score(57, "cmosT centred minus lockin", d, 0 <= d <= 0.015)
# 58: AC coupling at CMOS levels
for a in ("lockin", "static_sq"):
    if med("cmosTac", a) is not None: d = med("cmosTac", a) - med("cmosT", a); score(58, f"cmosTac minus cmosT {a}", d, abs(d) <= 0.01)
# 59: multiplier output offset; at amplitude 0.03 lock-in >= 0.02 below centred, at tuned within 0.01
if med("offout1e-4", "lockin") is not None:
    d = med("offout1e-4", "centred") - med("offout1e-4", "lockin"); score(59, "offout1e-4 tuned centred minus lockin", d, d <= 0.01)
if med("offout1e-4", "lockin", "0.03") is not None:
    d = med("offout1e-4", "centred", "0.03") - med("offout1e-4", "lockin", "0.03"); score(59, "offout1e-4 a0.03 centred minus lockin", d, d >= 0.02)
# 60: low amplitude (tier 2)
if med("cmosT", "lockin", "0.03") is not None:
    d = med("cmosT", "centred", "0.03") - med("cmosT", "lockin", "0.03"); score(60, "cmosT a0.03 centred minus lockin", d, d >= 0.1)
    m = [med("cmosT", a, "0.1") for a in ARMS]; score(60, "cmosT a0.1 arm spread", max(m) - min(m), max(m) - min(m) <= 0.03)

with open(os.path.join(OUT, f"scores_tier{TIER}.csv"), "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print(f"{len(acc)} runs scored; {sum(r['metric'] == 'holds' for r in rows)} hold, {sum(r['metric'] == 'fails' for r in rows)} fail")
