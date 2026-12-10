#!/usr/bin/env python3
"""LIEP-SLOW re-run with the corrected 1/f frequency-noise knob (README 'fpink check and the corrected knob'): collect the runs
pulled from flare's grid2 and score predictions 13-15. Medians over seeds 1-3 of the epoch-8 test accuracy; the clean reference
is the grid's tuned-spend clean run at the same amplitude (results/grid/acc.csv).
  slow_score2.py <pulled grid2/train folder>
Copies each run's CSV and provenance.toml into results/grid2/runs/, writes results/grid2/acc.csv (long format), cost.csv and
scores.csv, prints the accuracy table and the verdicts. "loss" = clean accuracy minus accuracy under the condition (same arm,
amplitude and spend). Bands: b8 = CMOS ring (tau 8 ... 2048), b32 = STO (tau 32 ... 2048)."""
import csv, os, re, shutil, statistics as st, sys

SRC = sys.argv[1]
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "results", "grid2"); RUNS = os.path.join(OUT, "runs")
os.makedirs(RUNS, exist_ok=True)
ARMS = ("lockin", "static_sq", "static_sq_ac", "centred"); AMPS = ("0.1", "tuned")
CONDS = ["fpinkc_0.001_b8", "fpinkc_0.003_b8", "fpinkc_0.01_b8", "fpinkc_0.003_b32", "fpinkc_0.01_b32", "fpinkc_0.03_b32"]
TAG = re.compile(r"slow2_(fpinkc_[0-9.]+_b(?:8|32))_(lockin|static_sq_ac|static_sq|centred)_a(tuned|0\.1)_s(\d)$")
tags = [re.search(r"NT_TAG=(\S+)", l).group(1) for l in open(os.path.join(HERE, "alcf", "slow2.list")) if not l.startswith("#")]

acc, cost, missing = {}, [], []
for r in csv.DictReader(open(os.path.join(HERE, "results", "grid", "acc.csv"))):      # clean reference from the grid
    if r["model"] == "clean" and r["spend"] == "tuned" and r["amp"] in AMPS: acc[("clean", r["arm"], r["amp"], int(r["seed"]))] = float(r["value"])
for t in tags:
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
    for (c, a, amp, s), v in sorted(acc.items()):
        if c != "clean": w.writerow(["LIEP-SLOW", a, c, s, amp, "test_acc_e8", v])
with open(os.path.join(OUT, "cost.csv"), "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["item", "arm", "model", "seed", "amp", "metric", "value"])
    for t, c, a, amp, s, h, n in cost: w.writerow(["LIEP-SLOW", a, c, s, amp, "gradient_tile_hours", round(h, 4)]); w.writerow(["LIEP-SLOW", a, c, s, amp, "gradients", n])

def med(cond, arm, amp):
    v = [acc[k] for k in ((cond, arm, amp, s) for s in (1, 2, 3)) if k in acc]
    return st.median(v) if len(v) == 3 else None
def loss(cond, arm, amp): return med("clean", arm, amp) - med(cond, arm, amp)

print(f"{'condition':<18}{'amp':<7}" + "".join(f"{a:>26}" for a in ARMS))
for c in ["clean"] + CONDS:
    for amp in AMPS:
        s = f"{c:<18}{amp:<7}"
        for a in ARMS:
            v = sorted(acc[k] for k in ((c, a, amp, i) for i in (1, 2, 3)) if k in acc)
            s += f"{v[1]:>12.4f} [{v[0]:.3f}-{v[2]:.3f}]" if len(v) == 3 else f"{'—':>26}"
        print(s)
print()

rows = []
def score(pred, what, value, ok):
    rows.append({"item": "LIEP-SLOW", "arm": what, "model": f"prediction_{pred}", "seed": "median_3", "metric": "value" if ok is None else ("holds" if ok else "fails"), "value": round(value, 4)})
    print(f"P{pred:<3} {what:<52} {value:+.4f}  {'' if ok is None else ('holds' if ok else 'FAILS')}")

# 13: 0.001 (CMOS band): every arm within 0.02 of clean at both amplitudes
for a in ARMS:
    for amp in AMPS: l = loss("fpinkc_0.001_b8", a, amp); score(13, f"0.001 b8 {a} loss a{amp}", l, abs(l) <= 0.02)
# 14: 0.003 (both bands): loss >= 0.03 at tuned, >= 0.05 at 0.1; 0.01 and above: below 0.3 at both amplitudes
for b in ("b8", "b32"):
    for a in ARMS:
        score(14, f"0.003 {b} {a} loss tuned", loss(f"fpinkc_0.003_{b}", a, "tuned"), loss(f"fpinkc_0.003_{b}", a, "tuned") >= 0.03)
        score(14, f"0.003 {b} {a} loss a0.1", loss(f"fpinkc_0.003_{b}", a, "0.1"), loss(f"fpinkc_0.003_{b}", a, "0.1") >= 0.05)
for c in ("fpinkc_0.01_b8", "fpinkc_0.01_b32", "fpinkc_0.03_b32"):
    for a in ARMS:
        for amp in AMPS: m = med(c, a, amp); score(14, f"{c[7:]} {a} acc a{amp} (below 0.3)", m, m < 0.3)
# 15: no arm separates (spread <= 0.03 at every level and amplitude); STO band costs no more than CMOS at the same level (within 0.02)
for c in CONDS:
    for amp in AMPS: m = [med(c, a, amp) for a in ARMS]; score(15, f"{c[7:]} arm spread a{amp}", max(m) - min(m), max(m) - min(m) <= 0.03)
for lv in ("0.003", "0.01"):
    for a in ARMS:
        for amp in AMPS:
            d = loss(f"fpinkc_{lv}_b32", a, amp) - loss(f"fpinkc_{lv}_b8", a, amp); score(15, f"{lv} b32 minus b8 loss {a} a{amp}", d, d <= 0.02)
h = [x[5] for x in cost]; score(15, "node_hours (at most 14)", sum(h) / 12, sum(h) / 12 <= 14); score(15, "longest run hours", max(h), None)

with open(os.path.join(OUT, "scores.csv"), "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print(f"{sum(1 for k in acc if k[0] != 'clean')} runs scored; {sum(r['metric'] == 'holds' for r in rows)} hold, {sum(r['metric'] == 'fails' for r in rows)} fail")
