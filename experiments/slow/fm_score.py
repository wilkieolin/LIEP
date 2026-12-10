#!/usr/bin/env python3
"""LIEP-SLOW FM sweep scorer (README 'Filter analysis', predictions 16-20). Reads results/fm_sweep/<arm>.csv (fm_sweep.jl), merges
them into results/fm_sweep.csv, compares the measured response H(f) with the model C·|K G|(f) of filter_theory.py, folds the
measured H with the spectra of the 13 fidelity variants (prediction 20) and writes results/fm_scores.csv (long format: part,
arm, f_over_fp, metric, value) with the verdicts. Pure Python.  fm_score.py [results/fm_sweep]"""
import csv, math, os, statistics as st, sys
from collections import defaultdict
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import filter_theory as ft

HERE = os.path.dirname(os.path.abspath(__file__)); RES = os.path.join(HERE, "results")
SRC = sys.argv[1] if len(sys.argv) > 1 else os.path.join(RES, "fm_sweep")
FP = ft.LK["om"] / (2 * math.pi); C = 996.0
PEAK = {"lockin": 1.0, "static_sq": 2.43, "centred": 0.5}           # the model's maximum on the sweep grid, in f/f_p (centred: 1193 at 0.5 > 1072 at 0.59)

rows = []; out = []
def o(part, arm, metric, value, f=float("nan")): out.append(dict(item="LIEP-SLOW", part=part, arm=arm, f_over_fp=f, metric=metric, value=value))
for arm in ft.ARMS:
    p = os.path.join(SRC, f"{arm}.csv")
    if os.path.exists(p): rows += list(csv.DictReader(open(p)))
with open(os.path.join(RES, "fm_sweep.csv"), "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)

H = defaultdict(list)                      # (arm, f, depth) -> draws
clean = {}
for r in rows:
    if r["part"] == "sweep" and r["metric"] == "H": H[(r["arm"], float(r["f_over_fp"]), float(r["depth"]))].append(float(r["value"]))
    if r["part"] == "clean" and r["metric"] == "norm_ratio": clean.setdefault(r["arm"], []).append(float(r["value"]))
    if r["part"] == "gate": o("gate", r["arm"], r["metric"], float(r["value"]))
# draws: d = (phase seed − 1)·NBATCH + batch; odd d = batch 1 (well-conditioned: clean lock-in cos 0.91), even d = batch 2 (contains
# samples at a sensitive operating point: clean lock-in cos 0.63; fpink_check's draw 2). The response is reported per batch; the
# verdicts are taken on batch 1, where the kernel is visible, and batch 2's floor is a finding of its own (README).
Hd = defaultdict(list)                     # (arm, f, depth) -> list of (draw, H)
for r in rows:
    if r["part"] == "sweep" and r["metric"] == "H": Hd[(r["arm"], float(r["f_over_fp"]), float(r["depth"]))].append((int(r["draw"]), float(r["value"])))
def agg(v, batch):                        # median over the phase draws of one batch (batch 0: RMS over everything)
    xs = [h for d, h in v if batch == 0 or d % 2 == batch % 2]
    return math.sqrt(st.mean(x * x for x in xs)) if batch == 0 else st.median(xs)
rms = {k: agg(v, 1) for k, v in Hd.items()}                                   # batch 1, per depth (P16)
arms = [a for a in ft.ARMS if any(k[0] == a for k in rms)]
fs = sorted({k[1] for k in rms}); depths = sorted({k[2] for k in rms})
k = ft.kernels()
model = {(a, f): C * abs(ft.K(k[a], f * FP * ft.DT) * ft.G(f * FP * ft.DT)) for a in arms for f in fs}
def Hb(batch): return {(a, f): math.sqrt(st.mean(agg(Hd[(a, f, d)], batch) ** 2 for d in depths)) for a in arms for f in fs}
Hm, H2, Hall = Hb(1), Hb(2), Hb(0)        # batch 1 (headline), batch 2, all draws RMS
for a in arms:
    for f in fs: o("H", a, "batch2", H2[(a, f)], f); o("H", a, "all_rms", Hall[(a, f)], f)

print("H(f) per rad/time of wander, in units of the exact gradient's norm: batch 1 (median over phases, RMS over depths) / model / ratio; then batch 2")
print("f/f_p".ljust(8) + "".join(a.rjust(40) for a in arms))
for f in fs:
    line = f"{f:<8g}"
    for a in arms:
        m, t = Hm[(a, f)], model[(a, f)]; line += f"{m:9.4g} /{t:8.4g} ({m / t:5.2f}) b2 {H2[(a, f)]:7.4g}"
        o("H", a, "meas", m, f); o("H", a, "model", t, f); o("H", a, "ratio", m / t, f)
    print(line)

verdict = {}
def V(name, ok, text): verdict[name] = ok; o("verdict", "all", name, 1.0 if ok else 0.0); print(f"  {'HOLD' if ok else 'FAIL'}  {name}: {text}")
print("\nVerdicts")
# P16 linearity
worst = max(abs(rms[(a, f, depths[1])] / rms[(a, f, depths[0])] - 1) for a in arms for f in fs) if len(depths) > 1 else float("nan")
for a in arms:
    wa = max(abs(rms[(a, f, depths[1])] / rms[(a, f, depths[0])] - 1) for f in fs); o("P16", a, "worst_depth_ratio_dev", wa)
V("P16_linearity", worst <= 0.15, f"largest |H(0.01)/H(0.003) − 1| over arms and frequencies {worst:.3f} (≤ 0.15)")
# P17 lock-in's skirt and the static arms'
def peakH(a): return max(Hm[(a, f)] for f in fs)
def rel(a, f): return Hm[(a, f)] / peakH(a)
def slope(a, f1, f2): return math.log(Hm[(a, f2)] / Hm[(a, f1)]) / math.log(f2 / f1)
for a in arms:
    o("P17", a, "rel_0.1", rel(a, 0.1)); o("P17", a, "rel_0.01", rel(a, 0.01)); o("P17", a, "slope_0.01_0.1", slope(a, 0.01, 0.1)); o("P17", a, "peak_f", max(fs, key=lambda f: Hm[(a, f)]))
if "lockin" in arms:
    V("P17_lockin_skirt", rel("lockin", 0.1) <= 0.03 and rel("lockin", 0.01) <= 0.001 and 1.3 <= slope("lockin", 0.01, 0.1) <= 2.0,
      f"lock-in H/peak at 0.1 f_p {rel('lockin', 0.1):.4f} (≤ 0.03), at 0.01 f_p {rel('lockin', 0.01):.5f} (≤ 0.001), slope 0.01–0.1 {slope('lockin', 0.01, 0.1):.2f} (1.3–2.0)")
for a, lim in (("static_sq", 0.05), ("centred", 0.30)):
    if a in arms:
        V(f"P17_{a}_skirt", 0.8 <= slope(a, 0.01, 0.1) <= 1.2 and rel(a, 0.1) >= lim, f"{a} slope 0.01–0.1 {slope(a, 0.01, 0.1):.2f} (0.8–1.2), H/peak at 0.1 f_p {rel(a, 0.1):.3f} (≥ {lim})")
# P18 ordering
if len(arms) == 3:
    low = [f for f in fs if f <= 0.3]
    ok = all(Hm[("lockin", f)] < Hm[("static_sq", f)] < Hm[("centred", f)] for f in low)
    r01 = Hm[("static_sq", 0.1)] / Hm[("lockin", 0.1)]; r001 = Hm[("static_sq", 0.01)] / Hm[("lockin", 0.01)]
    worst_at_fp = min(Hm[("lockin", 1.0)] / Hm[(a, 1.0)] for a in ("static_sq", "centred"))
    o("P18", "all", "static_over_lockin_0.1", r01); o("P18", "all", "static_over_lockin_0.01", r001); o("P18", "all", "lockin_over_others_at_fp", worst_at_fp)
    V("P18_ordering", ok and r01 >= 2 and r001 >= 8 and worst_at_fp >= 4,
      f"lock-in < static_sq < centred at every f ≤ 0.3 f_p: {ok}; static_sq/lock-in {r01:.1f} at 0.1 f_p (≥ 2), {r001:.1f} at 0.01 f_p (≥ 8); lock-in/others at f_p ≥ {worst_at_fp:.1f} (≥ 4)")
# P19 peaks and nulls
ok = True; txt = []
for a in arms:
    pf = max(fs, key=lambda f: Hm[(a, f)]); ok &= abs(pf / PEAK[a] - 1) <= 0.10 + 1e-9; txt.append(f"{a} peak at {pf} f_p (model {PEAK[a]})")
if "lockin" in arms:
    n15, n2 = rel("lockin", 1.5), rel("lockin", 2.0); s175, s225 = rel("lockin", 1.75), rel("lockin", 2.25)
    ok &= n15 <= 0.05 and n2 <= 0.05 and 0.10 <= s175 <= 0.30 and 0.10 <= s225 <= 0.30
    txt.append(f"lock-in nulls {n15:.3f} @1.5, {n2:.3f} @2 (≤ 0.05); sidelobes {s175:.2f} @1.75, {s225:.2f} @2.25 (0.10–0.30)")
    for f, v in ((1.5, n15), (2.0, n2), (1.75, s175), (2.25, s225)): o("P19", "lockin", "rel_to_peak", v, f)
V("P19_peaks_nulls", ok, "; ".join(txt))
# P20 absolute scale and the fold with the measured H
NULLS = {("lockin", 0.5), ("lockin", 1.5), ("lockin", 2.0), ("lockin", 3.0), ("lockin", 6.0), ("lockin", 10.0), ("static_sq", 4.25)}   # model nulls (< 1e-3)
worst_ratio = max(max(model[(a, f)] / Hm[(a, f)], Hm[(a, f)] / model[(a, f)]) for a in arms for f in fs if 0.2 <= f and (a, f) not in NULLS)
o("P20", "all", "worst_model_ratio_above_0.2fp", worst_ratio)
worst_low = max(max(model[(a, f)] / Hm[(a, f)], Hm[(a, f)] / model[(a, f)]) for a in arms for f in fs if 0.01 <= f < 0.2)
o("P20", "all", "worst_model_ratio", worst_ratio)
def H_interp(a, f_time):
    """Measured H at any frequency (cycles per time unit): log-log interpolation on the grid; the model's shape, scaled to the
    measured/model ratio at the grid's end, outside it."""
    x = f_time / FP
    if x <= fs[0]: return Hm[(a, fs[0])]                                   # the measured floor
    if x >= fs[-1]: return Hm[(a, fs[-1])] * fs[-1] / x                      # the kernels' 1/f sidelobe envelope
    for f1, f2 in zip(fs, fs[1:]):
        if f1 <= x <= f2:
            w = math.log(x / f1) / math.log(f2 / f1)
            return math.exp((1 - w) * math.log(Hm[(a, f1)]) + w * math.log(Hm[(a, f2)]))
meas = ft.measured(); fold_worst = 0.0
print("\nFold of the measured batch-1 H with the fidelity variants' spectra: predicted / measured medians (fpink_check, fpink_sweep)")
for v, spec in ft.VARIANTS.items():
    if spec[0] != "ou": continue
    S = ft.ou_spectrum(*spec[1:]); line = v.ljust(18)
    for a in arms:
        tot = 0.0
        for i in range(ft.NF):
            f = (i + 0.5) / ft.NF - 0.5
            tot += H_interp(a, abs(f) / ft.DT) ** 2 * S(f) / ft.NF
        e = math.sqrt(tot); m = meas.get((v, a), float("nan")); o("fold", a, v + "_pred", e); o("fold", a, v + "_meas", m)
        if m == m and m > 0.3: fold_worst = max(fold_worst, max(e / m, m / e)); line += f"{e:9.3g} /{m:7.3g} ({e / m:5.2f})"
        else: line += f"{e:9.3g} /     -        "
    print(line)
o("P20", "all", "worst_fold_ratio", fold_worst)
V("P20_scale_and_fold", worst_ratio <= 1.5 and worst_low <= 1.5 and fold_worst <= 1.3, f"measured/model within {worst_ratio:.2f}× at every non-null grid point ≥ 0.2 f_p and {worst_low:.2f}× between 0.01 and 0.2 f_p (≤ 1.5); fold within {fold_worst:.2f}× (≤ 1.3) on the measurable variants")
print(f"\n{sum(verdict.values())} of {len(verdict)} verdicts hold")
with open(os.path.join(RES, "fm_scores.csv"), "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=["item", "part", "arm", "f_over_fp", "metric", "value"]); w.writeheader(); w.writerows(out)
