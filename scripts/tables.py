#!/usr/bin/env python3
"""Print the paper's Table 1, Supplementary Table S4 and the plotted values of Supplementary Fig S5 from the shipped results.

These three are not rebuilt by `make figures`. This script recomputes every one of their numbers (medians and ranges
over seeds) from the per-run and summary CSVs under experiments/, so that they can be compared with the paper digit
for digit.

Usage (repo root):  python3 scripts/tables.py            # the three, as text
                    python3 scripts/tables.py --csv      # one row per number: item, row, arm, stat, value

Rows are named by the condition codes of the result files. The condition string behind each code is in
experiments/nt/tune/grid_list.py (COND, PLAT) and its components are explained at the top of experiments/nt/train_nt.jl.
Arms: lockin = LIEP, static_sq = square-wave EP, centred = centered EP.

Sources
  Table 1, Table S4, Fig S5 b, d, h   experiments/nt/results/grid/acc.csv   test accuracy after 8 epochs, seeds 1-3, at each
                                      arm's tuned amplitude (amp = "tuned"); median [lowest, highest]
  tuned measurement time (Table S4)   experiments/nt/results/rerun8/rerun8_cmos_<arm>_t*.csv   steps per gradient of the
                                      8-epoch rerun with the highest held-out accuracy
  Fig S5 a, e, g                      experiments/gf/results/summary.csv    best_cos_median, untrained network (state init)
  Fig S5 c                            experiments/rdr/results/summary.csv   the same
  Fig S5 f                            experiments/cl/results/table_sweep.csv   median, lowest and highest of 3 seeds
Error bars in Fig S5 are differences of the values rounded to three decimals (median to highest, median to lowest).
"""
import csv, glob, os, statistics as st, sys

X = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "experiments")
ARMS = ("lockin", "static_sq", "centred")
TABLE1 = ("cleanC", "xi0.141", "white1e-2", "det0.3", "cmosT", "vo2T")
TABLES4 = ("cleanC", "xi0.045", "xi0.141", "white1e-2", "det0.3", "gain0.1", "cmosT", "vo2T", "stnoT", "offout1e-4", "adc8")
# Fig S5 panels: kind, results file, [(plotted level, condition code)], fidelity target
FIGS5 = {
    "a": ("cos", "gf/results/summary.csv", [("1e-3", "xi_0.045"), ("1e-2", "xi_0.141"), ("0.1", "xi_0.447"), ("0.3", "xi_0.775"), ("1", "xi_1.414")], "nominal"),
    "b": ("acc", "nt/results/grid/acc.csv", [("1e-3", "xi0.045"), ("1e-2", "xi0.141"), ("0.2", "xi0.632")], None),
    "c": ("cos", "rdr/results/summary.csv", [("1e-4", "white_1e-4"), ("3e-4", "white_3e-4"), ("1e-3", "white_1e-3"), ("3e-3", "white_3e-3"), ("1e-2", "white_1e-2")], "nominal"),
    "d": ("acc", "nt/results/grid/acc.csv", [("1e-3", "white1e-3"), ("1e-2", "white1e-2")], None),
    "e": ("cos", "gf/results/summary.csv", [("0.1", "sig_0.1_untrimmed"), ("0.3", "sig_0.3_untrimmed"), ("1", "sig_1_untrimmed"), ("3", "sig_3_untrimmed")], "nominal_local"),
    "f": ("cl", "cl/results/table_sweep.csv", [(v, v) for v in ("0.005", "0.02", "0.05", "0.1", "0.3", "1", "2", "3")], None),
    "g": ("cos", "gf/results/summary.csv", [("0.01", "gain_0.01"), ("0.035", "gain_0.035"), ("0.1", "gain_0.1")], "nominal_local"),
    "h": ("acc", "nt/results/grid/acc.csv", [("0.01", "gain0.01"), ("0.035", "gain0.035"), ("0.1", "gain0.1")], None),
}
_cache = {}


def read(rel):
    if rel not in _cache:
        _cache[rel] = list(csv.DictReader(open(os.path.join(X, rel))))
    return _cache[rel]


def acc(arm, code):
    """The three seeds' test accuracies of one arm under one condition, at the arm's tuned amplitude."""
    v = [float(r["value"]) for r in read("nt/results/grid/acc.csv") if r["arm"] == arm and r["model"] == code and r["amp"] == "tuned"]
    if len(v) != 3:
        sys.exit(f"nt/results/grid/acc.csv: {len(v)} rows for {arm}, {code}, amp tuned (expected 3 seeds)")
    return v


def tuned_steps(arm):
    best = None
    for p in sorted(glob.glob(os.path.join(X, "nt", "results", "rerun8", f"rerun8_cmos_{arm}_t*.csv"))):
        rows = list(csv.DictReader(open(p)))
        a = max(float(r["value"]) for r in rows if r["metric"] == "val_acc" and r["epoch"] == "8")
        s = float(next(r for r in rows if r["metric"] == "steps_per_gradient")["value"])
        if best is None or a > best[0]:
            best = (a, s)
    return best[1]


def r3(x):
    return round(x + 1e-9, 3)


def numbers():
    """Every number as (item, row, arm, stat, value)."""
    out = []
    for item, codes in (("Table 1", TABLE1), ("Table S4", TABLES4)):
        for code in codes:
            for arm in ARMS:
                v = acc(arm, code)
                out += [(item, code, arm, "median", st.median(v)), (item, code, arm, "lowest", min(v)), (item, code, arm, "highest", max(v))]
    out += [("Table S4", "tuned measurement time (steps per gradient)", arm, "value", tuned_steps(arm)) for arm in ARMS]
    for letter, (kind, rel, levels, target) in FIGS5.items():
        item = f"Fig S5{letter}"
        for level, code in levels:
            for arm in ARMS:
                if kind == "cos":
                    (r,) = [r for r in read(rel) if r["arm"] == arm and r["model"] == code and r["state"] == "init"
                            and r["target"] == target and r["metric"] == "best_cos_median"]
                    out.append((item, f"{level} ({code})", arm, "plotted", float(r["value"])))
                    continue
                if kind == "acc":
                    v = acc(arm, code); md, lo, hi = st.median(v), min(v), max(v); row = f"{level} ({code})"
                else:
                    if arm == "static_sq":
                        continue                       # the Stuart-Landau runs have two arms
                    (r,) = [r for r in read(rel) if float(r["sigma_over_K0"]) == float(level)]
                    md, lo, hi = float(r[arm]), float(r[arm + "_min"]), float(r[arm + "_max"]); row = f"sigma/K0 {level}"
                out += [(item, row, arm, "plotted", md), (item, row, arm, "bar up", r3(hi) - r3(md)), (item, row, arm, "bar down", r3(md) - r3(lo))]
    return out


def main():
    N = numbers()
    if "--csv" in sys.argv:
        w = csv.writer(sys.stdout); w.writerow(["item", "row", "arm", "stat", "value"])
        w.writerows((i, r, a, s, f"{v:.6g}") for i, r, a, s, v in N)
        return
    get = lambda item, row, arm, stat: next(v for i, r, a, s, v in N if (i, r, a, s) == (item, row, arm, stat))
    for item, codes in (("Table 1", TABLE1), ("Table S4", TABLES4)):
        print(f"\n{item}: test accuracy after 8 epochs, median [lowest, highest] of 3 seeds")
        print(f"  {'condition':12s}" + "".join(f"{a:>26s}" for a in ARMS))
        for code in codes:
            print(f"  {code:12s}" + "".join(f"{get(item, code, a, 'median'):>10.3f} [{get(item, code, a, 'lowest'):.3f}, {get(item, code, a, 'highest'):.3f}]" for a in ARMS))
        if item == "Table S4":
            row = "tuned measurement time (steps per gradient)"
            print(f"  {'steps':12s}" + "".join(f"{get(item, row, a, 'value'):>26.0f}" for a in ARMS))
    for letter, (kind, rel, levels, target) in FIGS5.items():
        item = f"Fig S5{letter}"; arms = [a for a in ARMS if any(i == item and x == a for i, _, x, _, _ in N)]
        what = "cosine similarity to the exact gradient" if kind == "cos" else "test accuracy, with bars up / down"
        print(f"\n{item}: {what} (experiments/{rel})")
        print(f"  {'level':28s}" + "".join(f"{a:>24s}" for a in arms))
        for row in dict.fromkeys(r for i, r, _, _, _ in N if i == item):
            if kind == "cos":
                print(f"  {row:28s}" + "".join(f"{get(item, row, a, 'plotted'):>24.3f}" for a in arms))
            else:
                print(f"  {row:28s}" + "".join(f"{get(item, row, a, 'plotted'):>9.3f} +{get(item, row, a, 'bar up'):.3f} -{get(item, row, a, 'bar down'):.3f}" for a in arms))


if __name__ == "__main__":
    main()
