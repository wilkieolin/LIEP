#!/usr/bin/env python3
"""Step 4 production grid (README 'Step 4 — production grid: lists, cost and predictions').
  grid_list.py <trials.csv> <tier: 1|2>  > ../alcf/grid_tier<tier>.list
Tier 1: every condition at each arm's tuned amplitude. Tier 2: the same conditions at amplitude 0.03 and 0.1 (prediction 51).
Settings: the 8-epoch rerun winners (prediction 36); `clean` runs the clean winners, every other condition the trimmed-CMOS
winners, and `cleanC` (clean at the CMOS winners' settings) separates the impairment from the change of settings.
Full 60k train, scored on the 10k test set, seeds 1-3, 8 epochs. Lines are sorted longest first, with the estimated hours."""
import csv, sys

WIN = {"clean": {"lockin": "clean_lockin_t019", "static_sq": "clean_static_sq_t022", "centred": "clean_centred_t020"},
       "cmos": {"lockin": "cmos_lockin_t019", "static_sq": "cmos_static_sq_t024", "centred": "cmos_centred_t029"}}
READER = "white_1e-3+pink_3e-4+offout_1e-5"   # the tuning setting's reader (generic, RDR grid)
# name -> (condition string, settings, ms per step on an Aurora tile at the plateau, for the cost estimate)
COND = {"clean": ("clean", "clean", 1.2), "cleanC": ("clean", "cmos", 1.2)}
for v in ("0.045", "0.141", "0.632"): COND[f"xi{v}"] = (f"xi_{v}", "cmos", 1.6)
COND["det0.3"] = ("detune_0.3", "cmos", 1.6)
for v in ("1", "3"): COND[f"det{v}T"] = (f"detune_{v}+trim", "cmos", 1.6)
for v in ("0.01", "0.035", "0.1"): COND[f"gain{v}"] = (f"gain_{v}", "cmos", 1.6)
for v in ("3", "10"): COND[f"iso{v}"] = (f"iso_{v}", "cmos", 1.6)
for k, vs in (("white", ("1e-3", "1e-2")), ("pink", ("3e-4", "1e-3")), ("offin", ("0.1",)), ("offout", ("1e-5", "1e-4")), ("adc", ("8", "12"))):
    for v in vs: COND[f"{k}{v}"] = (f"{k}_{v}", "cmos", 1.9)
PLAT = {"cmosT": f"detune_0.3+trim+xi_0.045+gain_0.01+{READER}",
        "cmosU": f"detune_0.3+xi_0.045+gain_0.01+{READER}",
        "stnoT": f"detune_3+trim+xi_0.632+iso_3+{READER}",
        "vo2T": f"detune_0.3+trim+xi_0.141+gain_0.035+{READER}"}
for k, c in PLAT.items():
    COND[k] = (c, "cmos", 4.3)
    if k.endswith("T"): COND[k + "ac"] = (c + "+ac", "cmos", 4.9)

GRADS = 8 * (60000 // 256 + 1)   # gradients in 8 epochs of 60k at batch 256
rows = {r["tag"]: r for r in csv.DictReader(open(sys.argv[1]))}
tier = sys.argv[2]
out = []
for name, (cond, sett, ms) in COND.items():
    for arm, tag in WIN[sett].items():
        if arm == "centred" and cond.endswith("+ac"): continue   # centred has no AC mode
        r = rows[tag]; steps = int(float(r["steps"]))
        env = ["NT_VAL=0", "NT_EPOCHS=8", "NT_NTRAIN=60000", "NT_BUDGET=3340"]
        env += [f"NT_TNUDGE={int(float(r['T_nudge']))}", f"NT_WINDOW={float(r['window'])}"] if arm == "centred" else \
               [f"NT_OMEGA_P={float(r['omega_p'])}", f"NT_NCYC={int(float(r['n_cyc']))}"]
        amps = [float(r["amp"])] if tier == "1" else [0.03, 0.1]
        for amp in amps:
            a = "tuned" if tier == "1" else f"{amp:g}"
            for seed in (1, 2, 3):
                h = steps * GRADS * ms / 3.6e6
                out.append((h, " ".join([f"NT_TAG=grid_{name}_{arm}_a{a}_s{seed}"] + env + [arm, cond, f"{amp:.4g}", r["lr"], str(seed)])))
out.sort(key=lambda x: -x[0])
tot = sum(h for h, _ in out)
print(f"# LIEP-NT Step 4 grid, tier {tier}: {len(out)} runs, about {tot:.0f} tile-hours ({tot / 12:.0f} node-hours) before the 15-20 % "
      f"step-up; longest {out[0][0]:.1f} h. Written by tune/grid_list.py; README 'Step 4 — production grid: lists, cost and predictions'.")
for h, l in out: print(l)
