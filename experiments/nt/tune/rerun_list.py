#!/usr/bin/env python3
"""Prediction 36: each study's top 3 tuning trials, rerun for 8 epochs on the same 50k/10k split and seed.
  rerun_list.py <trials.csv> > ../alcf/rerun8.list"""
import csv, sys, types
src = open(__file__.replace("rerun_list.py", "tune.py")).read().replace("import optuna", "")
ns = {}; exec(compile(src, "tune.py", "exec"), ns)
a = types.SimpleNamespace(epochs=8, ntrain=50000, neval=10000, seed=100)
cond = ns["SETTINGS"]; rows = list(csv.DictReader(open(sys.argv[1])))
for s in cond:
    for arm in ns["ARMS"]:
        top = sorted((r for r in rows if r["setting"] == s and r["arm"] == arm), key=lambda r: -float(r["value"]))[:3]
        for r in top:
            p = {k: (float(r[k]) if k in ("amp", "lr", "omega_p", "window") else int(float(r[k]))) for k in
                 (("amp", "lr", "T_nudge", "window") if arm == "centred" else ("amp", "lr", "omega_p", "n_cyc")) if r[k] != ""}
            print(ns["list_line"]("rerun8_" + r["tag"], arm, cond[s], p, a))
