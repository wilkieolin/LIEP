#!/usr/bin/env python3
"""LIEP-CL: results/train and results/fid → results/summary.csv (long, median/min/max over seeds or seeds × examples),
results/table_*.csv (the wide tables FINDINGS shows) and results/keys.csv (the single numbers its prose quotes).
Failure rules are the README's: accuracy > 0.05 below the arm's clean median; median cos < 0.9; hidden lock < 0.5."""
import csv, glob, os, re, statistics as st
from collections import defaultdict
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
LOCKIN, CENTRED = dict(lr="0.01", amp="0.2", k="5"), dict(lr="0.003", amp="0.05", k="2")
DEF = {"lockin": LOCKIN, "centred": CENTRED}
LEVELS = [0.0, 0.005, 0.02, 0.05, 0.1, 0.3, 1.0, 2.0, 3.0]

train = defaultdict(list)     # (arm, σ, trim, μ, ν, comp, amp, epoch, metric) → values, one per seed
for p in glob.glob(os.path.join(R, "train", "*.csv")):
    comp = int(p.endswith("_comp.csv"))
    rows = list(csv.DictReader(open(p)))
    acc = [r for r in rows if r["metric"] == "acc"]; nan = any(r["metric"] == "nan" for r in rows)
    if int(acc[-1]["epoch"]) != 40 and not nan:
        raise SystemExit(f"incomplete run {p}")
    # A run whose weights went NaN stops there (run.jl). Its accuracy at "epoch 40" is its last one reported, and `diverged` says so.
    k0 = (rows[0]["arm"], float(rows[0]["sigma_over_K0"]), int(rows[0]["trim"]), float(rows[0]["mu"]), float(rows[0]["nu"]), comp, float(rows[0]["amp"]), 40)
    train[k0 + ("diverged",)].append(float(nan))
    if int(acc[-1]["epoch"]) != 40:
        train[k0 + ("acc",)].append(float(acc[-1]["value"]))
    for r in rows:
        if r["lr"] != DEF[r["arm"]]["lr"] or r["k"] != DEF[r["arm"]]["k"]:
            raise SystemExit(f"unexpected setting {p}")
        train[(r["arm"], float(r["sigma_over_K0"]), int(r["trim"]), float(r["mu"]), float(r["nu"]), comp, float(r["amp"]), int(r["epoch"]), r["metric"])].append(float(r["value"]))
fid = defaultdict(list)       # (arm, σ, trim, ν, comp, state, metric) → values, one per seed × example
for p in glob.glob(os.path.join(R, "fid", "fid_*.csv")):
    for r in csv.DictReader(open(p)):
        fid[(r["arm"], float(r["sigma_over_K0"]), int(r["trim"]), float(r["nu"]), int(r.get("comp", 0) or 0), r["state"], r["metric"])].append(float(r["value"]))
att = defaultdict(list)
for r in csv.DictReader(open(os.path.join(R, "fid", "attractor.csv"))):
    att[(float(r["nu"]), r["metric"])].append(float(r["value"]))

def write(name, rows):
    with open(os.path.join(R, name), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

long = []
for (a, s, t, mu, nu, c, amp, e, m), v in sorted(train.items()):
    if e in (0, 1, 3, 10, 20, 40):
        long.append(dict(item="LIEP-CL", stage="train", arm=a, model="sl", sigma_over_K0=s, trim=t, mu=mu, nu=nu, comp=c, amp=amp, state="", epoch=e, metric=m, median=st.median(v), min=min(v), max=max(v), n=len(v)))
for (a, s, t, nu, c, state, m), v in sorted(fid.items()):
    long.append(dict(item="LIEP-CL", stage="fid", arm=a, model="sl", sigma_over_K0=s, trim=t, mu=1.0, nu=nu, comp=c, amp="", state=state, epoch="", metric=m, median=st.median(v), min=min(v), max=max(v), n=len(v)))
write("summary.csv", long)

def T(a, s, m, e=40, t=0, mu=1.0, nu=0.0, c=0, amp=None, g=st.median):
    k_ = (a, s, t, mu, nu, c, float(DEF[a]["amp"]) if amp is None else amp, e, m)
    if not train.get(k_): raise SystemExit(f"no runs for {k_}")
    return g(train[(a, s, t, mu, nu, c, DEF[a] and float(DEF[a]["amp"]) if amp is None else amp, e, m)])
def F(a, s, m, state="init", t=0, nu=0.0, c=0):
    return st.median(fid[(a, s, t, nu, c, state, m)])

write("table_sweep.csv", [dict(sigma_over_K0=s, lockin=T("lockin", s, "acc"), lockin_min=T("lockin", s, "acc", g=min), lockin_max=T("lockin", s, "acc", g=max),
      centred=T("centred", s, "acc"), centred_min=T("centred", s, "acc", g=min), centred_max=T("centred", s, "acc", g=max),
      lockin_trim=T("lockin", s, "acc", t=1) if s else "", centred_trim=T("centred", s, "acc", t=1) if s else "") for s in LEVELS])
write("table_lock.csv", [dict(sigma_over_K0=s, init=F("reference", s, "lock_hidden"), init_output=F("reference", s, "lock_output"),
      e1=T("lockin", s, "lock_hidden", e=1), e3=T("lockin", s, "lock_hidden", e=3), e40=T("lockin", s, "lock_hidden"),
      centred_e1=T("centred", s, "lock_hidden", e=1), centred_e3=T("centred", s, "lock_hidden", e=3), centred_e40=T("centred", s, "lock_hidden"),
      e40_output=T("lockin", s, "lock_output"), centred_e40_output=T("centred", s, "lock_output"),
      K_lockin=T("lockin", s, "K_hidden"), K_centred=T("centred", s, "K_hidden")) for s in LEVELS])
write("table_fid.csv", [dict(sigma_over_K0=s, state=state, lockin_nominal=F("lockin", s, "cos_nominal", state), centred_nominal=F("centred", s, "cos_nominal", state),
      lockin_physical=F("lockin", s, "cos_physical", state), centred_physical=F("centred", s, "cos_physical", state),
      ref_self=F("reference", s, "ref_self_cos", state), ref_phys_vs_nominal=F("reference", s, "ref_physical_vs_nominal", state)) for state in ("init", "trained") for s in LEVELS])
write("table_amp.csv", [dict(sigma_over_K0=s, amp=amp, lockin=T("lockin", s, "acc", amp=amp), centred=T("centred", s, "acc", amp=amp)) for s in (0.3, 1.0, 3.0) for amp in (0.05, 0.2, 0.5, 1.0)])
write("table_damped.csv", [dict(sigma_over_K0=s, lockin=T("lockin", s, "acc", mu=-1.0), centred=T("centred", s, "acc", mu=-1.0), lock=T("lockin", s, "lock_hidden", mu=-1.0),
      limit_cycle_lockin=T("lockin", s, "acc"), limit_cycle_centred=T("centred", s, "acc")) for s in (0.0, 0.3, 1.0, 3.0)])
write("table_nu.csv", [dict(nu=nu, sigma_over_K0=s, lockin=T("lockin", s, "acc", nu=nu), lockin_diverged=int(T("lockin", s, "diverged", nu=nu, g=sum)), centred=T("centred", s, "acc", nu=nu), centred_diverged=int(T("centred", s, "diverged", nu=nu, g=sum)),
      lockin_comp=T("lockin", s, "acc", nu=nu, c=1) if s != 0.1 else "", centred_comp=T("centred", s, "acc", nu=nu, c=1) if s != 0.1 else "",
      lockin_nu0=T("lockin", s, "acc"), centred_nu0=T("centred", s, "acc")) for nu in (1.0, 3.0) for s in (0.0, 0.1, 0.3)])
write("table_comp_fid.csv", [dict(nu=nu, **{f"{k}_{g.__name__}": g(fid[(a, 0.0, 0, nu, c, "init", m)]) for k, a, m in
      (("lockin_nominal", "lockin", "cos_nominal"), ("centred_nominal", "centred", "cos_nominal"), ("ref_vs_nominal", "reference", "ref_physical_vs_nominal"), ("ref_self", "reference", "ref_self_cos"), ("lock_output", "reference", "lock_output"))
      for g in (st.median, min)}, comp=c) for nu in (1.0, 3.0) for c in (0, 1)])

write("table_fid_trim.csv", [dict(sigma_over_K0=s, lockin_nominal=F("lockin", s, "cos_nominal", t=1), centred_nominal=F("centred", s, "cos_nominal", t=1), lock=F("reference", s, "lock_hidden", t=1)) for s in LEVELS[1:]])
first = lambda c: next((s for s in LEVELS if c(s)), "none")
K = {}
for a in ("lockin", "centred"):
    clean = T(a, 0.0, "acc"); K[f"acc.{a}.fail"] = first(lambda s: T(a, s, "acc") < clean - 0.05)
    K[f"acc.{a}.fail_trim"] = first(lambda s: s > 0 and T(a, s, "acc", t=1) < clean - 0.05)
    K[f"cos.{a}.nominal_init.fail"] = first(lambda s: F(a, s, "cos_nominal") < 0.9)
    K[f"cos.{a}.physical_init.fail"] = first(lambda s: F(a, s, "cos_physical") < 0.9)
    K[f"cos.{a}.physical_trained.fail"] = first(lambda s: F(a, s, "cos_physical", "trained") < 0.9)
    K[f"acc.{a}.clean"] = clean
    K[f"lock.{a}.e40_min"] = min(T(a, s, "lock_hidden") for s in LEVELS)
    K[f"lock.{a}.fail_e40"] = first(lambda s: T(a, s, "lock_hidden") < 0.5)
    K[f"acc.{a}.damped3"] = T(a, 3.0, "acc", mu=-1.0)
    for s in (0.3, 1.0, 2.0, 3.0):
        K[f"acc.{a}.{s}"] = T(a, s, "acc")
    K[f"K.{a}.0"] = T(a, 0.0, "K_hidden"); K[f"K.{a}.1"] = T(a, 1.0, "K_hidden")
    for s in (2.0, 3.0):
        K[f"acc.{a}.{s}.e20"] = T(a, s, "acc", e=20)
    K[f"trim.{a}.worst"] = max(clean - T(a, s, "acc", t=1) for s in LEVELS[1:])
K["diverged.all"] = int(sum(sum(v) for k, v in train.items() if k[-1] == "diverged"))
K["diverged.comp"] = int(sum(sum(v) for k, v in train.items() if k[-1] == "diverged" and k[5]))
K["runs.train"] = sum(len(v) for k, v in train.items() if k[-1] == "diverged")
K["lock.fail_init"] = first(lambda s: F("reference", s, "lock_hidden") < 0.5)
K["ref.self.fail"] = first(lambda s: F("reference", s, "ref_self_cos") < 0.9)
for s in (0.3, 1.0, 2.0, 3.0):
    K[f"lock.init.{s}"] = F("reference", s, "lock_hidden")
K["lock.e1.2"] = T("lockin", 2.0, "lock_hidden", e=1); K["lock.e3.2"] = T("lockin", 2.0, "lock_hidden", e=3)
K["lock.centred.e1.2"] = T("centred", 2.0, "lock_hidden", e=1); K["lock.centred.e3.2"] = T("centred", 2.0, "lock_hidden", e=3)
for nu in (1.0, 3.0):
    d = att[(nu, "state_dist_to_nu0")]; c = att[(nu, "state_moved_when_continued_at_nu0")]
    K[f"att.{nu}.n"] = len(d); K[f"att.{nu}.other"] = sum(x > 1e-3 for x in d); K[f"att.{nu}.moved_max"] = max(c)
write("keys.csv", [dict(key=k, value=v) for k, v in K.items()])
print(len(long), "rows;", {k: v for k, v in K.items() if "fail" in k})
