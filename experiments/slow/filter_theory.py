#!/usr/bin/env python3
"""LIEP-SLOW filter analysis (desk, 2026-11-17, before the FM sweep): the linear-response theory of how oscillator frequency
wander enters each EP estimator, derived from the harness's own update and demodulation kernels (common/liep_lib.jl), and its
post-hoc check against the fidelity numbers already measured (results/fpink_check.csv, results/fpink_sweep.csv).

Model (first order in the wander):
  1. A unit's phase lags its drive by θ; the projected damp z ← (1−dt)z + dt·û(g) followed by the rotation cis(δω·dt) gives
     θ_{n+1} = (1−dt)θ_n + dt·δω_n, a one-pole low-pass G(f) = dt / (1 − (1−dt)e^{−i2πf}) with DC gain 1 (θ = δω in time units).
  2. The lag enters the Hebbian z_l z_{l−1}ᴴ to first order as i(θ_i − θ_j)·H_ij, i.e. linearly, multiplied by the LARGE settled
     Hebbian; the estimator then applies its demodulation kernel k_n (lock-in: cos(ω_p t) over n_cyc cycles, −2/(T_eff ε);
     static_sq: ±1 per accepted sample, 1/(2ε·k); centred: +1/T_n then −1/T_n, 1/(2β)) and the error is Σ_n k_n θ_n times a
     network factor C common to all arms (the same network, the same Hebbians).
  3. Hence the error under a stationary wander with per-step spectrum S(f) is  e² = C² ∫ |K(f) G(f)|² S(f) df,  and under a ramp
     δω_n = r·n·dt it is C·|Σ k_n θ_n|.  K(f) = Σ k_n e^{−i2πfn}.  K(0) = 0 for every arm (a fixed detuning is rejected); the
     low-frequency skirt is ∝ f² for lock-in (the cosine over whole cycles is orthogonal to 1 and to t) and ∝ f for the two
     static arms (a ramp leaves a constant difference between their + and − blocks).
Pure Python (strongarm has no numpy). Writes results/filter_theory.csv (long format) and prints the tables for the README.
  filter_theory.py            # tables
"""
import cmath, csv, math, os, statistics as st
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__)); RES = os.path.join(HERE, "results")
DT = 0.5
# the grid's tuned settings (slow.list): lock-in ε 0.3775 ω_p 0.0924 n_cyc 2; static_sq ε 0.371 ω_p 0.2244 n_cyc 4; centred β 0.5921 T_nudge 115
T_FREE = 200
LK = dict(eps=0.3775, om=0.09239978, ncyc=2, warm=1)
SQ = dict(eps=0.371, om=0.2243995, ncyc=4, warm=1, discard=0.5)
CE = dict(beta=0.5921, tn=115)
NR_CLEAN = {"lockin": 0.712, "static_sq": 0.682, "centred": 0.874}      # fpink_sweep clean norm ratios (6 draws)

def period(om): return round(2 * math.pi / (om * DT))

def kernels():
    """Demodulation kernels k_n on the step grid of one estimate (n = 0 at the Ctx's clock 0), in gradient units per unit lag."""
    k = {}
    P = period(LK["om"]); n0 = T_FREE + LK["warm"] * P; T_eff = LK["ncyc"] * P
    k["lockin"] = {n0 + t: math.cos(LK["om"] * t * DT) * 2 / (T_eff * LK["eps"]) for t in range(1, T_eff + 1)}
    P = period(SQ["om"]); half = P // 2; tr = round(SQ["discard"] * half); n = T_FREE + SQ["warm"] * P; d = {}; cnt = SQ["ncyc"] * (half - tr)
    for _ in range(SQ["ncyc"]):
        for s in (1, -1):
            for t in range(1, half + 1):
                n += 1
                if t > tr: d[n] = s / (2 * SQ["eps"] * cnt)
    k["static_sq"] = d
    tn = CE["tn"]; d = {}
    for t in range(1, tn + 1): d[T_FREE + t] = 1 / (2 * CE["beta"] * tn)
    for t in range(1, tn + 1): d[T_FREE + tn + t] = -1 / (2 * CE["beta"] * tn)
    k["centred"] = d
    return k

def G(f):                      # per-step phase-lag response, f in cycles per step
    return DT / (1 - (1 - DT) * cmath.exp(-2j * math.pi * f))

def K(k, f):
    return sum(v * cmath.exp(-2j * math.pi * f * n) for n, v in k.items())

def ou_spectrum(level, n, tau):
    """Per-step spectrum of the harness knob: (level/√n)·Σ_j x_j, x_j AR(1) with a_j = exp(−dt/(τ·4^(j−1))), unit variance; f per step."""
    a = [math.exp(-DT / (tau * 4.0 ** j)) for j in range(n)]
    return lambda f: (level ** 2 / n) * sum((1 - aj ** 2) / (1 - 2 * aj * math.cos(2 * math.pi * f) + aj ** 2) for aj in a)

NF = 8192
def fold(k, S):
    """RMS error (per unit C) of the kernel under the wander spectrum S: sqrt(∫ |K G|² S df) over the per-step band."""
    tot = 0.0
    for i in range(NF):
        f = (i + 0.5) / NF - 0.5
        tot += abs(K(k, f) * G(f)) ** 2 * S(f) / NF
    return math.sqrt(tot)

def ramp(k, r_per_time):
    """Error (per unit C, per unit of the per-unit direction) under δω = r·elapsed from the Ctx's clock 0."""
    N = max(k) + 1; th = 0.0; e = 0.0
    for n in range(N):
        e += k.get(n, 0.0) * th
        th = (1 - DT) * th + DT * (r_per_time * n * DT)
    return abs(e)

def measured():
    """Measured error amplitude per variant and arm, in units of the exact gradient's norm: sqrt(norm² − norm_clean²), medians."""
    nr = defaultdict(list)
    for fn in ("fpink_check.csv", "fpink_sweep.csv"):
        for r in csv.DictReader(open(os.path.join(RES, fn))):
            if r["part"] == "fidelity" and r["metric"] == "norm_ratio":
                nr[(r["variant"], r["arm"])].append(float(r["value"]))
    out = {}
    for (v, arm), xs in nr.items():
        m = st.median(xs); c = NR_CLEAN[arm]
        out[(v, arm)] = math.sqrt(max(m * m - c * c, 0.0))
    return out

TOTAL = 3340 * DT               # the trainer's drift-rate denominator
VARIANTS = {                     # fidelity variants with a wander spectrum (level, n, τ) or a ramp rate
    "fpink_0.03_slow": ("ou", 0.03, 1, 2048.0), "fpink_0.03_mid": ("ou", 0.03, 1, 32.0), "fpink_0.03_fast": ("ou", 0.03, 1, 0.5),
    "fpink_0.03": ("ou", 0.03, 7, 0.5),
    **{f"fpink_{lv}_b8": ("ou", float(lv), 5, 8.0) for lv in ("0.003", "0.01", "0.03", "0.1")},
    **{f"fpink_{lv}_b32": ("ou", float(lv), 4, 32.0) for lv in ("0.003", "0.01", "0.03", "0.1")},
    "fdrift_0.3": ("ramp", 0.3 / TOTAL),
}
ARMS = ("lockin", "static_sq", "centred")

def main():
    k = kernels(); rows = []
    row = lambda part, variant, arm, metric, value: rows.append(dict(item="LIEP-SLOW", part=part, variant=variant, arm=arm, metric=metric, value=value))
    # --- 1. the response functions |K G|(f), f in cycles per time unit
    fp = LK["om"] / (2 * math.pi); fs = SQ["om"] / (2 * math.pi); fc = 1 / (2 * CE["tn"] * DT)
    peaks = {"lockin": fp, "static_sq": fs, "centred": fc}
    print(f"passband centres (cycles per time unit): lock-in {fp:.4f}, static_sq {fs:.4f}, centred {fc:.4f}")
    print("|K G|(f) in gradient units per unit lag (rad), and relative to the arm's own peak:")
    grid = [fp * m for m in (0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0)]
    hdr = "f/f_p".ljust(8) + "".join(a.rjust(22) for a in ARMS); print(hdr)
    pk = {a: abs(K(k[a], peaks[a] * DT) * G(peaks[a] * DT)) for a in ARMS}
    for a in ARMS: row("kernel", "peak", a, "f_per_time", peaks[a]); row("kernel", "peak", a, "abs_KG", pk[a])
    for f in grid:
        line = f"{f / fp:<8.2f}"
        for a in ARMS:
            v = abs(K(k[a], f * DT) * G(f * DT)); line += f"{v:12.4g} ({v / pk[a]:7.1e})"
            row("kernel", f"f_over_fp_{f / fp:g}", a, "abs_KG", v); row("kernel", f"f_over_fp_{f / fp:g}", a, "rel_to_peak", v / pk[a])
        print(line)
    # low-frequency slopes (log-log between 0.01 and 0.03 f_p)
    for a in ARMS:
        s = math.log(abs(K(k[a], 0.03 * fp * DT)) / abs(K(k[a], 0.01 * fp * DT))) / math.log(3)
        row("kernel", "low_f_slope", a, "slope", s); print(f"low-frequency slope {a}: {s:.2f}")
    # --- 2. fold with the spectra of the measured variants; one global scale C fitted in log space
    meas = measured(); pred = {}
    for v, spec in VARIANTS.items():
        for a in ARMS:
            pred[(v, a)] = fold(k[a], ou_spectrum(*spec[1:])) if spec[0] == "ou" else ramp(k[a], spec[1])
    pairs = [(v, a) for (v, a) in pred if (v, a) in meas and meas[(v, a)] > 0.3 and VARIANTS[v][0] == "ou"]   # measurable, stochastic
    logC = st.mean(math.log(meas[p] / pred[p]) for p in pairs); C = math.exp(logC)
    scatter = st.pstdev([math.log(meas[p] / pred[p]) for p in pairs])
    row("fit", "all_ou", "all", "C", C); row("fit", "all_ou", "all", "log_scatter", scatter); row("fit", "all_ou", "all", "n_pairs", len(pairs))
    print(f"\nnetwork factor C = {C:.3g} (one value for all arms and variants; log scatter {scatter:.2f} over {len(pairs)} pairs)")
    print("predicted vs measured error amplitude (units of the exact gradient's norm):")
    print("variant".ljust(18) + "".join(f"{a:>26}" for a in ARMS))
    for v in VARIANTS:
        line = v.ljust(18)
        for a in ARMS:
            p = C * pred[(v, a)]; m = meas.get((v, a), float("nan"))
            row("fold", v, a, "pred", p); row("fold", v, a, "meas", m)
            line += f"{p:10.3g} / {m:7.3g} ({m / p:5.2f})" if m == m else f"{p:10.3g} /      -        "
        print(line)
    os.makedirs(RES, exist_ok=True)
    with open(os.path.join(RES, "filter_theory.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["item", "part", "variant", "arm", "metric", "value"]); w.writeheader(); w.writerows(rows)

if __name__ == "__main__":
    main()
