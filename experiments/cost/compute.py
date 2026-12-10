#!/usr/bin/env python3
"""LIEP-COST: time and energy per gradient per platform and estimator, and the reader requirements read from LIEP-RDR.
Writes results/cost.csv (long format: item, arm, model, setting, metric, value). Inputs and their sources: README.md.
Usage: python3 experiments/cost/compute.py"""
import csv, math, os

here = os.path.dirname(os.path.abspath(__file__))
DT = 0.5
N_OSC = 784 + 256 + 64
N_SYN = 784 * 256 + 256 * 64
N_EPOCH = 60_000
ESTIMATORS = {"lockin_pointB": 200 + (1 + 4) * round(2 * math.pi / (0.02 * DT)),      # 3,340
              "centred_paper": 200 + 2 * 100,                                       # 400
              "matched_time": 200 + (1 + 4) * round(2 * math.pi / (0.02 * DT))}     # centred or static_sq at 3,340
# platform: f0 (Hz), coupling K (Hz) as (low, high) bracket, power per oscillator (W); sources in README.md
PLATFORMS = {"cmos_ro": (100e6, (1e6, 10e6), 113.3e-6),
             "stno_vortex": (350e6, (1e6, 1e6), 1.5e-3),
             "vo2": (2e3, (20.0, 200.0), 180e-6)}
rows = []
def emit(arm, model, setting, metric, value):
    rows.append(dict(item="LIEP-COST", arm=arm, model=model, setting=setting, metric=metric, value=value))

for est, steps in ESTIMATORS.items():
    emit(est, "all", "", "steps_per_gradient", steps)
    for plat, (f0, (klo, khi), power) in PLATFORMS.items():
        for tag, K in (("K_low", klo), ("K_high", khi)):
            if tag == "K_high" and khi == klo:
                continue
            t = steps * DT / (2 * math.pi * K)                     # seconds per gradient (one example)
            emit(est, plat, tag, "K_Hz", K)
            emit(est, plat, tag, "seconds_per_gradient", t)
            emit(est, plat, tag, "carrier_periods_per_gradient", t * f0)
            emit(est, plat, tag, "energy_J_per_gradient", N_OSC * power * t)
            emit(est, plat, tag, "epoch_seconds", N_EPOCH * t)
            emit(est, plat, tag, "epoch_energy_J", N_EPOCH * N_OSC * power * t)
emit("network", "784-256-64", "", "oscillators", N_OSC)
emit("network", "784-256-64", "", "synapses", N_SYN)

# reader requirements from LIEP-RDR (results/summary.csv): dynamic range at ε = 0.1, init, median over draws
rdr = list(csv.DictReader(open(os.path.join(here, "..", "rdr", "results", "summary.csv"))))
def rdr_cell(**w):
    vs = [float(r["value"]) for r in rdr if all((math.isclose(float(r[k]), v, rel_tol=1e-5) if isinstance(v, float) else r[k] == v)
                                                 for k, v in w.items())]
    assert len(vs) == 1, (w, len(vs)); return vs[0]
for model, coupling in (("range_0", "DC"), ("range_0_ac", "AC")):
    for layer in ("layer1", "layer2"):
        k = dict(arm="lockin", model=model, state="init", target=layer, amp=0.10000000149011612)
        rin = rdr_cell(metric="in_rms_median", **k); pk = rdr_cell(metric="in_peak_median", **k); sg = rdr_cell(metric="sig_rms_median", **k)
        emit("reader", coupling, layer, "input_rms_over_signal", rin / sg)
        emit("reader", coupling, layer, "input_peak_over_signal", pk / sg)
        emit("reader", coupling, layer, "dynamic_range_dB_peak", 20 * math.log10(pk / sg))
for model, metric_name in (("offout_1e-5", "fidelity_offout_1e-5"), ("offout_1e-4", "fidelity_offout_1e-4"),
                           ("adc_12", "fidelity_adc12_dc"), ("adc_14", "fidelity_adc14_dc"),
                           ("adc_6_ac", "fidelity_adc6_ac"), ("adc_4_ac", "fidelity_adc4_ac")):
    for arm in ("lockin", "static_sq"):
        try:
            emit("reader", arm, model, metric_name, rdr_cell(arm=arm, model=model, state="init", target="nominal", metric="best_cos_median"))
        except AssertionError:
            pass
os.makedirs(os.path.join(here, "results"), exist_ok=True)
with open(os.path.join(here, "results", "cost.csv"), "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=["item", "arm", "model", "setting", "metric", "value"]); w.writeheader(); w.writerows(rows)
print(f"{len(rows)} rows")
