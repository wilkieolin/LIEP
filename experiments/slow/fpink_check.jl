# LIEP-SLOW: why does fpink_0.03 stop training? (README "Grid results", owner-approved check, 2026-11-12.)
# Takes the grid's trained clean networks (epoch-8 weights, pulled from flare) and measures, on strongarm's CPU:
#   A. test accuracy of each network when evaluated under each variant of the knob (the device's own settle, T = 200);
#   B. gradient fidelity (cosine to the exact clean gradient) of the three estimators at the grid's tuned settings under each variant.
# Variants separate the hypotheses: a fixed per-unit detuning (det_fixed_*), the knob's slow component alone (one OU process,
# tau 2048, so quasi-static and fresh per estimate), its fast component alone (tau 0.5), a middle one (tau 32), the knob as run
# (7 processes), and fdrift_0.3 as a control that lock-in trained through.
# Usage (repo root): julia --project=. -t 8 experiments/slow/fpink_check.jl <lockin weights_e8.jls> <centred weights_e8.jls>
# Writes results/fpink_check.csv (long format) and results/fpink_check/provenance.toml.
include(joinpath(@__DIR__, "..", "common", "liep_lib.jl"))
include(joinpath(@__DIR__, "..", "common", "provenance.jl"))
using CSV, DataFrames, Printf, Serialization, LinearAlgebra, Statistics

const DIMS = (784, 256, 64); const dt = 0.5f0; const SEED = 1
const OUT = joinpath(@__DIR__, "results"); mkpath(OUT)
const TOTAL = Float32(lockin_steps(Probe()) * dt)                      # the trainer's drift-rate denominator (3340 steps)
rows = NamedTuple[]
row!(part, net, variant, arm, seed, metric, value) =
    push!(rows, (item = "LIEP-SLOW", part = part, net = net, variant = variant, arm = arm, seed = seed, metric = metric, value = Float64(value)))

variants = [
    ("clean",            () -> IDEAL),
    ("det_fixed_0.03",   () -> Dyn(δω = draw_per_neuron(DIMS, 0.03, SEED))),
    ("det_fixed_0.3",    () -> Dyn(δω = draw_per_neuron(DIMS, 0.3, SEED))),
    ("fpink_0.03",       () -> Dyn(fpink = 0.03f0)),
    ("fpink_0.03_slow",  () -> Dyn(fpink = 0.03f0, fpink_n = 1, fpink_τ = 2048.0)),
    ("fpink_0.03_mid",   () -> Dyn(fpink = 0.03f0, fpink_n = 1, fpink_τ = 32.0)),
    ("fpink_0.03_fast",  () -> Dyn(fpink = 0.03f0, fpink_n = 1, fpink_τ = 0.5)),
    ("fpink_0.3",        () -> Dyn(fpink = 0.3f0)),
    ("fdrift_0.3",       () -> Dyn(fdrift = 0.3f0 / TOTAL, drift_seed = SEED)),
]
# FPINK_SWEEP=1: band-limited variants only (tau from a platform's 1/f corner upward: base 8 for CMOS RO f_c 200 kHz, base 32 for
# STO f_c 1e5 Hz), levels 0.003-0.1, fidelity only, written to fpink_sweep.csv; chooses the corrected knob's levels (README).
const SWEEP = haskey(ENV, "FPINK_SWEEP")
if SWEEP
    global variants = Tuple{String, Any}[("clean", () -> IDEAL)]
    for (bn, base, n) in (("b8", 8.0, 5), ("b32", 32.0, 4)), lv in (0.003f0, 0.01f0, 0.03f0, 0.1f0)
        push!(variants, ("fpink_$(lv)_$(bn)", () -> Dyn(fpink = lv, fpink_n = n, fpink_τ = base)))
    end
end
nets = [("lockin_s1", deserialize(ARGS[1])), ("centred_s1", deserialize(ARGS[2]))]
codes = paper_codes(SEED)
Xte, yte = fmnist(:test, 2000)

# ---- A: evaluation under the knob
for (name, ps) in (SWEEP ? [] : nets), (vn, mk) in variants
    dyn = mk(); t0 = time()
    logits = predict(ps, Xte, codes, dyn; T = 200, dt = dt, rng = Xoshiro(0))
    acc = mean([argmax(view(logits, :, b)) for b in 1:size(logits, 2)] .== yte)
    row!("eval", name, vn, "", 0, "test_acc", acc)
    @printf("eval  %-11s %-16s acc %.4f  (%.0f s)\n", name, vn, acc, time() - t0); flush(stdout)
end

# ---- B: gradient fidelity at the grid's tuned settings (slow.list), lock-in network
flat(g::Tuple) = flat(g[1])                                                  # exact_gradient returns (gradient, diagnostics)
flat(g) = reduce(vcat, [vec(Float64.(getfield(g[k], f))) for k in keys(g) for f in keys(g[k])])
cosine(a, b) = dot(a, b) / (norm(a) * norm(b))
ps = nets[1][2]
probes = [(:lockin,    Probe(ε = 0.3775f0, ω_p = 0.09239978f0, n_cyc = 2, dt = dt)),
          (:static_sq, Probe(ε = 0.371f0,  ω_p = 0.2243995f0,  n_cyc = 4, dt = dt)),
          (:centred,   Probe(ε = 0.5921f0, T_nudge = 115, dt = dt))]
NDRAW = 6
for d in 1:NDRAW
    idx = (d - 1) * 32 .+ (1:32); x = Xte[:, idx]; cost = CodebookCost(codes, yte[idx])
    tg = flat(exact_gradient(ps, x, cost, IDEAL; dt = dt))
    for (vn, mk) in variants, (arm, p) in probes
        dyn = mk(); rng = Xoshiro(100 * d)
        g = arm === :lockin ? est_lockin(ps, x, cost, p; dyn, rng) :
            arm === :static_sq ? est_static_sq(ps, x, cost, p; dyn, rng) :
            est_centred(ps, x, cost, p; dyn, rng, window = 1.0)
        fg = flat(g)
        row!("fidelity", "lockin_s1", vn, String(arm), d, "cos", cosine(fg, tg)); row!("fidelity", "lockin_s1", vn, String(arm), d, "norm_ratio", norm(fg) / norm(tg))
    end
    @printf("fidelity draw %d done\n", d); flush(stdout)
end

df = DataFrame(rows); CSV.write(joinpath(OUT, SWEEP ? "fpink_sweep.csv" : "fpink_check.csv"), df)
println("\nfidelity, median cosine over $NDRAW draws (lock-in net; columns lockin / static_sq / centred):")
for (vn, _) in variants
    m = [median(df[(df.part .== "fidelity") .& (df.variant .== vn) .& (df.arm .== String(a)) .& (df.metric .== "cos"), :value]) for (a, _) in probes]
    @printf("  %-16s %.3f / %.3f / %.3f\n", vn, m...)
end
write_provenance(joinpath(OUT, SWEEP ? "fpink_sweep" : "fpink_check"); seeds = [SEED], config = Dict("weights" => ARGS, "ndraw" => NDRAW, "eval_n" => 2000))
