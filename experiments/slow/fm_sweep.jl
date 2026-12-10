# LIEP-SLOW FM sweep (README 'Filter analysis', predictions 16-20, 2026-11-17): the response of each EP estimator to a sinusoidal
# per-unit frequency wander δω_i(t) = a·sin(2πf·t + φ_i) (Dyn fsin/fsin_f, one uniform phase per unit), measured on the grid's
# clean-trained lock-in network (seed 1, epoch 8, as fpink_check.jl) at the grid's tuned settings, on strongarm's CPU.
#   H(f) = ‖g(a, f) − g(0)‖ / (a·‖g_exact‖)   same batch and rng as the undisturbed estimate, so the estimator's own bias cancels.
# Gates first: G11 fsin = 0 is bitwise the clean estimate; G12 at f = 1e-5 (period 10⁵ time units) with every phase 0 the wander is
# a ramp of slope 2πfa and the response scales linearly with f (2e-5 gives 2×); with every phase π/2 it is a uniform constant
# detuning a, recorded as the arm's constant-detuning floor (the first-order model says zero; the smoke run gave lock-in 0.041,
# static_sq 0.042, centred 0.263 at a = 0.003, so the floor is measured, not assumed, and the grid starts at 0.001 f_p).
# Usage (repo root): FM_ARMS=lockin julia --project=. -t 24 experiments/slow/fm_sweep.jl <lockin weights_e8.jls>
# Writes results/fm_sweep/<arm>.csv (long format; checkpointed after each frequency) and results/fm_sweep/<arm>/provenance.toml.
include(joinpath(@__DIR__, "..", "common", "liep_lib.jl"))
include(joinpath(@__DIR__, "..", "common", "provenance.jl"))
using CSV, DataFrames, Printf, Serialization, LinearAlgebra, Statistics

const dt = 0.5f0; const SEED = 1
const OUT = joinpath(@__DIR__, "results", "fm_sweep"); mkpath(OUT)
const ARMS = split(get(ENV, "FM_ARMS", "lockin,static_sq,centred"), ",")
const FP = 0.09239978 / (2π)                                   # lock-in's probe frequency, cycles per time unit
const MULT = parse.(Float64, split(get(ENV, "FM_MULT", "0.001,0.003,0.01,0.02,0.03,0.05,0.1,0.2,0.3,0.5,0.59,0.75,1,1.25,1.5,1.75,2,2.25,2.43,3,4.25,6,10"), ","))
const DEPTHS = Float32[0.003, 0.01]; const PHASE_SEEDS = 1:3; const NBATCH = 2
const SMOKE = get(ENV, "FM_SMOKE", "0") == "1"

rows = NamedTuple[]
row!(part, arm, metric, value; f_over_fp = NaN, depth = NaN, draw = 0) =
    push!(rows, (item = "LIEP-SLOW", part = part, arm = arm, f_over_fp = f_over_fp, depth = depth, draw = draw, metric = metric, value = Float64(value)))

ps = deserialize(ARGS[1]); codes = paper_codes(SEED); Xte, yte = fmnist(:test, 32 * NBATCH)
probes = Dict("lockin" => Probe(ε = 0.3775f0, ω_p = 0.09239978f0, n_cyc = 2, dt = dt),
              "static_sq" => Probe(ε = 0.371f0, ω_p = 0.2243995f0, n_cyc = 4, dt = dt),
              "centred" => Probe(ε = 0.5921f0, T_nudge = 115, dt = dt))
flat(g::Tuple) = flat(g[1])
flat(g) = reduce(vcat, [vec(Float64.(getfield(g[k], f))) for k in keys(g) for f in keys(g[k])])
cosine(a, b) = dot(a, b) / (norm(a) * norm(b))
est(arm, x, cost, dyn, rng) = arm == "lockin" ? est_lockin(ps, x, cost, probes[arm]; dyn, rng) :
                              arm == "static_sq" ? est_static_sq(ps, x, cost, probes[arm]; dyn, rng) :
                              est_centred(ps, x, cost, probes[arm]; dyn, rng, window = 1.0)

batches = [(Xte[:, (b - 1) * 32 .+ (1:32)], CodebookCost(codes, yte[(b - 1) * 32 .+ (1:32)])) for b in 1:NBATCH]
exact = [flat(exact_gradient(ps, x, cost, IDEAL; dt = dt)) for (x, cost) in batches]

for arm in ARMS
    empty!(rows); t0 = time()
    g0 = [flat(est(arm, x, cost, IDEAL, Xoshiro(100b))) for (b, (x, cost)) in enumerate(batches)]
    for b in 1:NBATCH
        row!("clean", arm, "cos", cosine(g0[b], exact[b]); draw = b); row!("clean", arm, "norm_ratio", norm(g0[b]) / norm(exact[b]); draw = b)
    end
    @printf("%s: clean cos %.3f norm %.3f, %.1f s per estimate\n", arm, cosine(g0[1], exact[1]), norm(g0[1]) / norm(exact[1]), (time() - t0) / NBATCH); flush(stdout)
    # ---- gates
    x, cost = batches[1]
    gz = flat(est(arm, x, cost, Dyn(fsin = 0f0, fsin_f = 1.0), Xoshiro(100)))
    row!("gate", arm, "G11_fsin0_maxabs", maximum(abs.(gz .- g0[1])))
    a = 0.003f0; gate = Dict{String, Float64}()
    for (f, ph, name) in ((1e-5, 0.0, "ramp_f1e-5"), (2e-5, 0.0, "ramp_f2e-5"), (1e-5, π / 2, "const_f1e-5"))
        g = flat(est(arm, x, cost, Dyn(fsin = a, fsin_f = f, fsin_phase = ph), Xoshiro(100)))
        gate[name] = norm(g .- g0[1]) / norm(exact[1]); row!("gate", arm, "G12_" * name * "_dnorm", gate[name])
    end
    row!("gate", arm, "G12_ramp_ratio_2x", gate["ramp_f2e-5"] / gate["ramp_f1e-5"])
    row!("gate", arm, "G12_const_over_ramp", gate["const_f1e-5"] / gate["ramp_f1e-5"])
    @printf("%s gates: G11 maxabs %.2e; G12 ramp 1e-5 %.3g, 2e-5 %.3g (ratio %.3f), const %.3g (%.3f of ramp)\n", arm, maximum(abs.(gz .- g0[1])),
            gate["ramp_f1e-5"], gate["ramp_f2e-5"], gate["ramp_f2e-5"] / gate["ramp_f1e-5"], gate["const_f1e-5"], gate["const_f1e-5"] / gate["ramp_f1e-5"]); flush(stdout)
    SMOKE && (CSV.write(joinpath(OUT, "$(arm)_smoke.csv"), DataFrame(rows)); continue)
    # ---- the sweep
    for m in MULT
        t1 = time(); hs = Float64[]
        for a in DEPTHS, s in PHASE_SEEDS, b in 1:NBATCH
            x, cost = batches[b]
            g = flat(est(arm, x, cost, Dyn(fsin = a, fsin_f = m * FP, drift_seed = s), Xoshiro(100b)))
            d = (s - 1) * NBATCH + b; h = norm(g .- g0[b]) / (a * norm(exact[b])); push!(hs, h)
            row!("sweep", arm, "H", h; f_over_fp = m, depth = a, draw = d)
            row!("sweep", arm, "cos", cosine(g, exact[b]); f_over_fp = m, depth = a, draw = d)
        end
        CSV.write(joinpath(OUT, "$(arm).csv"), DataFrame(rows))
        @printf("%s f/f_p %-5g H rms %.4g (a 0.003) %.4g (a 0.01)  %.0f s\n", arm, m, sqrt(mean(abs2, hs[1:6])), sqrt(mean(abs2, hs[7:12])), time() - t1); flush(stdout)
    end
    write_provenance(joinpath(OUT, arm); seeds = collect(PHASE_SEEDS),
                     config = Dict("weights" => ARGS[1], "depths" => DEPTHS, "mult" => MULT, "f_p" => FP, "nbatch" => NBATCH, "arm" => arm))
end
