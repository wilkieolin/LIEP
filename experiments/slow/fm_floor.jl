# LIEP-SLOW: the fixed-detuning floor of the FM sweep (README 'Filter analysis', owner 2026-11-17: reconcile the lock-in points with
# the model at low frequency). Measures each estimator's response to a FIXED random per-unit detuning (the harness's δω path, no
# sinusoid): H0 = ‖g(δω) − g(0)‖ / (σ·‖g_exact‖) at RMS σ ∈ {0.003, 0.01, 0.03}, 3 draws, on the sweep's batch 1 and network. The
# first-order kernel model has no such term; the sweep's low-frequency plateau is predicted to be this floor. Reconciliation: with
# the sweep's own phases, fsin at f = 1e-7 (a constant a·sin φ_i) must equal δω = a·sin φ_i through the δω path (max |Δ| ≈ 0).
# Usage (repo root): julia --project=. -t 24 experiments/slow/fm_floor.jl <lockin weights_e8.jls>
# Writes results/fm_floor.csv and results/fm_floor/provenance.toml.
include(joinpath(@__DIR__, "..", "common", "liep_lib.jl"))
include(joinpath(@__DIR__, "..", "common", "provenance.jl"))
using CSV, DataFrames, Printf, Serialization, LinearAlgebra, Statistics

const dt = 0.5f0; const SEED = 1; const DIMS = (784, 256, 64)
const OUT = joinpath(@__DIR__, "results", "fm_floor"); mkpath(OUT)
rows = NamedTuple[]
row!(part, arm, sigma, draw, metric, value) = push!(rows, (item = "LIEP-SLOW", part = part, arm = arm, sigma = sigma, draw = draw, metric = metric, value = Float64(value)))

ps = deserialize(ARGS[1]); codes = paper_codes(SEED); Xte, yte = fmnist(:test, 32)
probes = Dict("lockin" => Probe(ε = 0.3775f0, ω_p = 0.09239978f0, n_cyc = 2, dt = dt),
              "static_sq" => Probe(ε = 0.371f0, ω_p = 0.2243995f0, n_cyc = 4, dt = dt),
              "centred" => Probe(ε = 0.5921f0, T_nudge = 115, dt = dt))
flat(g::Tuple) = flat(g[1])
flat(g) = reduce(vcat, [vec(Float64.(getfield(g[k], f))) for k in keys(g) for f in keys(g[k])])
est(arm, dyn) = arm == "lockin" ? est_lockin(ps, Xte, cost, probes[arm]; dyn, rng = Xoshiro(100)) :
                arm == "static_sq" ? est_static_sq(ps, Xte, cost, probes[arm]; dyn, rng = Xoshiro(100)) :
                est_centred(ps, Xte, cost, probes[arm]; dyn, rng = Xoshiro(100), window = 1.0)
cost = CodebookCost(codes, yte)
exact = flat(exact_gradient(ps, Xte, cost, IDEAL; dt = dt))

for arm in ("lockin", "static_sq", "centred")
    g0 = flat(est(arm, IDEAL))
    for σ in (0.003f0, 0.01f0, 0.03f0), d in 1:3
        g = flat(est(arm, Dyn(δω = draw_per_neuron(DIMS, σ, 1000 + d))))
        row!("floor", arm, σ, d, "H0", norm(g .- g0) / (σ * norm(exact)))
    end
    # reconciliation with the sweep's phases (drift_seed 1): the sine at f = 1e-7 is the constant a·sin φ_i
    a = 0.003f0; pr = Xoshiro(96_000 + 1)
    δ = [a .* sin.(Float32.(2π .* rand(pr, n))) for n in (256, 64)]
    gs = flat(est(arm, Dyn(fsin = a, fsin_f = 1e-7, drift_seed = 1))); gd = flat(est(arm, Dyn(δω = δ)))
    row!("reconcile", arm, a, 1, "maxabs_fsin_minus_dw", maximum(abs.(gs .- gd)))
    row!("reconcile", arm, a, 1, "H_fsin_f1e-7", norm(gs .- g0) / (a * norm(exact)))
    row!("reconcile", arm, a, 1, "H_dw_same_phases", norm(gd .- g0) / (a * norm(exact)))
    h = [r.value for r in rows if r.part == "floor" && r.arm == arm]
    @printf("%s: H0 per draw (σ 0.003 | 0.01 | 0.03): %s | %s | %s; fsin f=1e-7 vs δω max|Δ| %.2e\n", arm, join(round.(h[1:3]; digits = 2), " "),
            join(round.(h[4:6]; digits = 2), " "), join(round.(h[7:9]; digits = 2), " "), rows[end - 2].value); flush(stdout)
end
CSV.write(joinpath(@__DIR__, "results", "fm_floor.csv"), DataFrame(rows))
write_provenance(OUT; seeds = [1, 2, 3], config = Dict("weights" => ARGS[1], "sigmas" => [0.003, 0.01, 0.03], "batch" => "test images 1-32"))
