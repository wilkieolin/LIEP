# LIEP-REGEN stage 4a: Table 2 (the three-factor rule) with the corrected reference and the finite-difference columns
# filled by the exact gradient. Paper setting (legacy e4_three_factor_scale.jl): seed 42 untrained 784→256→64, 100
# single random inputs Phase(U(−1,1)), random unit-modulus targets, SimilarityCost; ε 0.05, ω_p 0.05, n_cyc 4,
# warm-up 2, T_free 100, dt 0.1. A second configuration settles the free phase fully (T_free 2000).
# Usage (repo root, spark CPU): julia --project=. -t 14 experiments/regen/table2.jl
# Writes results/table2.csv and results/table2/provenance.toml.
include(joinpath(@__DIR__, "..", "common", "liep_lib.jl"))
include(joinpath(@__DIR__, "..", "common", "provenance.jl"))
using CSV, DataFrames, Printf
BLAS.set_num_threads(1)
const OUT = joinpath(@__DIR__, "results"); mkpath(OUT)
const N = 100

# the legacy draw order: weights from Xoshiro(42) via Lux.setup, then inputs and targets from the same stream
rng = Xoshiro(42)
chain = Chain(PhasorDense(784 => 256, normalize_to_unit_circle, use_bias = true),
              PhasorDense(256 => 64, normalize_to_unit_circle, use_bias = true))
ps, st = Lux.setup(rng, chain)
ps = NamedTuple(k => merge(ps[k], (weight = 0.4f0 .* ps[k].weight,)) for k in keys(ps))
inputs = [Phase.(rand(rng, Float32, 784) .* 2 .- 1) for _ in 1:N]
targets = [ComplexF32.(exp.(im .* π .* (rand(rng, Float32, 64) .* 2 .- 1))) for _ in 1:N]

"""Three-factor rule (legacy three_factor_rule.jl) with the corrected real reference: each synapse accumulates its
DC-subtracted Hebbian times cos(ω_p t), per step, in Float32; −2Re(E)/(T·ε)."""
function three_factor(ps, x, cost, p::Probe)
    c = Ctx(ps, x, cost, IDEAL, p.dt)
    Z = settle(c, 0f0, p.T_free, Xoshiro(0)); o0 = input_obs(c, Xoshiro(0))
    hdc = hebbians(o0, observe(c, Z, Xoshiro(0)))
    P = period_steps(p)
    for t in 1:(p.warm_c * P); Z = step(c, Z, p.ε * cos(p.ω_p * t * p.dt), Xoshiro(0)); end
    EW = [zero(h.W) for h in hdc]; Eb = [zero(h.b) for h in hdc]
    for t in 1:(p.n_cyc * P)
        Z = step(c, Z, p.ε * cos(p.ω_p * t * p.dt), Xoshiro(0))
        r = cos(p.ω_p * Float32(t) * p.dt)
        h = hebbians(o0, observe(c, Z, Xoshiro(0)))
        for l in eachindex(h)
            EW[l] .+= (h[l].W .- hdc[l].W) .* r; Eb[l] .+= (h[l].b .- hdc[l].b) .* r
        end
    end
    return assemble(ps, EW, Eb, -2f0 / (p.n_cyc * P * p.ε))
end

parts(g) = [(k, q) for k in keys(g) for q in (:weight, :bias_real, :bias_imag)]
configs = [("paper", Probe(ε = 0.05f0, ω_p = 0.05f0, n_cyc = 4, warm_c = 2, T_free = 100, dt = 0.1f0)),
           ("settled", Probe(ε = 0.05f0, ω_p = 0.05f0, n_cyc = 4, warm_c = 2, T_free = 2000, dt = 0.1f0))]
rows = NamedTuple[]; lk = ReentrantLock()
t0 = time()
Threads.@threads :dynamic for i in 1:N
    x = inputs[i]; cost = SimilarityCost(targets[i])
    ge, info = exact_gradient(ps, x, cost)
    local_rows = NamedTuple[]
    for (cfg, p) in configs
        forms = Dict("three_factor" => three_factor(ps, x, cost, p),
                     "lockin64" => est_lockin(ps, x, cost, p),
                     "lockin32_lib" => est_lockin(ps, x, cost, p; reader = Reader(force_full = true), acc = ComplexF32))
        pairs_ = [("exact", "three_factor"), ("exact", "lockin64"), ("exact", "lockin32_lib"),
                  ("lockin32_lib", "three_factor"), ("lockin64", "three_factor")]
        G = merge(forms, Dict("exact" => ge))
        for (a, b) in pairs_, (k, q) in parts(ge)
            va = vec(Float64.(G[a][k][q])); vb = vec(Float64.(G[b][k][q]))
            push!(local_rows, (item = "LIEP-REGEN", arm = "$(a)_vs_$(b)", model = cfg, seed = i, layer = String(k),
                               param = String(q), metric = "cos", value = cosine(vb, va)))
            push!(local_rows, (item = "LIEP-REGEN", arm = "$(a)_vs_$(b)", model = cfg, seed = i, layer = String(k),
                               param = String(q), metric = "relerr", value = relerr(vb, va)))
        end
    end
    push!(local_rows, (item = "LIEP-REGEN", arm = "exact", model = "exact", seed = i, layer = "", param = "",
                       metric = "settle_res", value = info.settle_res))
    lock(lk) do; append!(rows, local_rows); end
    i % 10 == 0 && (@printf("%d inputs (%.0f s)\n", i, time() - t0); flush(stdout))
end
CSV.write(joinpath(OUT, "table2.csv"), DataFrame(rows))
write_provenance(joinpath(OUT, "table2"); seeds = [42], config = Dict("n_inputs" => N, "configs" => string(configs)))
println("DONE table2 ($(round(Int, time() - t0)) s)")
